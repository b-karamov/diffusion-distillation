"""Дообучение PD-32 с общим стартом и разными весами состязательной потери."""

import copy
import csv
import hashlib
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .artifacts import (
    atomic_torch_save,
    choose_device,
    environment,
    sha256_file,
    state_hash,
    synchronize,
    write_json,
)
from .discriminator import SmallDiscriminator, discriminator_loss, generator_loss
from .project import load_teacher
from .schedule import coarsen_grid, distillation_target, predict_epsilon, triplets
from .training import _backend_rng, _cpu

BRANCHES = {"pd": 0.0, "gan1e-5": 1e-5, "gan1e-4": 1e-4, "gan1e-3": 1e-3}
FIELDS = (
    "step",
    "global_step",
    "pd_loss",
    "adv_loss",
    "d_loss",
    "g_loss",
    "grad_norm",
    "pd_grad_norm",
    "adv_grad_norm",
    "grad_ratio",
    "seconds",
    "elapsed_seconds",
)


def _norm(loss, model):
    grads = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)
    norms = torch.stack([torch.linalg.vector_norm(g) for g in grads])
    return float(torch.linalg.vector_norm(norms))


def _branch(teacher, schedule, images, parent, identity, branch, steps, output, device):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "checkpoint.pt"
    weight = BRANCHES[branch]
    config = parent["config"]
    d_seed = config["seed"] + 3
    identity = dict(
        identity, branch=branch, lambda_gan=weight, d_seed=d_seed, d_lr=1e-4
    )
    saved = parent
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if any(saved.get(k) != v for k, v in identity.items()):
            raise ValueError(f"{path}: другой запуск или исходный чекпоинт")
    history = saved.get("history", []) if saved is not parent else []
    if len(history) > steps or saved["step"] != parent["step"] + len(history):
        raise ValueError(f"{path}: проверьте число дополнительных шагов")
    elapsed = history[-1]["elapsed_seconds"] if history else 0.0
    digest = bytes.fromhex(saved.get("stream_sha256", ""))
    triples = torch.tensor(triplets(parent["teacher_grid"]))
    student = copy.deepcopy(teacher).train().requires_grad_(True)
    ema = copy.deepcopy(teacher)
    student.load_state_dict(saved["student"], strict=True)
    ema.load_state_dict(saved["ema"], strict=True)
    opt = torch.optim.AdamW(
        student.parameters(), lr=config["learning_rate"], foreach=False
    )
    # Счётчик AdamW может остаться на CPU и измениться в исходном словаре.
    opt.load_state_dict(copy.deepcopy(saved["optimizer"]))
    d = opt_d = None
    if weight:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(d_seed)
            d = SmallDiscriminator().to(device)
        opt_d = torch.optim.AdamW(
            d.parameters(),
            lr=identity["d_lr"],
            betas=(0.0, 0.99),
            weight_decay=0.0,
            foreach=False,
        )
        if saved is not parent:
            d.load_state_dict(saved["discriminator"])
            opt_d.load_state_dict(saved["optimizer_d"])

    rng = {k: torch.Generator().set_state(v) for k, v in saved["generators"].items()}
    torch.manual_seed(config["seed"])
    torch.set_rng_state(saved["cpu_rng"])
    if saved["device"] == str(device) and saved["backend_rng"] is not None:
        if device.type == "mps":
            torch.mps.set_rng_state(saved["backend_rng"])
        elif device.type == "cuda":
            torch.cuda.set_rng_state(saved["backend_rng"], device)
    del saved

    def save():
        atomic_torch_save(
            path,
            _cpu(
                {
                    **identity,
                    "config": config,
                    "device": str(device),
                    "student": student.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": opt.state_dict(),
                    "discriminator": d.state_dict() if d else None,
                    "optimizer_d": opt_d.state_dict() if opt_d else None,
                    "generators": {k: g.get_state() for k, g in rng.items()},
                    "cpu_rng": torch.get_rng_state(),
                    "backend_rng": _backend_rng(device),
                    "history": history,
                    "step": parent["step"] + len(history),
                    "branch_steps": len(history),
                    "training_seconds": elapsed,
                    "stream_sha256": digest.hex(),
                }
            ),
        )

    batch = (config["batch_size"],)
    synchronize(device)
    with (output / "training.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(history)
        for step in range(len(history) + 1, steps + 1):
            start = time.perf_counter()
            ids = torch.randint(len(images), batch, generator=rng["data"])
            selected = torch.randint(len(triples), batch, generator=rng["time"])
            t, middle, next_t = triples[selected].unbind(1)
            real = images[ids].to(device)
            noise = torch.randn(real.shape, generator=rng["noise"])
            digest = hashlib.sha256(
                digest
                + ids.numpy().tobytes()
                + selected.numpy().tobytes()
                + noise.numpy().tobytes()
            ).digest()
            noisy = schedule.add_noise(real, noise.to(device), t)
            target = distillation_target(teacher, noisy, t, middle, next_t, schedule)
            opt.zero_grad(set_to_none=True)
            eps = predict_epsilon(student, noisy, t)
            pd = F.mse_loss(eps, target.epsilon)
            adv = loss_d = pd.new_zeros(())
            if d is not None:
                # Только дискриминатор получает ограниченное по диапазону изображение.
                fake = schedule.x0(noisy, eps, t).clamp(-1, 1)
                d.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                loss_d = discriminator_loss(d, real, fake)
                loss_d.backward()
                opt_d.step()
                d.requires_grad_(False)
                adv = generator_loss(d, fake)

            loss = pd + weight * adv
            if not torch.isfinite(loss) or not torch.isfinite(loss_d):
                raise FloatingPointError(f"{branch}, шаг {step}: неконечная потеря")
            pd_norm = adv_norm = ratio = None
            diagnostic = step == 1 or step % 10 == 0
            if diagnostic and d is not None:
                pd_norm = _norm(pd, student)
                adv_norm = _norm(adv, student)
                ratio = weight * adv_norm / (pd_norm + 1e-12)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                student.parameters(), config["grad_clip"], error_if_nonfinite=True
            )
            opt.step()
            with torch.no_grad():
                for avg, p in zip(ema.parameters(), student.parameters()):
                    avg.lerp_(p, 1 - config["ema_decay"])
                for avg, p in zip(ema.buffers(), student.buffers()):
                    avg.copy_(p)
            synchronize(device)
            if diagnostic and d is None:
                pd_norm, adv_norm, ratio = float(norm), 0.0, 0.0
            seconds = time.perf_counter() - start
            elapsed += seconds
            row = dict(
                step=step,
                global_step=parent["step"] + step,
                pd_loss=pd.item(),
                adv_loss=adv.item(),
                d_loss=loss_d.item(),
                g_loss=loss.item(),
                grad_norm=float(norm),
                pd_grad_norm=pd_norm,
                adv_grad_norm=adv_norm,
                grad_ratio=ratio,
                seconds=seconds,
                elapsed_seconds=elapsed,
            )
            history.append(row)
            writer.writerow(row)
            stream.flush()
            if diagnostic:
                print(
                    f"{branch} {step}/{steps} PD={row['pd_loss']:.6g} "
                    f"ratio={ratio:.4g} {elapsed:.1f} с",
                    flush=True,
                )
            if step % 50 == 0 or step == steps:
                save()

    result = {
        **identity,
        "config": config,
        "completed_steps": len(history),
        "global_step": parent["step"] + len(history),
        "training_seconds": elapsed,
        "teacher_unchanged": state_hash(teacher.state_dict())
        == identity["teacher_hash"],
        "student_changed": state_hash(student.state_dict())
        != identity["initial_student_hash"],
        "stream_sha256": digest.hex(),
        "history": history,
        "environment": environment(device),
        "checkpoint_sha256": sha256_file(path),
    }
    write_json(output / "result.json", result)
    return result


def finetune(root, out, steps=1000, device="auto", branch="all"):
    """Бюджет каждой ветви измеряется в обновлениях после общего старта."""
    from torchvision.datasets import CIFAR10

    if steps < 1:
        raise ValueError("Нужно хотя бы одно обновление")
    root, device = Path(root), choose_device(device)
    teacher, schedule, _, _ = load_teacher(root, device)
    checkpoint = root / "artifacts/local/pilot/checkpoint.pt"
    parent = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if parent["step"] != 100:
        raise ValueError("Для общего старта нужны ровно 100 обновлений PD")
    dataset = CIFAR10(root / "data", train=True, download=False)
    ids = torch.load(root / "artifacts/subset_indices.pt", weights_only=True)
    images = (
        torch.from_numpy(dataset.data[ids.numpy()])
        .permute(0, 3, 1, 2)
        .float()
        .div(127.5)
        .sub(1)
    )
    if (
        state_hash(teacher.state_dict()) != parent["teacher_hash"]
        or state_hash({"images": images}) != parent["image_hash"]
        or coarsen_grid(parent["teacher_grid"]) != parent["student_grid"]
    ):
        raise ValueError("Учитель, сетка или подвыборка отличаются от этапа 1")
    identity = {
        "parent_sha256": sha256_file(checkpoint),
        "parent_step": parent["step"],
        "teacher_hash": parent["teacher_hash"],
        "image_hash": parent["image_hash"],
        "initial_student_hash": state_hash(parent["student"]),
        "teacher_grid": parent["teacher_grid"],
        "student_grid": parent["student_grid"],
    }
    results = {}
    for name in BRANCHES if branch == "all" else [branch]:
        result = _branch(
            teacher,
            schedule,
            images,
            parent,
            identity,
            name,
            steps,
            Path(out) / name,
            device,
        )
        if not result["teacher_unchanged"] or not result["student_changed"]:
            raise RuntimeError(f"{name}: ошибка обновления весов")
        results[name] = result
    if len({r["stream_sha256"] for r in results.values()}) != 1:
        raise RuntimeError("Ветви получили разные данные, переходы или шумы")
    return results
