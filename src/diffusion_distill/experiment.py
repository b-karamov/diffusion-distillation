"""Сравнение исходной U-Net, PD и PD с тремя весами GAN-loss."""

import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import project
from .artifacts import (
    choose_device,
    environment,
    sha256_file,
    state_hash,
    synchronize,
    uint8_images,
    write_json,
)
from .evaluation import benchmark, generate_images
from .finetune import BRANCHES, FIELDS
from .schedule import (
    coarsen_grid,
    distillation_target,
    leading_grid,
    predict_epsilon,
    sample_ddim,
    triplets,
)

MODELS = ("teacher64", "teacher32", *BRANCHES)
TEACHER_GRID = leading_grid(64)
STUDENT_GRID = coarsen_grid(TEACHER_GRID)


def _load_ema(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if tuple(state["student_grid"]) != STUDENT_GRID:
        raise ValueError(f"{checkpoint}: ожидалась вложенная сетка DDIM-32")
    model.load_state_dict(state["ema"], strict=True)


def _training(out):
    runs = {}
    for branch, weight in BRANCHES.items():
        folder = out / branch
        run = json.loads((folder / "result.json").read_text())
        if (
            run["branch"] != branch
            or run["lambda_gan"] != weight
            or not run["teacher_unchanged"]
            or not run["student_changed"]
            or run["checkpoint_sha256"] != sha256_file(folder / "checkpoint.pt")
        ):
            raise ValueError(f"Манифест обучения {branch} расходится с чекпоинтом")
        runs[branch] = run
    for field in (
        "parent_sha256",
        "completed_steps",
        "stream_sha256",
        "teacher_hash",
        "image_hash",
        "config",
    ):
        if any(run[field] != runs["pd"][field] for run in runs.values()):
            raise ValueError(f"Ветви расходятся по полю {field}")
    return runs


def _reuse_baseline(root, model, schedule, noise, manifest, device):
    folder = root / "artifacts/baseline"
    if not (folder / "generation.json").is_file():
        return False
    saved = json.loads((folder / "generation.json").read_text())
    identity = saved["identity"]
    expected = dict(
        model_state_sha256=state_hash(model.state_dict()),
        model_revision=manifest["model"]["revision"],
        schedule_sha256=state_hash({"alphas_cumprod": schedule.alphas_cumprod}),
        latents_hash=state_hash({"latents": noise}),
        grid=list(TEACHER_GRID),
        batch_size=32,
        dtype=str(noise.dtype),
    )
    return (
        saved["completed_count"] == len(noise)
        and saved["nfe_per_image"] == 64
        and identity["environment"] == environment(device)
        and all(identity.get(k) == v for k, v in expected.items())
    )


def generate(root, out, count, device):
    model, schedule, _, manifest = project.load_teacher(root, device)
    noise = project.load_noise(root, manifest)
    if not 8 <= count <= len(noise):
        raise ValueError(f"Размер выборки от 8 до {len(noise)}")
    runs = _training(out)
    if (
        sha256_file(root / "artifacts/local/pilot/checkpoint.pt")
        != runs["pd"]["parent_sha256"]
    ):
        raise ValueError("Сменился общий чекпоинт дообучения")
    if state_hash(model.state_dict()) != runs["pd"]["teacher_hash"]:
        raise ValueError("Исходные веса отличаются от учителя при обучении")
    cache = out / f"eval{count}"
    folders = {}
    for branch in MODELS:
        print(f"Генерация {branch}", flush=True)
        if branch == "teacher64" and _reuse_baseline(
            root, model, schedule, noise, manifest, device
        ):
            folders[branch] = root / "artifacts/baseline/images"
            print(f"Первые {count} изображений из проверенного прогона этапа 1")
            continue
        if branch in BRANCHES:
            _load_ema(model, out / branch / "checkpoint.pt")
        grid = TEACHER_GRID if branch == "teacher64" else STUDENT_GRID
        folder = cache / branch
        previous = out / "eval5000" / branch
        extend = count == 10000 and (previous / "generation.json").is_file()
        generate_images(
            model,
            noise[:count],
            schedule,
            grid,
            folder,
            batch_size=32,
            device=device,
            prefix_dir=previous if extend else None,
        )
        folders[branch] = folder / "images"
    return folders, runs


def demo(branch="auto", seed=42, count=4, device="auto", root=Path("."), out=None):
    """Сетка из свежего гауссова шума. Время охватывает только DDIM."""
    from safetensors.torch import load_file

    root, device = Path(root), choose_device(device)
    out = Path(out) if out else root / "artifacts/stage2"
    weights = root / "weights"
    if branch == "auto":
        has_pd = (out / "pd/checkpoint.pt").is_file() or (
            weights / "pd.safetensors"
        ).is_file()
        branch = "pd" if has_pd else "teacher32"
    if branch not in MODELS or not 1 <= count <= 32:
        raise ValueError("Нужны имя модели из MODELS и 1–32 изображения")
    checkpoint = out / branch / "checkpoint.pt"
    ema = weights / f"{branch}.safetensors"
    if branch in BRANCHES and not (checkpoint.is_file() or ema.is_file()):
        raise FileNotFoundError(
            f"Для {branch} нужны веса в {ema} или {checkpoint}. "
            f"Команда обучения: python train.py --branch {branch} --steps 1000"
        )
    spec = json.loads((root / "configs/model.json").read_text())
    snapshot = project.model_snapshot(root.resolve(), spec)
    model, schedule, _ = project.load_unet(snapshot, device)
    if branch in BRANCHES:
        if checkpoint.is_file():
            _load_ema(model, checkpoint)
        else:
            model.load_state_dict(load_file(ema), strict=True)
    grid = TEACHER_GRID if branch == "teacher64" else STUDENT_GRID
    noise = torch.randn(
        (count, 3, 32, 32), generator=torch.Generator().manual_seed(seed)
    ).to(device)
    synchronize(device)
    start = time.perf_counter()
    samples = sample_ddim(model, noise, schedule, grid)
    synchronize(device)
    seconds = time.perf_counter() - start
    columns = min(4, count)
    image = Image.new(
        "RGB", (columns * 32, ((count + columns - 1) // columns) * 32), "white"
    )
    for i, pixels in enumerate(uint8_images(samples.images).numpy()):
        image.paste(Image.fromarray(pixels), (32 * (i % columns), 32 * (i // columns)))
    return image.resize(
        (image.width * 6, image.height * 6), Image.Resampling.NEAREST
    ), {
        "branch": branch,
        "seed": seed,
        "count": count,
        "nfe": samples.nfe_per_image,
        "seconds": seconds,
        "device": str(device),
    }


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def training_table(runs, results):
    _write_rows(
        results / "training.csv",
        [
            {"branch": branch, **{key: sample[key] for key in FIELDS}}
            for branch, run in runs.items()
            for sample in run["history"]
        ],
    )


@torch.no_grad()
def transitions(root, out, results, device):
    """Проверка двух шагов против одного на 16 примерах каждого перехода."""
    from torchvision.datasets import CIFAR10

    model, schedule, _, _ = project.load_teacher(root, device)
    test = CIFAR10(root / "data", train=False, download=False)
    rng = torch.Generator().manual_seed(15122026)
    ids = torch.randperm(len(test), generator=rng)[:512]
    clean = (
        torch.from_numpy(test.data[ids.numpy()]).permute(0, 3, 1, 2).float() / 127.5 - 1
    )
    noise = torch.randn(clean.shape, generator=rng)
    times = torch.tensor(triplets(TEACHER_GRID)).repeat(16, 1)
    batches = []
    for i in range(0, len(ids), 32):
        t, middle, s = times[i : i + 32].unbind(1)
        x = schedule.add_noise(
            clean[i : i + 32].to(device), noise[i : i + 32].to(device), t
        )
        target = distillation_target(model, x, t, middle, s, schedule)
        batches.append((x, t, s, target))
    rows = []
    for branch in ("teacher32", "pilot", *BRANCHES):
        if branch == "pilot":
            _load_ema(model, root / "artifacts/local/pilot/checkpoint.pt")
        elif branch in BRANCHES:
            _load_ema(model, out / branch / "checkpoint.pt")
        errors, endpoints = [], []
        for x, t, s, target in batches:
            eps = predict_epsilon(model, x, t)
            finish = schedule.step(x, eps, t, s)
            errors.append((eps - target.epsilon).square().mean((1, 2, 3)).cpu())
            endpoints.append((finish - target.endpoint).square().mean((1, 2, 3)).cpu())
        mse = torch.stack(endpoints).double()
        if branch == "teacher32":
            baseline = mse
        rows.append(
            dict(
                branch=branch,
                epsilon_mse=torch.cat(errors).double().mean().item(),
                endpoint_mse=mse.mean().item(),
                wins=int((mse < baseline).sum()),
                strata_wins=int((mse.mean(0) < baseline.mean(0)).sum()),
            )
        )
        print(branch, "MSE перехода", rows[-1]["endpoint_mse"], flush=True)
    _write_rows(results / "transitions.csv", rows)
    return rows


def paired_errors(folders, count, results):
    """Средняя абсолютная разность каналов PNG на одном и том же шуме."""
    rows = []
    for i in range(count):
        pixels = {}
        for branch, folder in folders.items():
            with Image.open(folder / f"{i:06d}.png") as image:
                pixels[branch] = np.asarray(image, dtype=np.int16)
        row = {"index": i}
        for branch in MODELS[1:]:
            row[branch] = float(np.abs(pixels[branch] - pixels["teacher64"]).mean())
        rows.append(row)
    _write_rows(results / "paired.csv", rows)
    return rows


def rgb_extremes(root, folders, count, results):
    """Доли каналов со значением 0 или 255 в исходных RGB и готовых PNG."""
    from torchvision.datasets import CIFAR10

    def fractions(name, images):
        low = high = size = 0
        for pixels in images:
            low += np.count_nonzero(pixels == 0)
            high += np.count_nonzero(pixels == 255)
            size += pixels.size
        return dict(
            branch=name,
            count=size // (3 * 32 * 32),
            at_zero=low / size,
            at_255=high / size,
            total=(low + high) / size,
        )

    def read_pixels(folder):
        for i in range(count):
            with Image.open(folder / f"{i:06d}.png") as image:
                yield np.asarray(image)

    real = CIFAR10(root / "data", train=True, download=False).data
    rows = [fractions("cifar10_train", real)]
    rows.extend(
        fractions(name, read_pixels(folder)) for name, folder in folders.items()
    )
    _write_rows(results / "rgb.csv", rows)
    return rows


def _diversity(features):
    """Среднее расстояние 1 − cos по различным парам без матрицы N × N."""
    x = features.astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    total = x.sum(axis=0)
    n = len(x)
    return float(1 - (total @ total - n) / (n * (n - 1)))


def _score(root, folders, count, device):
    from cleanfid import fid
    from cleanfid.downloads_helper import check_download_inception
    from cleanfid.inception_torchscript import InceptionV3W

    assets = json.loads((root / "configs/metric_assets.json").read_text())
    weights = Path(check_download_inception(str(root / ".cache")))
    if sha256_file(weights) != assets["inception"]["sha256"]:
        raise ValueError("Контрольная сумма Inception не совпала")
    ref = fid.get_reference_statistics("cifar10", 32, mode="clean", split="train")
    stats = Path(fid.__file__).parent / "stats" / assets["reference"]["file"]
    if sha256_file(stats) != assets["reference"]["sha256"]:
        raise ValueError("Проверьте статистики CIFAR-10 train")
    net = (
        InceptionV3W(str(weights.parent), download=False, resize_inside=False)
        .eval()
        .to(device)
    )
    scores = {}
    for branch, folder in folders.items():
        paths = [str(folder / f"{i:06d}.png") for i in range(count)]
        features = fid.get_files_features(
            paths,
            model=net,
            device=device,
            num_workers=0,
            batch_size=64,
            mode="clean",
            verbose=False,
        )
        if features.shape != (count, 2048) or not np.isfinite(features).all():
            raise ValueError(f"{branch}: неверная матрица признаков")
        score = float(
            fid.frechet_distance(
                features.mean(axis=0), np.cov(features, rowvar=False), *ref
            )
        )
        scores[branch] = dict(fid=score, diversity=_diversity(features))
        print(branch, scores[branch], flush=True)
    return scores


def _timings(root, out, device, full):
    model, schedule, _, manifest = project.load_teacher(root, device)
    noise = project.load_noise(root, manifest)
    # Смена порядка между сериями распределяет влияние фоновой нагрузки.
    original = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    timings = {}
    for run in range(3 if full else 1):
        order = MODELS[2 * run :] + MODELS[: 2 * run]
        for position, branch in enumerate(order):
            if branch in BRANCHES:
                _load_ema(model, out / branch / "checkpoint.pt")
            else:
                model.load_state_dict(original, strict=True)
            grid = TEACHER_GRID if branch == "teacher64" else STUDENT_GRID
            print(f"{branch}, серия {run + 1}", flush=True)
            result = benchmark(
                model,
                noise,
                schedule,
                grid,
                batch_sizes=(1,),
                warmup=(5 if full else 1) if run == 0 else 0,
                series=1,
                repeats=10 if full else 5,
                device=device,
            )
            if run == 0:
                timings[branch] = dict(result, order=[position + 1])
                continue
            data = timings[branch]
            data["series"] += 1
            data["order"].append(position + 1)
            total, current = data["timings"][0], result["timings"][0]
            total["batch_seconds"].extend(current["batch_seconds"])
            total["series_mean_seconds"].extend(current["series_mean_seconds"])
            mean = statistics.mean(total["batch_seconds"])
            total.update(
                mean_batch_seconds=mean,
                mean_image_seconds=mean,
                std_batch_seconds=statistics.stdev(total["batch_seconds"]),
                images_per_second=1 / mean,
            )
    return timings


def evaluate(root, count, device="auto", out=None, results=None, full_timing=False):
    """Единый протокол генерации, независимых замеров и расчёта метрик."""
    from .plots import plot_results

    root, device = Path(root), choose_device(device)
    out = Path(out) if out else root / "artifacts/stage2"
    results = Path(results) if results else root / "results/stage2"
    folders, runs = generate(root, out, count, device)
    training_table(runs, results)
    paired = paired_errors(folders, count, results)
    rgb_extremes(root, folders, count, results)
    probe = transitions(root, out, results, device)
    timing = _timings(root, out, device, full_timing)
    scores = _score(root, folders, count, device)
    rows, generations = [], {}
    for branch, folder in folders.items():
        run = runs.get(branch, {})
        history = run.get("history", [])
        batch = timing[branch]["timings"][0]
        gen = json.loads((folder.parent / "generation.json").read_text())
        if gen["nfe_per_image"] != batch["nfe_per_image"]:
            raise ValueError("При измерении времени и FID получены разные NFE")
        generations[branch] = gen
        rows.append(
            dict(
                branch=branch,
                lambda_gan=BRANCHES.get(branch),
                updates=run.get("completed_steps", 0),
                nfe=batch["nfe_per_image"],
                count=count,
                fid=scores[branch]["fid"],
                batch1_ms=batch["mean_batch_seconds"] * 1000,
                images_per_second=batch["images_per_second"],
                diversity=scores[branch]["diversity"],
                pd_loss=statistics.mean(r["pd_loss"] for r in history[-20:])
                if history
                else None,
                grad_ratio=statistics.median(
                    r["grad_ratio"] for r in history if r["grad_ratio"] is not None
                )
                if history
                else None,
            )
        )
    protocol = dict(
        environment=environment(device),
        metric="Clean-FID clean",
        generated_count=count,
        reference="CIFAR-10 train 50000",
        noise=json.loads((root / "artifacts/prepare.json").read_text())["noise"],
        diversity="1 − средний косинус по всем различным парам признаков Inception",
        training={
            b: {k: v for k, v in r.items() if k != "history"} for b, r in runs.items()
        },
        generation=generations,
        benchmark=timing,
        mae_to_teacher64={b: statistics.mean(r[b] for r in paired) for b in MODELS[1:]},
        metrics=rows,
        transitions=dict(seed=15122026, count=512, split="test", metrics=probe),
    )
    write_json(results / "metrics.json", protocol)
    _write_rows(results / "metrics.csv", rows)
    plot_results(results, folders)
    return rows
