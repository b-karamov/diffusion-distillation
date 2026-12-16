"""Иллюстрации для сравнения DDIM, дистилляции и ветвей с дискриминатором."""

import csv

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image

MODELS = {
    "teacher64": ("DDIM-64", "#29405D"),
    "teacher32": ("DDIM-32", "#687180"),
    "pd": ("PD", "#096BD9"),
    "gan1e-5": ("GAN · 10⁻⁵", "#00846C"),
    "gan1e-4": ("GAN · 10⁻⁴", "#AA5700"),
    "gan1e-3": ("GAN · 10⁻³", "#B62D68"),
}
INK, MUTED, GRID = "#14283E", "#465F76", "#DDE5ED"


def _figure(height, title, caption):
    fig = Figure(figsize=(12.8, height), dpi=150, facecolor="white")
    fig.text(0.03, 1 - 0.39 / height, title, size=17, weight="bold", color=INK)
    fig.text(0.03, 1 - 0.68 / height, caption, size=11, color=MUTED)
    return fig


def _samples(results, folders):
    fig = _figure(
        9.3,
        "Генерация из одинакового начального шума",
        "В столбце сохраняется один и тот же шум. Указан вес GAN-потери при дообучении PD. Размер изображения — 32 × 32.",
    )
    width, height = fig.bbox.size
    for i, (name, (label, color)) in enumerate(MODELS.items()):
        y = 24 + (5 - i) * 200
        fig.text(
            0.03,
            (y + 96) / height,
            label,
            size=13,
            va="center",
            color=color,
            weight="bold",
        )
        for j in range(8):
            x = 292 + 200 * j
            if i == 0:
                fig.text(
                    (x + 96) / width,
                    (y + 210) / height,
                    f"{j:02d}",
                    ha="center",
                    size=10,
                    color=MUTED,
                )
            with Image.open(folders[name] / f"{j:06d}.png") as image:
                pixels = image.convert("RGB").resize(
                    (192, 192), Image.Resampling.NEAREST
                )
                fig.figimage(np.asarray(pixels), xo=x, yo=y, origin="upper")
    fig.savefig(results / "samples.png")


def _examples(results, folders):
    with (results / "paired.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    def gain(row):
        return float(row["teacher32"]) - float(row["pd"])

    selected = [max(rows, key=gain), min(rows, key=gain)]
    fig = _figure(
        5.85,
        "Где дистилляция помогает и где ошибается",
        "Сверху — наибольшее снижение ошибки после PD, снизу — наибольший рост. Числа показывают MAE к DDIM-64.",
    )
    width, height = fig.bbox.size
    for j, (name, (label, color)) in enumerate(MODELS.items()):
        x = 138 + 295 * j
        fig.text(
            (x + 128) / width,
            0.79,
            label,
            size=12,
            ha="center",
            color=color,
            weight="bold",
        )
        for i, row in enumerate(selected):
            y = 393 - 326 * i
            idx = int(row["index"])
            if j == 0:
                fig.text(
                    0.021,
                    (y + 128) / height,
                    f"{idx:03d}",
                    size=12,
                    color=MUTED,
                    va="center",
                )
            with Image.open(folders[name] / f"{idx:06d}.png") as image:
                pixels = image.resize((256, 256), Image.Resampling.NEAREST)
                fig.figimage(np.asarray(pixels), xo=x, yo=y, origin="upper")
            value = "Эталон" if j == 0 else _number(float(row[name]), 2)
            fig.text(
                (x + 128) / width,
                (y - 38) / height,
                value,
                size=11,
                ha="center",
                color=color,
            )
    fig.savefig(results / "examples.png")


def _number(value, digits):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def _comparison(results, metrics):
    count = f"{int(metrics['pd']['count']):,}".replace(",", " ")
    fig = _figure(
        5.3,
        "Качество, время генерации и разнообразие",
        f"В каждой выборке {count} изображений. У DDIM-32 и всех учеников по 32 вызова U-Net на изображение.",
    )
    panels = [
        ("fid", "Clean-FID ↓", "CIFAR-10 train · 50 000", 3),
        ("batch1_ms", "Задержка ↓", "Миллисекунды, B = 1", 1),
        ("diversity", "Разнообразие ↑", "1 − средний косинус", 5),
    ]
    for j, (field, title, unit, decimals) in enumerate(panels):
        ax = fig.add_axes([0.153 + 0.287 * j, 0.12, 0.185, 0.57])
        ax.text(
            0, 1.17, title, transform=ax.transAxes, weight="bold", size=13, color=INK
        )
        ax.text(0, 1.06, unit, transform=ax.transAxes, size=10, color=MUTED)
        for i, (name, (label, color)) in enumerate(MODELS.items()):
            value = float(metrics[name][field])
            ax.axhline(i, color=GRID, lw=0.8, zorder=0)
            ax.scatter(value, i, s=87, color=color, edgecolor="white", zorder=2)
            ax.text(
                1.055,
                i,
                _number(value, decimals),
                color=color,
                size=11,
                weight="bold",
                va="center",
                transform=ax.get_yaxis_transform(),
            )
            if j == 0:
                ax.text(
                    -0.665,
                    i,
                    label,
                    va="center",
                    color=color,
                    weight="bold",
                    size=11,
                    transform=ax.get_yaxis_transform(),
                )
        ax.set_ylim(5.5, -0.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.margins(x=0.09)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, _: f"{x:.6g}".replace(".", ","))
        )
        ax.tick_params(axis="x", colors=MUTED, length=0, labelsize=9)
        ax.grid(axis="x", color=GRID, ls=":", lw=0.8)
    fig.savefig(results / "comparison.png")


def _training(results, rows):
    fig = _figure(
        8.7,
        "Динамика дообучения после общего старта",
        "Потери усреднены по блокам из 25 обновлений. Выше пунктира норма градиента GAN превышает норму градиента PD.",
    )
    keys = list(MODELS)[2:]
    handles = [
        Line2D([], [], lw=2.2, color=MODELS[k][1], label=MODELS[k][0]) for k in keys
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.021, 0.91),
        frameon=False,
        ncol=4,
        fontsize=11,
        labelcolor="linecolor",
    )
    panels = [
        ("pd_loss", "Ошибка предсказания шума · MSE"),
        ("grad_ratio", "Вклад GAN в градиент G · λ‖∇GAN‖ / ‖∇PD‖"),
        ("adv_loss", "Потеря G без множителя λ · −D(x̂₀)"),
        ("d_loss", "Потеря дискриминатора · hinge"),
    ]
    for i, (field, title) in enumerate(panels):
        ax = fig.add_axes(
            [0.075 + (i % 2) * 0.485, 0.535 - (i // 2) * 0.43, 0.403, 0.242]
        )
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK, pad=13)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, labelsize=9, pad=7)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.set_xlabel("Обновления ученика", color=MUTED, fontsize=10)
        if field in ("pd_loss", "grad_ratio"):
            ax.set_yscale("log")
            ax.minorticks_off()
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: _number(x, 2)))
        if field == "grad_ratio":
            ax.axhline(1, color=MUTED, ls="--", lw=1.1)
        for name in keys if field == "pd_loss" else keys[1:]:
            data = [r for r in rows if r["branch"] == name and r[field]]
            steps = [int(r["step"]) for r in data]
            values = [float(r[field]) for r in data]
            if field != "grad_ratio":
                blocks = range(0, len(data), 25)
                steps = [steps[min(start + 24, len(data) - 1)] for start in blocks]
                values = [np.mean(values[start : start + 25]) for start in blocks]
            ax.plot(
                steps,
                values,
                color=MODELS[name][1],
                lw=1.8,
                marker="o",
                markersize=3.0,
                markeredgecolor="white",
                markeredgewidth=0.6,
            )
            ax.set_xlim(-0.02 * max(steps), 1.02 * max(steps))
    fig.savefig(results / "training.png")


def plot_results(results, folders):
    """По одному набору таблиц и парных генераций строятся четыре иллюстрации."""
    with (results / "metrics.csv").open(newline="", encoding="utf-8") as f:
        metrics = {row["branch"]: row for row in csv.DictReader(f)}
    with (results / "training.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    _samples(results, folders)
    _examples(results, folders)
    _comparison(results, metrics)
    _training(results, rows)
