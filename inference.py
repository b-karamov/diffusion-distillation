"""Живая генерация или оценка шести моделей на одинаковом наборе шумов."""

import argparse
from pathlib import Path

from diffusion_distill.experiment import MODELS, demo, evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("auto", *MODELS), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--count",
        type=int,
        help="Размер выборки на модель (8–10000) или число изображений для демонстрации (1–32)",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/stage2"))
    parser.add_argument("--image", type=Path, default=Path("artifacts/stage2/demo.png"))
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Сравнить все модели на фиксированных шумах",
    )
    parser.add_argument("--results", type=Path, default=Path("results/stage2"))
    parser.add_argument(
        "--full-timing", action="store_true", help="5 прогревов и 3 серии по 10 замеров"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.evaluate:
        if args.count is None or not 8 <= args.count <= 10000:
            parser.error("Для оценки укажите --count от 8 до 10000")
        evaluate(
            root,
            args.count,
            args.device,
            args.out,
            args.results,
            args.full_timing,
        )
    else:
        image, info = demo(
            args.branch,
            args.seed,
            4 if args.count is None else args.count,
            args.device,
            root,
            args.out,
        )
        args.image.parent.mkdir(parents=True, exist_ok=True)
        image.save(args.image)
        print(info, args.image)
