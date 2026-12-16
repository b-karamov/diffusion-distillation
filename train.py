"""Дообучение ветвей с общим начальным состоянием PD-32."""

import argparse
import json
from pathlib import Path

from diffusion_distill import project
from diffusion_distill.finetune import BRANCHES, finetune

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Число обновлений каждой ветви после пилота (по умолчанию 1000)",
    )
    parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "mps", "cuda")
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/stage2"))
    parser.add_argument("--branch", default="all", choices=("all", *BRANCHES))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not (root / "artifacts/prepare.json").exists():
        project.prepare(root)
    pilot = root / "artifacts/local/pilot/result.json"
    if not pilot.exists() or json.loads(pilot.read_text())["completed_steps"] < 100:
        project.pilot(root, args.device, max_steps=100, max_seconds=1200)
    finetune(root, args.out, args.steps, args.device, args.branch)
