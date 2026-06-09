"""절제연구 CLI (노트북 없이 실행).

예:
    cd PRISM
    python -m ablation.run --name mean --dataset Toys_and_Games
    python -m ablation.run --name first --batch-size 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ablation.shared import (  # noqa: E402
    ABLATION_ORDER,
    default_save_dir,
    load_and_split,
    resolve_data_path,
    seed_everything,
    summarize_results,
    train_and_evaluate,
)


def main():
    parser = argparse.ArgumentParser(description="PRISM ablation study")
    parser.add_argument(
        "--name",
        choices=ABLATION_ORDER,
        required=True,
        help="ablation key: text, first, mean, max, attention_image",
    )
    parser.add_argument("--dataset", default="Sports_and_Outdoors")
    parser.add_argument("--data", default=None, help="final.parquet 직접 지정")
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    data_path = Path(args.data) if args.data else resolve_data_path(args.dataset)
    save_dir = Path(args.save_dir) if args.save_dir else default_save_dir()

    hp = {}
    if args.batch_size is not None:
        hp["batch_size"] = args.batch_size
    if args.epochs is not None:
        hp["epochs"] = args.epochs

    print(f"data: {data_path}")
    print(f"save: {save_dir}")
    data = load_and_split(data_path)
    train_and_evaluate(args.name, data, data_path=data_path, save_dir=save_dir, hyperparams=hp or None)


if __name__ == "__main__":
    main()
