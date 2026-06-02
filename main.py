"""PRISM 학습/평가 진입점.

전처리(src/ 모듈)로 만든 최종 parquet 를 입력받아 PRISM 모델을 학습하고
test MAE/MSE/RMSE/MAPE 를 출력/저장한다.

사용 예:
    # config.yaml 의 dataset 사용 (data/processed/<dataset>_final.parquet)
    python main.py

    # 데이터 직접 지정
    python main.py --data data/processed/Sports_and_Outdoors_final.parquet

    # 하이퍼파라미터 일부 덮어쓰기
    python main.py --epochs 50 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import os

from src import path as P
from src.data import load_and_split
from src.utils import evaluate_metrics, load_config, make_early_stopping, seed_everything


def main():
    cfg = load_config()
    t = cfg["train"]

    parser = argparse.ArgumentParser(description="PRISM 멀티모달 리뷰 평점 예측")
    parser.add_argument("--data", default=None, help="최종 parquet 경로 (기본: config dataset)")
    parser.add_argument("--save-dir", default=t.get("save_dir", "results"))
    parser.add_argument("--seed", type=int, default=t["seed"])
    parser.add_argument("--epochs", type=int, default=t["epochs"])
    parser.add_argument("--batch-size", type=int, default=t["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=t["learning_rate"])
    args = parser.parse_args()

    data_path = args.data or P.final_parquet(cfg["dataset"])

    seed_everything(args.seed)
    print(f"loading: {data_path}")
    data = load_and_split(
        data_path,
        test_size_temp=t["test_size_temp"],
        test_size_val=t["test_size_val"],
        random_state=args.seed,
    )
    print(f"splits={data['shapes']}  n_users={data['n_users']}  "
          f"n_items={data['n_items']}  max_images={data['max_images']}")

    # TF/모델 import 는 데이터 준비 후 (전처리만 할 때 불필요한 로드 방지)
    from tensorflow.keras.optimizers import Adam

    from model.prism import build_prism

    model = build_prism(
        n_users=data["n_users"],
        n_items=data["n_items"],
        id_dim=t["id_dim"],
        dropout=t["dropout"],
        gmu_dim=t["gmu_dim"],
    )
    model.compile(
        optimizer=Adam(learning_rate=args.learning_rate),
        loss="mean_squared_error",
        metrics=["mean_absolute_error", "mean_squared_error"],
    )

    x_train = [data["user_id_train"], data["item_id_train"], data["roberta_train"], data["vgg_train"]]
    x_val = [data["user_id_val"], data["item_id_val"], data["roberta_val"], data["vgg_val"]]
    x_test = [data["user_id_test"], data["item_id_test"], data["roberta_test"], data["vgg_test"]]

    model.fit(
        x_train, data["y_train"],
        validation_data=(x_val, data["y_val"]),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[make_early_stopping()],
        verbose=1,
    )

    pred = model.predict(x_test, verbose=0)
    metrics = evaluate_metrics(data["y_test"], pred)

    os.makedirs(args.save_dir, exist_ok=True)
    result = {
        "model": "PRISM",
        "data_path": data_path,
        "shapes": {k: list(v) for k, v in data["shapes"].items()},
        "max_images": int(data["max_images"]),
        **metrics,
        **{k: t[k] for k in ("id_dim", "dropout", "gmu_dim")},
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "seed": args.seed,
    }
    out_path = os.path.join(args.save_dir, "prism_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\nsaved: {out_path}")
    print(f"MAE={metrics['MAE']:.4f}  MSE={metrics['MSE']:.4f}  "
          f"RMSE={metrics['RMSE']:.4f}  MAPE={metrics['MAPE']:.4f}%")


if __name__ == "__main__":
    main()
