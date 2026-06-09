"""
PRISM 절제연구 공통 유틸.

`main.py` / `src/` 파이프라인과 분리되어 있으며, 동일한 final.parquet 스키마를 사용한다.
이미지 재다운로드 없이 `review_image_vgg` 컬럼만으로 학습한다.
"""

from __future__ import annotations

import json
import os
import random as python_random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import backend as keras_backend
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Concatenate,
    Dense,
    Dropout,
    Embedding,
    Flatten,
    Input,
    Layer,
    Multiply,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from model.prism import AttentionPooling, GMU

# ---------------------------------------------------------------------------
# Paths (repo root 기준)
# ---------------------------------------------------------------------------

DEFAULT_DATASET = "Sports_and_Outdoors"


def resolve_repo_root() -> Path:
    """PRISM 레포 루트 (`main.py` 존재 디렉터리) 탐색."""
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "main.py").exists() and (p / "ablation").is_dir():
            return p
    return Path.cwd()


def resolve_data_path(dataset: str = DEFAULT_DATASET) -> Path:
    """final.parquet 경로 (로컬 → RunPod → cwd 순)."""
    root = resolve_repo_root()
    candidates = [
        root / "data" / "processed" / f"{dataset}_final.parquet",
        Path(f"/workspace/{dataset}_final.parquet"),
        Path(f"./{dataset}_final.parquet"),
        Path(f"./data/processed/{dataset}_final.parquet"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def default_save_dir() -> Path:
    d = resolve_repo_root() / "ablation" / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def seed_everything(num_seed: int = 42) -> None:
    tf.random.set_seed(num_seed)
    np.random.seed(num_seed)
    python_random.seed(num_seed)
    os.environ["PYTHONHASHSEED"] = str(num_seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_and_split(
    data_path: str | Path,
    test_size_temp: float = 0.3,
    test_size_val: float = 2 / 3,
    random_state: int = 42,
):
    """7:1:2 split + LabelEncoder. Returns dict of arrays."""
    df = pd.read_parquet(data_path)
    used = ["user_id", "parent_asin", "review_roberta", "review_image_vgg", "rating"]
    df = df.dropna(subset=used).copy()

    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    df["user_id"] = user_encoder.fit_transform(df["user_id"])
    df["parent_asin"] = item_encoder.fit_transform(df["parent_asin"])

    n_users = int(df["user_id"].nunique())
    n_items = int(df["parent_asin"].nunique())

    df_train, df_temp = train_test_split(df, test_size=test_size_temp, random_state=random_state)
    df_val, df_test = train_test_split(df_temp, test_size=test_size_val, random_state=random_state)
    df_train = df_train.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    max_images = max(len(x) for x in df["review_image_vgg"])

    def to_roberta(series):
        return np.stack(series.apply(lambda x: np.asarray(x, dtype=np.float32)).values)

    def to_vgg_padded(series, max_imgs):
        stacks = []
        for row in series:
            vecs = [np.asarray(v, dtype=np.float32).reshape(-1) for v in row]
            stacks.append(np.stack(vecs, axis=0))
        out = np.zeros((len(stacks), max_imgs, 4096), dtype=np.float32)
        for i, s in enumerate(stacks):
            out[i, : s.shape[0]] = s
        return out

    def to_vgg_first(series):
        out = np.zeros((len(series), 4096), dtype=np.float32)
        for i, row in enumerate(series):
            for v in row:
                arr = np.asarray(v, dtype=np.float32).reshape(-1)
                if np.any(arr != 0):
                    out[i] = arr
                    break
        return out

    pack = {}
    for name, part in [("train", df_train), ("val", df_val), ("test", df_test)]:
        pack[f"user_id_{name}"] = part["user_id"].values
        pack[f"item_id_{name}"] = part["parent_asin"].values
        pack[f"roberta_{name}"] = to_roberta(part["review_roberta"])
        pack[f"vgg_seq_{name}"] = to_vgg_padded(part["review_image_vgg"], max_images)
        pack[f"vgg_first_{name}"] = to_vgg_first(part["review_image_vgg"])
        pack[f"y_{name}"] = part["rating"].values

    pack["n_users"] = n_users
    pack["n_items"] = n_items
    pack["max_images"] = max_images
    pack["shapes"] = {
        "train": df_train.shape,
        "val": df_val.shape,
        "test": df_test.shape,
    }
    return pack


# ---------------------------------------------------------------------------
# Ablation-only layers
# ---------------------------------------------------------------------------


class MaskedMeanPooling(Layer):
    def call(self, image_features):
        valid_mask = tf.cast(
            tf.reduce_any(tf.not_equal(image_features, 0.0), axis=-1),
            image_features.dtype,
        )
        summed = tf.reduce_sum(image_features * valid_mask[:, :, None], axis=1)
        counts = tf.maximum(tf.reduce_sum(valid_mask, axis=1, keepdims=True), 1.0)
        return summed / counts


class MaskedMaxPooling(Layer):
    def call(self, image_features):
        valid_per_slot = tf.reduce_any(tf.not_equal(image_features, 0.0), axis=-1)
        minus_inf = tf.fill(tf.shape(image_features), tf.constant(-1e9, dtype=image_features.dtype))
        masked = tf.where(valid_per_slot[:, :, None], image_features, minus_inf)
        pooled = tf.reduce_max(masked, axis=1)
        has_any_valid = tf.reduce_any(valid_per_slot, axis=1, keepdims=True)
        return tf.where(has_any_valid, pooled, tf.zeros_like(pooled))


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------


def _mlp_head(concat_tensor, dropout: float):
    h = Dense(512, activation="relu")(concat_tensor)
    h = Dropout(dropout)(h)
    h = Dense(128, activation="relu")(h)
    h = Dropout(dropout)(h)
    return Dense(1, activation="linear", name="rating_prediction")(h)


def build_first_image_model(n_users, n_items, id_dim, dropout, gmu_dim=768):
    """PRISM과 동일. Attention 대신 첫 non-zero 이미지 1장."""
    user_in = Input(shape=(), dtype="int64", name="user_input")
    user_emb = Flatten()(Embedding(n_users + 1, id_dim)(user_in))
    item_in = Input(shape=(), dtype="int64", name="item_input")
    item_emb = Flatten()(Embedding(n_items + 1, id_dim)(item_in))
    interaction = Multiply(name="interaction")([user_emb, item_emb])

    text_in = Input(shape=(768,), name="text_input")
    text_feat = Dropout(dropout)(text_in)
    image_in = Input(shape=(4096,), name="image_input")
    image_feat = Dropout(dropout)(image_in)

    multimodal = GMU(output_dim=gmu_dim)([text_feat, image_feat])
    out = _mlp_head(Concatenate()([multimodal, interaction]), dropout)
    return Model([user_in, item_in, text_in, image_in], out)


def build_pooled_image_model(n_users, n_items, id_dim, dropout, pool_mode: str):
    """mean / max / attention — image only + MF."""
    user_in = Input(shape=(), dtype="int64", name="user_input")
    user_emb = Flatten()(Embedding(n_users + 1, id_dim)(user_in))
    item_in = Input(shape=(), dtype="int64", name="item_input")
    item_emb = Flatten()(Embedding(n_items + 1, id_dim)(item_in))
    interaction = Multiply(name="interaction")([user_emb, item_emb])

    image_in = Input(shape=(None, 4096), name="image_input")
    if pool_mode == "mean":
        pooled = MaskedMeanPooling()(image_in)
    elif pool_mode == "max":
        pooled = MaskedMaxPooling()(image_in)
    elif pool_mode == "attention":
        pooled = AttentionPooling(attn_hidden=256)(image_in)
    else:
        raise ValueError(f"unknown pool_mode: {pool_mode}")
    image_feat = Dropout(dropout)(pooled)

    out = _mlp_head(Concatenate()([image_feat, interaction]), dropout)
    return Model([user_in, item_in, image_in], out)


def build_text_only_model(n_users, n_items, id_dim, dropout):
    user_in = Input(shape=(), dtype="int64", name="user_input")
    user_emb = Flatten()(Embedding(n_users + 1, id_dim)(user_in))
    item_in = Input(shape=(), dtype="int64", name="item_input")
    item_emb = Flatten()(Embedding(n_items + 1, id_dim)(item_in))
    interaction = Multiply(name="interaction")([user_emb, item_emb])

    text_in = Input(shape=(768,), name="text_input")
    text_feat = Dropout(dropout)(text_in)

    out = _mlp_head(Concatenate()([text_feat, interaction]), dropout)
    return Model([user_in, item_in, text_in], out)


ABLATION_LABELS = {
    "text": "Text-only (RoBERTa + MF)",
    "first": "First Image (PRISM w/o Attention)",
    "mean": "Mean Pool (image-only + MF)",
    "max": "Max Pool (image-only + MF)",
    "attention_image": "Attention Pool (image-only + MF)",
}

ABLATION_ORDER = ["text", "first", "mean", "max", "attention_image"]


def get_model_builder(ablation_name: str):
    builders = {
        "first": lambda nu, ni, d, dr: build_first_image_model(nu, ni, d, dr),
        "mean": lambda nu, ni, d, dr: build_pooled_image_model(nu, ni, d, dr, "mean"),
        "max": lambda nu, ni, d, dr: build_pooled_image_model(nu, ni, d, dr, "max"),
        "attention_image": lambda nu, ni, d, dr: build_pooled_image_model(
            nu, ni, d, dr, "attention"
        ),
        "text": lambda nu, ni, d, dr: build_text_only_model(nu, ni, d, dr),
    }
    if ablation_name not in builders:
        raise KeyError(f"Unknown ablation: {ablation_name}. Choose from {list(builders)}")
    return builders[ablation_name]


HYPERPARAMS = {
    "id_dim": 64,
    "dropout": 0.1,
    "learning_rate": 0.0001,
    "batch_size": 16,
    "epochs": 100,
    "gmu_dim": 768,
}


def make_early_stopping():
    return EarlyStopping(
        monitor="val_loss",
        min_delta=0.001,
        patience=5,
        verbose=1,
        mode="min",
        restore_best_weights=True,
    )


def train_and_evaluate(
    ablation_name: str,
    data: dict,
    data_path: str | Path,
    save_dir: str | Path | None = None,
    hyperparams: dict | None = None,
):
    """한 ablation 학습 후 test MAE/MSE/RMSE/MAPE 반환 및 JSON 저장."""
    hp = {**HYPERPARAMS, **(hyperparams or {})}
    save_dir = Path(save_dir or default_save_dir())
    save_dir.mkdir(parents=True, exist_ok=True)

    keras_backend.clear_session()
    import gc

    gc.collect()

    build_fn = get_model_builder(ablation_name)
    if ablation_name == "first":
        model = build_first_image_model(
            data["n_users"], data["n_items"], hp["id_dim"], hp["dropout"], hp["gmu_dim"]
        )
    else:
        model = build_fn(data["n_users"], data["n_items"], hp["id_dim"], hp["dropout"])

    if ablation_name == "text":
        x_train = [data["user_id_train"], data["item_id_train"], data["roberta_train"]]
        x_val = [data["user_id_val"], data["item_id_val"], data["roberta_val"]]
        x_test = [data["user_id_test"], data["item_id_test"], data["roberta_test"]]
    elif ablation_name == "first":
        x_train = [
            data["user_id_train"],
            data["item_id_train"],
            data["roberta_train"],
            data["vgg_first_train"],
        ]
        x_val = [
            data["user_id_val"],
            data["item_id_val"],
            data["roberta_val"],
            data["vgg_first_val"],
        ]
        x_test = [
            data["user_id_test"],
            data["item_id_test"],
            data["roberta_test"],
            data["vgg_first_test"],
        ]
    else:
        x_train = [data["user_id_train"], data["item_id_train"], data["vgg_seq_train"]]
        x_val = [data["user_id_val"], data["item_id_val"], data["vgg_seq_val"]]
        x_test = [data["user_id_test"], data["item_id_test"], data["vgg_seq_test"]]

    model.compile(
        optimizer=Adam(learning_rate=hp["learning_rate"]),
        loss="mean_squared_error",
        metrics=["mean_absolute_error", "mean_squared_error"],
    )

    model.fit(
        x_train,
        data["y_train"],
        validation_data=(x_val, data["y_val"]),
        epochs=hp["epochs"],
        batch_size=hp["batch_size"],
        callbacks=[make_early_stopping()],
        verbose=1,
    )

    pred = model.predict(x_test, verbose=0).reshape(-1)
    mae = float(mean_absolute_error(data["y_test"], pred))
    mse = float(mean_squared_error(data["y_test"], pred))
    rmse = float(np.sqrt(mse))
    mape = float(mean_absolute_percentage_error(data["y_test"], pred) * 100.0)

    result = {
        "ablation": ablation_name,
        "label": ABLATION_LABELS.get(ablation_name, ablation_name),
        "data_path": str(data_path),
        "train_shape": list(data["shapes"]["train"]),
        "val_shape": list(data["shapes"]["val"]),
        "test_shape": list(data["shapes"]["test"]),
        "max_images": int(data["max_images"]),
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape,
        **hp,
    }
    out_path = save_dir / f"{ablation_name}_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"saved: {out_path}")
    print(f"MAE={mae:.4f} MSE={mse:.4f} RMSE={rmse:.4f} MAPE={mape:.4f}%")
    return result, model


def summarize_results(save_dir: str | Path | None = None) -> pd.DataFrame:
    """`ablation/results/*_metrics.json` → 요약 DataFrame."""
    save_dir = Path(save_dir or default_save_dir())
    rows = []
    for key in ABLATION_ORDER:
        p = save_dir / f"{key}_metrics.json"
        if not p.exists():
            rows.append(
                {
                    "ablation": key,
                    "label": ABLATION_LABELS[key],
                    "MAE": None,
                    "MSE": None,
                    "RMSE": None,
                    "MAPE": None,
                    "status": "missing",
                }
            )
            continue
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        rows.append(
            {
                "ablation": key,
                "label": d.get("label", ABLATION_LABELS[key]),
                "MAE": d.get("MAE"),
                "MSE": d.get("MSE"),
                "RMSE": d.get("RMSE"),
                "MAPE": d.get("MAPE"),
                "test_n": d.get("test_shape", [None])[0],
                "status": "ok",
            }
        )
    df = pd.DataFrame(rows)
    out_csv = save_dir / "ablation_summary.csv"
    df.to_csv(out_csv, index=False)
    return df
