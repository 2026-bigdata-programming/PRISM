"""데이터 로드 / 필터링 / 텍스트 정제 / 병합 / 학습용 분할.

전처리 파이프라인 (raw → processed):
    1. load_and_filter_streaming : .jsonl.gz 스트리밍 로드 + 기본 필터
    2. filter_users_only         : user 5-core
    3. clean_text                : 리뷰 텍스트 정제
    →  data/processed/<dataset>.pkl  (rid, user_id, parent_asin, clean_text, images, rating)
    5. merge_features            : roberta + vgg → <dataset>_final.parquet

학습 시:
    load_and_split(final_parquet) → train/val/test 배열 dict
"""

from __future__ import annotations

import gzip
import html
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# 1) 원본 로드 + 필터링
# ---------------------------------------------------------------------------


def load_and_filter_streaming(
    path: str,
    verified_only: bool = True,
    require_images: bool = True,
    require_text: bool = True,
) -> pd.DataFrame:
    """대용량 .jsonl.gz 를 한 줄씩 읽으며 verified/이미지/텍스트 조건으로 필터링."""
    data = []
    total_lines = 0
    with gzip.open(path, "rb") as f:
        for line in tqdm(f, desc="reading"):
            total_lines += 1
            record = json.loads(line)
            if verified_only and not record.get("verified_purchase", False):
                continue
            if require_images:
                images = record.get("images", [])
                if not images:
                    continue
                if isinstance(images, str) and not images.strip():
                    continue
            if require_text:
                text = record.get("text", "")
                if text is None or not str(text).strip():
                    continue
            data.append(record)
    print(f"total lines: {total_lines:,}")
    df = pd.DataFrame(data)
    print(f"after filter: {df.shape}")
    return df


def filter_users_only(df: pd.DataFrame, min_user_count: int = 5) -> pd.DataFrame:
    """user 5-core (반복 적용하여 수렴). item core 는 사용하지 않음."""
    prev_shape = None
    while prev_shape != df.shape:
        prev_shape = df.shape
        counts = df["user_id"].value_counts()
        valid = counts[counts >= min_user_count].index
        df = df[df["user_id"].isin(valid)]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2) 텍스트 정제
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_CTRL_RE = re.compile(r"[\u0000-\u001F\u007F]")
_WS_RE = re.compile(r"\s+")


def clean_text(text, do_lower: bool = False):
    """BERT/RoBERTa 임베딩을 위한 최소 정제 (HTML 제거, URL 치환, 정규화)."""
    if text is None or not str(text).strip():
        return None
    from bs4 import BeautifulSoup

    text = html.unescape(str(text))
    text = BeautifulSoup(text, "html.parser").get_text()
    text = _URL_RE.sub(" [URL] ", text)
    text = unicodedata.normalize("NFKC", text)
    text = _CTRL_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    if do_lower:
        text = text.lower()
    return text if text else None


def build_core_dataframe(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """필터링 + 이미지 컷오프 + user 5-core + 텍스트 정제 + ID 인코딩 + rid 부여."""
    from sklearn.preprocessing import LabelEncoder

    pp = cfg["preprocess"]
    df = df.copy()
    df["n_images"] = df["images"].apply(len)
    cutoff = df["n_images"].quantile(pp["image_quantile_cutoff"])
    df = df[df["n_images"] <= cutoff].reset_index(drop=True)

    df = filter_users_only(df, min_user_count=pp["min_user_count"])

    df["clean_text"] = df["text"].apply(lambda s: clean_text(s, do_lower=pp["do_lower"]))
    df = df[df["clean_text"].notna()]
    df = df[df["clean_text"].str.len() >= 3].reset_index(drop=True)

    df["user_id"] = LabelEncoder().fit_transform(df["user_id"])
    df["parent_asin"] = LabelEncoder().fit_transform(df["parent_asin"])

    df = df[["user_id", "parent_asin", "clean_text", "images", "rating"]].reset_index(drop=True)
    df.insert(0, "rid", np.arange(len(df)))
    return df


# ---------------------------------------------------------------------------
# 5) 특징 병합
# ---------------------------------------------------------------------------


def merge_features(roberta_path: str, vgg_path: str, out_path: str) -> pd.DataFrame:
    """roberta parquet + vgg parquet → 최종 학습 parquet (rid 기준 병합)."""
    df_r = pd.read_parquet(roberta_path)
    df_v = pd.read_parquet(vgg_path)
    final = df_r.merge(df_v[["rid", "review_image_vgg"]], on="rid", how="inner")
    final = final[["user_id", "parent_asin", "review_roberta", "review_image_vgg", "rating"]]
    final.to_parquet(out_path, index=False)
    print(f"saved: {out_path}  shape={final.shape}")
    return final


# ---------------------------------------------------------------------------
# 학습용 로딩 / 분할
# ---------------------------------------------------------------------------

_USED_COLUMNS = ["user_id", "parent_asin", "review_roberta", "review_image_vgg", "rating"]


def _to_roberta(series: pd.Series) -> np.ndarray:
    return np.stack(series.apply(lambda x: np.asarray(x, dtype=np.float32)).values)


def _to_vgg_padded(series: pd.Series, max_imgs: int) -> np.ndarray:
    """리뷰별 [n_i x 4096] → (N, max_imgs, 4096). 빈 슬롯 0 (Attention mask와 동일)."""
    out = np.zeros((len(series), max_imgs, 4096), dtype=np.float32)
    for i, row in enumerate(series):
        vecs = [np.asarray(v, dtype=np.float32).reshape(-1) for v in row]
        if vecs:
            out[i, : len(vecs)] = np.stack(vecs, axis=0)
    return out


def load_and_split(
    data_path: str,
    test_size_temp: float = 0.3,
    test_size_val: float = 2 / 3,
    random_state: int = 42,
) -> dict:
    """최종 parquet → LabelEncoder → 7:1:2 분할 → 모델 입력 배열 dict."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    df = pd.read_parquet(data_path)
    df = df.dropna(subset=_USED_COLUMNS).copy()
    df["user_id"] = LabelEncoder().fit_transform(df["user_id"])
    df["parent_asin"] = LabelEncoder().fit_transform(df["parent_asin"])

    n_users = int(df["user_id"].nunique())
    n_items = int(df["parent_asin"].nunique())

    df_train, df_temp = train_test_split(df, test_size=test_size_temp, random_state=random_state)
    df_val, df_test = train_test_split(df_temp, test_size=test_size_val, random_state=random_state)
    df_train, df_val, df_test = (d.reset_index(drop=True) for d in (df_train, df_val, df_test))

    max_images = max(len(x) for x in df["review_image_vgg"])

    pack: dict = {}
    for name, part in [("train", df_train), ("val", df_val), ("test", df_test)]:
        pack[f"user_id_{name}"] = part["user_id"].values
        pack[f"item_id_{name}"] = part["parent_asin"].values
        pack[f"roberta_{name}"] = _to_roberta(part["review_roberta"])
        pack[f"vgg_{name}"] = _to_vgg_padded(part["review_image_vgg"], max_images)
        pack[f"y_{name}"] = part["rating"].values

    pack["n_users"] = n_users
    pack["n_items"] = n_items
    pack["max_images"] = max_images
    pack["shapes"] = {
        "train": tuple(df_train.shape),
        "val": tuple(df_val.shape),
        "test": tuple(df_test.shape),
    }
    return pack
