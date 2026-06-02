"""RoBERTa 텍스트 임베딩 추출.

리뷰 텍스트(clean_text) → RoBERTa CLS 임베딩(768) → review_roberta 컬럼.
대용량은 chunk 단위로 저장하여 중단/재개를 지원한다.
"""

from __future__ import annotations

import gc
import glob
import os
import re

import numpy as np
import pandas as pd
from tqdm import tqdm


def load_roberta(model_ckpt: str = "roberta-base"):
    """tokenizer / model / device 로드."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_ckpt)
    model = AutoModel.from_pretrained(model_ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return tokenizer, model, device


def embed_texts(df, tokenizer, model, device, text_col="clean_text",
                vec_col="review_roberta", max_length=512, batch_size=32):
    """텍스트 컬럼 → CLS 임베딩(768)을 vec_col 에 추가."""
    import torch

    texts = df[text_col].astype(str).tolist()
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="roberta"):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", truncation=True,
                           padding=True, max_length=max_length).to(device)
        with torch.no_grad():
            out = model(**inputs)
        embeddings.append(out.last_hidden_state[:, 0, :].cpu().numpy())
    df = df.copy()
    df[vec_col] = np.vstack(embeddings).tolist()
    return df


def extract_in_chunks(df, tokenizer, model, device, out_dir, dataset,
                      chunk_size=30000, max_length=512, batch_size=32):
    """chunk 단위 추출 + parquet 저장 (이미 있으면 스킵)."""
    import torch

    os.makedirs(out_dir, exist_ok=True)
    for start in range(0, len(df), chunk_size):
        end = min(start + chunk_size, len(df))
        out_path = os.path.join(out_dir, f"{dataset}_{start}_{end}.parquet")
        if os.path.exists(out_path):
            print(f"skip existing: {out_path}")
            continue
        chunk = embed_texts(df.iloc[start:end].copy(), tokenizer, model, device,
                            max_length=max_length, batch_size=batch_size)
        chunk.to_parquet(out_path)
        print(f"saved: {out_path}")
        del chunk
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def merge_chunks(chunk_dir, dataset, out_path) -> pd.DataFrame:
    """chunk parquet 들을 순서대로 병합."""
    files = glob.glob(os.path.join(chunk_dir, f"{dataset}_*.parquet"))
    files = sorted(files, key=lambda x: int(re.search(rf"{dataset}_(\d+)_", x).group(1)))
    df = pd.concat([pd.read_parquet(f) for f in files], axis=0).reset_index(drop=True)
    df.to_parquet(out_path)
    print(f"saved: {out_path}  shape={df.shape}")
    return df
