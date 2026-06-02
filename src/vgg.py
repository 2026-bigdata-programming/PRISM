"""VGG16 다중 이미지 특징 추출.

리뷰별 image_paths → VGG-16 fc2(4096) 특징 리스트(review_image_vgg).
다운로드 실패/placeholder(검정) 이미지는 0벡터로 저장 → Attention mask와 호환.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

FEATURE_DIM = 4096


def load_vgg(resize: int = 256, crop: int = 224):
    """VGG16(fc2까지) + 전처리 transform + device 로드."""
    import torch
    from torch import nn
    from torchvision import models, transforms
    from torchvision.transforms import InterpolationMode

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.VGG16_Weights.IMAGENET1K_V1
    vgg = models.vgg16(weights=weights)
    vgg.classifier = nn.Sequential(*list(vgg.classifier.children())[:-1])  # fc3 제거 → 4096
    vgg.eval().to(device)

    transform = transforms.Compose([
        transforms.Resize(resize, interpolation=InterpolationMode.BILINEAR),
        transforms.CenterCrop(crop),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return vgg, transform, device


def _is_placeholder(pil_img: Image.Image) -> bool:
    return np.asarray(pil_img).max() <= 0.0


def load_image_for_vgg(path):
    """유효 이미지면 PIL.Image, 실패/placeholder면 None."""
    if path is None or (isinstance(path, float) and np.isnan(path)):
        return None
    path = str(path)
    if not os.path.isfile(path):
        return None
    try:
        img = Image.open(path).convert("RGB")
        return None if _is_placeholder(img) else img
    except Exception:
        return None


def extract_vgg_batch(pil_list, model, transform, device, batch_size=32):
    import torch

    feats = []
    for start in range(0, len(pil_list), batch_size):
        batch = pil_list[start : start + batch_size]
        tensors = torch.stack([transform(img) for img in batch]).to(device)
        with torch.no_grad():
            feats.append(model(tensors).cpu().numpy())
    return np.vstack(feats) if feats else np.empty((0, FEATURE_DIM), dtype=np.float32)


def paths_to_vgg_features(paths, model, transform, device, batch_size=32):
    """리뷰 1건의 image_paths → [4096, ...] (실패 슬롯은 0벡터)."""
    if paths is None or (isinstance(paths, float) and np.isnan(paths)):
        return []
    paths = list(paths)
    out = [np.zeros(FEATURE_DIM, dtype=np.float32) for _ in paths]

    valid_imgs, valid_idx = [], []
    for i, p in enumerate(paths):
        img = load_image_for_vgg(p)
        if img is not None:
            valid_imgs.append(img)
            valid_idx.append(i)

    if valid_imgs:
        feats = extract_vgg_batch(valid_imgs, model, transform, device, batch_size=batch_size)
        for idx, feat in zip(valid_idx, feats):
            out[idx] = feat.astype(np.float32)
    return out


def extract_dataframe(df: pd.DataFrame, model, transform, device, batch_size=32) -> pd.DataFrame:
    """image_paths 컬럼 → review_image_vgg 컬럼 추가."""
    df = df.copy()
    review_vgg = [
        paths_to_vgg_features(paths, model, transform, device, batch_size=batch_size)
        for paths in tqdm(df["image_paths"], desc="vgg per review")
    ]
    df["review_image_vgg"] = review_vgg
    return df
