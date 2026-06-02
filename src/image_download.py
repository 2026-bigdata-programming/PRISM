"""리뷰 이미지 다운로드.

리뷰당 첨부 이미지를 모두 내려받고, 각 리뷰의 로컬 경로/마스크/상태를 기록한다.
- 중단 후 재개: 이미 받은 실제 이미지(검정 placeholder 제외)는 다시 받지 않음
- 다운로드 실패/이미지 없음: 검정 placeholder(0벡터와 호환) 저장
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import time

import pandas as pd
import requests
from PIL import Image

SIZE_KEYS = ("large_image_url", "medium_image_url", "small_image_url")
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}


def url_fallbacks(url: str) -> list[str]:
    """Amazon CDN 교차 fallback URL 후보."""
    cands = [url]
    if "m.media-amazon.com" in url:
        cands.append(url.replace("m.media-amazon.com", "images-na.ssl-images-amazon.com"))
    elif "images-na.ssl-images-amazon.com" in url:
        cands.append(url.replace("images-na.ssl-images-amazon.com", "m.media-amazon.com"))
    seen, out = set(), []
    for u in cands:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def candidate_urls_for_image(img_dict: dict) -> list[str]:
    """이미지 1장당 시도할 URL 후보 (ssl·small 우선, large는 404 많아 후순위)."""
    if not isinstance(img_dict, dict):
        return []
    raw = []
    for k in SIZE_KEYS:
        u = img_dict.get(k)
        if u and u not in raw:
            raw.append(u)

    def rank(u):
        score = 0
        if "ssl-images-amazon" in u or "images-na" in u:
            score += 1000
        if "_SL256" in u:
            score += 100
        elif "_SL800" in u:
            score += 50
        elif "_SL1600" in u:
            score += 10
        return score

    ordered = sorted(raw, key=rank, reverse=True)
    expanded: list[str] = []
    for u in ordered:
        for fb in url_fallbacks(u):
            if fb not in expanded:
                expanded.append(fb)
    return expanded


def extract_all_image_urls(images) -> list[str]:
    """리뷰당 이미지별 대표 URL."""
    if not isinstance(images, list):
        return []
    urls = []
    for img in images:
        cands = candidate_urls_for_image(img)
        if cands:
            urls.append(cands[0])
    return urls


def is_url_ref(s) -> bool:
    return isinstance(s, str) and s.startswith(("http://", "https://"))


def is_valid_image_file(path) -> bool:
    """이미 받은 실제 이미지(검정 placeholder 아님)면 True."""
    if not path or is_url_ref(path) or not os.path.isfile(path):
        return False
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            return max(rgb.getextrema()[0] + rgb.getextrema()[1]) > 0
    except Exception:
        return False


def safe_ext_from_url(url: str, default: str = ".jpg") -> str:
    m = re.search(r"\.(jpg|jpeg|png|webp|bmp|gif)(?:\?|$)", str(url), re.I)
    return f".{m.group(1).lower()}" if m else default


def hash_string(s: str, length: int = 6) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:length]


def download_with_retry(url: str, timeout=12, retries=2, sleep_sec=0.15):
    """URL + CDN fallback 다운로드. 성공 시 bytes, 실패 시 None."""
    for candidate in url_fallbacks(url):
        for _ in range(retries + 1):
            try:
                r = requests.get(candidate, timeout=timeout, headers=_HEADERS)
                if r.status_code == 200:
                    content = r.content
                    try:
                        Image.open(io.BytesIO(content)).verify()
                        return content
                    except Exception:
                        pass
            except Exception:
                pass
            time.sleep(sleep_sec)
    return None


def download_image_dict(img_dict: dict, timeout=12, retries=2, sleep_sec=0.15):
    for url in candidate_urls_for_image(img_dict):
        content = download_with_retry(url, timeout=timeout, retries=retries, sleep_sec=sleep_sec)
        if content is not None:
            return content, url
    return None, None


def build_image_fname(row_idx: int, row, j: int, url: str) -> str:
    ext = safe_ext_from_url(url)
    hash_part = hash_string(url + str(row["user_id"]) + str(row["parent_asin"]))
    return f"{row_idx}_{row['user_id']}_{row['parent_asin']}_{j}_{hash_part}{ext}"


def build_image_fpaths(row_idx: int, row, urls, out_dir: str) -> list[str]:
    return [os.path.join(out_dir, build_image_fname(row_idx, row, j, url)) for j, url in enumerate(urls)]


def all_valid_local_files(fpaths) -> bool:
    return bool(fpaths) and all(is_valid_image_file(p) for p in fpaths)


def save_zero_image(path: str, size: int = 224) -> None:
    """다운로드 실패 시 placeholder(검정) 이미지. VGG 단계에서 0벡터로 처리됨."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (size, size), (0, 0, 0)).save(path)


def multi_images_downloading(df: pd.DataFrame, out_dir: str | None = None, zero_size: int = 224):
    """리뷰 DataFrame → image_paths / image_mask / status 컬럼 추가한 DataFrame + 리포트.

    out_dir 기본값은 data/images (src/path.py 의 IMAGES_DIR).
    """
    if out_dir is None:
        from . import path as P

        out_dir = P.images()
    os.makedirs(out_dir, exist_ok=True)
    df = df.copy()
    df["image_urls"] = df["images"].apply(extract_all_image_urls)

    total = len(df)
    results, failed_idx = [], []
    skipped_local = skipped_review = 0

    for i, row in df.iterrows():
        urls = row["image_urls"]
        image_paths: list[str] = []
        image_mask, status = 1, "ok"

        if urls:
            fpaths = build_image_fpaths(i, row, urls, out_dir)
            if all_valid_local_files(fpaths):
                skipped_local += len(fpaths)
                skipped_review += 1
                r = row.copy()
                r["image_paths"], r["image_mask"], r["status"] = fpaths, image_mask, status
                results.append(r)
                continue

        if not urls:
            image_mask, status = 0, "no_url"
            zero_path = os.path.join(out_dir, f"{i}_{row['user_id']}_{row['parent_asin']}_zero.jpg")
            save_zero_image(zero_path, size=zero_size)
            image_paths.append(zero_path)
        else:
            img_list = row["images"] if isinstance(row["images"], list) else []
            failed_this = 0
            for j, url in enumerate(urls):
                fname = build_image_fname(i, row, j, url)
                fpath = os.path.join(out_dir, fname)
                if is_valid_image_file(fpath):
                    image_paths.append(fpath)
                    skipped_local += 1
                    continue
                img_dict = img_list[j] if j < len(img_list) else {}
                content, _ = download_image_dict(img_dict)
                if content is None:
                    save_zero_image(fpath, size=zero_size)
                    failed_idx.append((i, j))
                    failed_this += 1
                else:
                    with open(fpath, "wb") as f:
                        f.write(content)
                image_paths.append(fpath)
            if failed_this == len(urls):
                status = "download_failed"

        r = row.copy()
        r["image_paths"], r["image_mask"], r["status"] = image_paths, image_mask, status
        results.append(r)

    out_df = pd.DataFrame(results)
    report = {
        "total_kept": len(out_df),
        "ok_count": int((out_df["status"] == "ok").sum()),
        "no_url_count": int((out_df["status"] == "no_url").sum()),
        "download_failed_count": int((out_df["status"] == "download_failed").sum()),
        "skipped_review_count": skipped_review,
        "skipped_local_count": skipped_local,
        "output_dir": os.path.abspath(out_dir),
        "failed_indices": failed_idx,
    }
    print(f"done: {report['ok_count']} ok / {report['no_url_count']} no_url / "
          f"{report['download_failed_count']} failed (of {report['total_kept']})")
    return out_df, report
