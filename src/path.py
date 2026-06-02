"""프로젝트 경로 정의. 모든 스크립트가 여기서 경로를 가져온다."""

from __future__ import annotations

from pathlib import Path

# prism/ 루트 (이 파일은 prism/src/path.py)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGES_DIR = DATA_DIR / "images"          # 다운로드한 리뷰 이미지 저장 위치

CONFIG_PATH = PROJECT_ROOT / "src" / "config.yaml"


def raw(name: str) -> str:
    """data/raw 아래 파일 경로."""
    return str(RAW_DIR / name)


def processed(name: str) -> str:
    """data/processed 아래 파일 경로."""
    return str(PROCESSED_DIR / name)


def final_parquet(dataset: str) -> str:
    """최종 학습 입력 parquet 경로 (data/processed/<dataset>_final.parquet)."""
    return str(PROCESSED_DIR / f"{dataset}_final.parquet")


def images(name: str = "") -> str:
    """data/images 경로 (인자 없으면 폴더 자체)."""
    return str(IMAGES_DIR / name) if name else str(IMAGES_DIR)


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, IMAGES_DIR):
        d.mkdir(parents=True, exist_ok=True)
