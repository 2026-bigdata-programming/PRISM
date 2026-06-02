# PRISM

**P**redicting **R**eview ratings with **I**mage-aware **S**equential **M**ultimodal fusion

리뷰 텍스트(RoBERTa), 리뷰당 다중 이미지(VGG16), User×Item 행렬분해(MF)를 융합하여
상품 리뷰 평점을 예측하는 멀티모달 회귀 모델입니다. 리뷰에 첨부된 **여러 장의 이미지**를
학습형 **Attention Pooling** 으로 가중 요약하고, 텍스트와 **GMU(Gated Multimodal Unit)** 로
융합하는 것이 핵심입니다.

## 아키텍처

```
Review Image 1..N ─VGG16(4096)─ Attention Pooling ─(4096)─┐
Review Text ─RoBERTa(768)─────────────────────────────────┤
                                                           GMU ─(768)─┐
User ID ─┐                                                            │
         ├─ Embedding → Hadamard → Interaction(64) ──────────────────┤
Item ID ─┘                                                MLP(512→128→1) → Rating
```

VGG16 / RoBERTa 백본은 **사전 추출(precomputed)** 만 하며 모델 내부에서 학습하지 않습니다.

## 폴더 구조

```
prism/
├── main.py              # 학습/평가 진입점
├── requirements.txt
├── README.md
├── model/
│   └── prism.py         # PRISM 모델 (AttentionPooling, GMU, build_prism)
├── src/                 # 전처리 + 유틸 모듈
│   ├── config.yaml      # 모든 파라미터 (경로/전처리/특징추출/학습)
│   ├── path.py          # 경로 정의
│   ├── data.py          # 로드/필터/정제/병합 + load_and_split
│   ├── image_download.py# 리뷰 이미지 다운로드
│   ├── roberta.py       # RoBERTa 텍스트 임베딩(768)
│   ├── vgg.py           # VGG16 다중 이미지 특징(4096)
│   └── utils.py         # config 로드, 시드, 지표(MAE/MSE/RMSE/MAPE)
└── data/
    ├── raw/             # 원본 .jsonl.gz, 다운로드 이미지 (gitignore)
    └── processed/       # 중간 산출물 + 최종 parquet (gitignore)
```

## 설치

```bash
pip install -r requirements.txt
```

## 전처리 파이프라인 (raw → processed)

`src/config.yaml` 의 `dataset`, 경로, 파라미터를 설정한 뒤 단계별로 실행합니다.

| 단계 | 모듈 | 핵심 함수 | 산출물 |
|------|------|-----------|--------|
| 1 | `src/data.py` | `load_and_filter_streaming` → `build_core_dataframe` | `processed/<dataset>.pkl` |
| 2 | `src/image_download.py` | `multi_images_downloading` | `raw/review_images/` + 경로 컬럼 |
| 3 | `src/roberta.py` | `load_roberta` → `extract_in_chunks` → `merge_chunks` | `processed/<dataset>_roberta.parquet` |
| 4 | `src/vgg.py` | `load_vgg` → `extract_dataframe` | `processed/<dataset>_vgg.parquet` |
| 5 | `src/data.py` | `merge_features` | **`processed/<dataset>_final.parquet`** |

### 최종 parquet 스키마 (`<dataset>_final.parquet`)

| 컬럼 | 타입 | 설명 |
|------|------|------|
| `user_id` | int | 인코딩된 리뷰어 ID |
| `parent_asin` | int | 인코딩된 상품 ID |
| `review_roberta` | list[float] (768) | RoBERTa 임베딩 |
| `review_image_vgg` | list[list[float]] (N×4096) | 다중 이미지 VGG 특징 |
| `rating` | float | 평점(1~5, 예측 대상) |

## 학습 / 평가

```bash
# config.yaml 의 dataset 기준 (data/processed/<dataset>_final.parquet)
python main.py

# 데이터/하이퍼파라미터 지정
python main.py --data data/processed/Toys_and_Games_final.parquet --batch-size 8
```

결과는 `results/prism_metrics.json` 에 MAE/MSE/RMSE/MAPE 로 저장됩니다.
하이퍼파라미터 기본값은 `src/config.yaml > train` 에서 관리합니다
(`id_dim=64, dropout=0.1, lr=1e-4, batch=16, epochs=100, GMU=768`, seed 42).
