# Ablation Study (절제연구)

PRISM 제안 모델과 baseline을 **동일 split(7:1:2) · 동일 하이퍼파라미터**로 비교하는 실험 코드입니다.  
`main.py` 학습 파이프라인과 **분리**되어 있으며, 전처리로 만든 `*_final.parquet` 만 있으면 실행할 수 있습니다.

## 디렉터리

```
ablation/
├── README.md
├── shared.py          # 데이터 로드, ablation 모델, 학습·평가
├── run.py             # CLI 실행
├── results/           # *_metrics.json, ablation_summary.csv (gitignore)
└── notebooks/
    ├── 00_summarize_results.ipynb
    ├── 01_first_image.ipynb
    ├── 02_mean_pool.ipynb
    ├── 03_max_pool.ipynb
    ├── 04_attention_image_only.ipynb
    └── 05_text_only.ipynb
```

## 실험 구성

| Key | 노트북 | 설명 |
|-----|--------|------|
| `text` | 05 | RoBERTa + MF (텍스트 only) |
| `first` | 01 | PRISM 구조, 첫 non-zero 이미지 1장 (Attention 없음) |
| `mean` | 02 | Mean pooling + MF (image-only) |
| `max` | 03 | Max pooling + MF (image-only) |
| `attention_image` | 04 | Attention pooling + MF (image-only) |

**Full PRISM** (Text + Multi-image Attention + GMU)은 레포 루트의 `python main.py` 로 학습합니다.

## 사전 준비

```bash
# 레포 루트에서
pip install -r requirements.txt

# 전처리 완료 후 예:
# data/processed/Sports_and_Outdoors_final.parquet
# data/processed/Toys_and_Games_final.parquet
```

## 실행 방법

### A. Jupyter 노트북 (권장)

1. 레포 루트(`PRISM/`)를 작업 디렉터리로 설정
2. `ablation/notebooks/0X_*.ipynb` 를 **위에서부터 Run All**
3. 데이터셋 변경: 첫 셀의 `DATASET = "Toys_and_Games"` 수정
4. mean/max/attention 은 GPU 메모리 부족 시 `hyperparams={"batch_size": 4}` 사용
5. 실험 종료 후 `00_summarize_results.ipynb` 로 표 생성

### B. CLI

```bash
cd PRISM
python -m ablation.run --name mean --dataset Sports_and_Outdoors
python -m ablation.run --name first --dataset Toys_and_Games --batch-size 8
```

### C. Python

```python
from ablation.shared import (
    resolve_data_path, load_and_split, train_and_evaluate, summarize_results
)

data = load_and_split(resolve_data_path("Toys_and_Games"))
train_and_evaluate("mean", data, data_path=resolve_data_path("Toys_and_Games"))
df = summarize_results()
```

## 결과 파일

`ablation/results/` 에 저장됩니다.

- `{text,first,mean,max,attention_image}_metrics.json` — MAE, MSE, RMSE, MAPE
- `ablation_summary.csv` — `00` 노트북 또는 `summarize_results()` 출력

## 주의

- **동일 ablation을 다시 실행하면 JSON이 덮어씌워집니다.** 5회 반복 실험 시 run 번호를 파일명에 붙이도록 수정하세요.
- ablation 간 GPU OOM 방지: 한 번에 **노트북 하나**만 실행하고, 끝나면 **Kernel Shut Down** 후 다음 실험을 진행하세요.
