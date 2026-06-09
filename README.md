# PRISM

**PRISM** (**P**redicting **R**eview ratings with **I**mage-aware **S**equential **M**ultimodal fusion) — a multimodal review-based recommender that fuses review text, **multiple review images**, and collaborative ID embeddings to predict user ratings.

## Overview

This repository provides the implementation of **PRISM**, a multimodal review-based recommendation model that jointly leverages **textual semantics**, **visual cues from multiple images**, and **collaborative signals** for fine-grained rating prediction.

Conventional review-based recommenders rely almost exclusively on text, or use only a single image per review. This ignores the fact that a single review often contains **several images**, each contributing different visual evidence about the product. PRISM addresses this by learning **which images matter** through an attention mechanism, and fusing that visual summary with text and collaborative signals:

- **Text features** are extracted from review text with a pre-trained **RoBERTa** encoder (768-d).
- **Image features** are extracted from every image attached to a review with a pre-trained **VGG-16** network (4096-d, `fc2`).
- **Collaborative features** come from learned **user / item ID embeddings**.

The per-review image set is summarized into a single vector through **masked Attention Pooling**, combined with the text vector through a **Gated Multimodal Unit (GMU)**, and finally merged with the User×Item collaborative interaction before being decoded into a rating by an MLP head.

## Requirements

- python >= 3.10
- tensorflow == 2.18.0
- torch == 2.6.0
- transformers == 4.51.0
- numpy == 1.26.4
- pandas == 2.2.3
- scikit-learn == 1.6.1
- pyarrow == 14.0.2
- Pillow == 11.1.0
- requests == 2.32.3
- beautifulsoup4 == 4.12.3
- PyYAML == 6.0.2
- tqdm == 4.67.1

> TensorFlow is used to define and train the recommender, while PyTorch + Hugging Face Transformers are used only for **feature extraction** (RoBERTa, VGG-16). The cached embeddings are then consumed by the TensorFlow model, so the two frameworks never run concurrently on the GPU.

## Repository Structure

```bash
├── data/                        # Dataset directory
│   ├── raw/                     # Original review & metadata files (.jsonl.gz)
│   ├── images/                  # Downloaded review images
│   └── processed/               # Cached parquet with extracted embeddings
│
├── model/                       # Model definitions
│   └── prism.py                 # PRISM architecture (AttentionPooling + GMU + MF)
│
├── src/                         # Core source code
│   ├── config.yaml              # Data, model, training, and extractor settings
│   ├── path.py                  # Project path and directory management
│   ├── utils.py                 # Seed, YAML, metrics, early-stopping
│   ├── data.py                  # Load, filter, clean, merge, and split
│   ├── image_download.py        # Review image downloader (retry + resume)
│   ├── roberta.py               # RoBERTa text feature extractor
│   └── vgg.py                   # VGG-16 multi-image feature extractor
│
├── ablation/                    # Ablation study (notebooks + shared.py; independent of main.py)
│   ├── shared.py
│   ├── run.py
│   ├── results/                 # *_metrics.json (gitignored)
│   └── notebooks/               # 01~05 ablations + 00 summarize
├── main.py                      # Entry point for training and evaluation
├── requirements.txt             # Python package dependencies
├── LICENSE                      # MIT License
├── README.md                    # Project documentation
└── .gitignore                   # Git ignore configuration
```

## Model Description

<p align="center">
  <img src="data/architecture.png" alt="PRISM model architecture" width="850">
</p>

```
Review Image 1..N ─VGG16(4096)─ Attention Pooling ─(4096)─┐
Review Text ─RoBERTa(768)─────────────────────────────────┤
                                                           GMU ─(768)─┐
User ID ─┐                                                            │
         ├─ Embedding → Hadamard → Interaction(64) ──────────────────┤
Item ID ─┘                                                MLP(512→128→1) → Rating
```

PRISM combines three sources of evidence: **multi-image visual features**, **review text**, and **collaborative ID signals**.

### Multi-image attention pooling

A single review may attach a variable number of images. Each image is encoded into a 4096-d VGG-16 feature, producing a `(N, 4096)` tensor per review. A learned **Attention Pooling** layer scores every image and computes a weighted sum:

```
score_i = w · tanh(W · vgg_i)
α       = softmax(score)              # padded / failed images masked to −∞
pooled  = Σ α_i · vgg_i               # (4096,)
```

Zero-padded slots and download-failed placeholders (all-zero vectors) are masked out of the softmax, and reviews with no valid image fall back to a zero vector — preventing NaNs while keeping the input shape fixed.

### Gated multimodal fusion (GMU)

The pooled image vector and the RoBERTa text vector are fused through a **per-dimension sigmoid gate**, letting the model decide channel by channel how much to trust text versus image:

```
gate  = σ(W · [text_proj ; image_proj])
fused = gate ⊙ text_proj + (1 − gate) ⊙ image_proj    # (768,)
```

### Collaborative interaction & rating head

User and item ID embeddings are combined through an element-wise (Hadamard) product to form the collaborative **interaction** vector. The multimodal vector and the interaction vector are concatenated and decoded by an MLP (`Dense 512 → 128 → 1`) with dropout, ending in a single **linear regression head** that predicts the rating score. The model is trained with **MSE loss + Adam + early stopping**.

## How to Run

### 1. Environment Setup

Create a virtual environment (Python ≥ 3.10 recommended) and install the dependencies.

#### Option A — `venv`

```bash
python3.10 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

#### Option B — `conda`

```bash
conda create -n prism python=3.10
conda activate prism
pip install -r requirements.txt
```

### 2. Data Preparation

PRISM is designed for the [Amazon Reviews](https://amazon-reviews-2023.github.io/) format. Place the gzipped review (and optional metadata) files under `data/raw/`:

```
data/raw/
└── Sports_and_Outdoors.jsonl.gz         # user reviews (incl. image URLs)
```

The dataset name is configurable in `src/config.yaml` (`dataset`). The preprocessing
pipeline (`src/` modules) is staged so that heavy feature extraction only runs once:

| Stage | Module | Key call | Output |
|-------|--------|----------|--------|
| 1 | `src/data.py` | `load_and_filter_streaming` → `build_core_dataframe` | `processed/<dataset>.pkl` |
| 2 | `src/image_download.py` | `multi_images_downloading` | images in `data/images/` + path columns |
| 3 | `src/roberta.py` | `load_roberta` → `extract_in_chunks` → `merge_chunks` | `processed/<dataset>_roberta.parquet` |
| 4 | `src/vgg.py` | `load_vgg` → `extract_dataframe` | `processed/<dataset>_vgg.parquet` |
| 5 | `src/data.py` | `merge_features` | **`processed/<dataset>_final.parquet`** |

The final parquet has the schema consumed by the model:

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | int | encoded reviewer ID |
| `parent_asin` | int | encoded product ID |
| `review_roberta` | list[float] (768) | RoBERTa text embedding |
| `review_image_vgg` | list[list[float]] (N×4096) | per-review multi-image VGG features |
| `rating` | float | rating (1–5, prediction target) |

### 3. Configuration

All hyperparameters, paths, and extractor settings live in `src/config.yaml`. Key knobs:

```yaml
train:
  id_dim        : 64          # user / item ID embedding size
  dropout       : 0.1
  learning_rate : 0.0001
  batch_size    : 16
  epochs        : 100
  gmu_dim       : 768         # GMU fused-vector dimension
  seed          : 42

roberta:
  model_ckpt    : roberta-base
vgg:
  feature_dim   : 4096
```

You can switch the text encoder via `roberta.model_ckpt` (any compatible Hugging Face checkpoint).

### 4. Train and Evaluate

```bash
# uses data/processed/<dataset>_final.parquet from config
python main.py

# or point to a specific parquet / override hyperparameters
python main.py --data data/processed/Toys_and_Games_final.parquet --batch-size 8
```

The script will:

1. Set seeds and load the final parquet.
2. Split into train / val / test (7 : 1 : 2, fixed seed).
3. Build the PRISM model and compile it (MSE + Adam).
4. Train with early stopping on the validation set.
5. Report **MAE**, **MSE**, **RMSE**, and **MAPE** on the held-out test split, saving them to `results/prism_metrics.json`.

## Ablation Study

Baseline comparisons (text-only, first image, mean/max/attention pooling) live under **`ablation/`** and do not modify `main.py`.

```bash
# CLI
python -m ablation.run --name mean --dataset Sports_and_Outdoors

# or open ablation/notebooks/0X_*.ipynb from the repo root
```

See [ablation/README.md](ablation/README.md) for experiment definitions and run instructions.

## Citation

If you use this repository in your research, please cite it as:

```bibtex
@misc{prism2026,
  title  = {PRISM: Predicting Review ratings with Image-aware Sequential Multimodal fusion},
  author = {Team PRISM},
  year   = {2026},
  note   = {GitHub repository}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Contact

For questions, issues, or research collaboration, please open an issue on GitHub.

**Team PRISM**
Author & Maintainer

_Last updated: June 2026_
