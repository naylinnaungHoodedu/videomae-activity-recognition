# 🎬 VideoMAE Activity Recognition — Ablation & Fine-Tuning Study

<div align="center">

**Fine-tuning Video Masked Autoencoders for 7-Class Human Activity Recognition**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗_Transformers-4.40+-FFD21E)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Overview

This repository presents a systematic study of **VideoMAE** (Video Masked Autoencoder) fine-tuning for Human Activity Recognition (HAR). We explore the impact of dataset size, input resolution, temporal sampling, and architectural ablation on classification performance across 7 activity classes.

### Key Results

| Experiment | Dataset | Resolution | Accuracy | Mean ROC-AUC |
|:-----------|:--------|:-----------|:---------|:-------------|
| **Baseline (Full Dataset)** | 1,113 videos | 224×224 | 90.42% | 0.997 |
| Vanilla (Reduced) | 205 videos | 224×224 | ~98% | — |
| Higher Resolution | 205 videos | 512×512 | ~95-98% | — |
| **Ablation (Block 7 removed)** | 205 videos | 224×224 | 95.00% | — |

### Ablation Study — Block 7 Removal

<p align="center">
  <img src="results/confusion_matrices_comparison.png" alt="Ablation Confusion Matrix" width="90%"/>
</p>

Removing Transformer Block 7 (1 of 12 encoder layers) produces a **-3.20% accuracy drop** (98.20% → 95.00%), with degradation concentrated in motion-heavy classes:

| Activity Class | Baseline | Ablated | Delta |
|:---------------|:---------|:--------|:------|
| Clapping | 100.0% | 95.2% | -4.8% |
| Walking While Using Phone | 100.0% | 94.4% | -5.6% |
| Meet and Split | 90.5% | 85.7% | -4.8% |
| Standing Still | 100.0% | 100.0% | 0.0% |
| Walking While Reading Book | 100.0% | 100.0% | 0.0% |

**Finding:** Block 7 captures mid-level temporal features essential for distinguishing fine-grained motion patterns, while static activity recognition remains unaffected.

<p align="center">
  <img src="results/per_class_accuracy_comparison.png" alt="Per-Class Accuracy" width="85%"/>
</p>

---

## Model Architecture

```
VideoMAEForVideoClassification (88.3M parameters)
├── Embeddings
│   └── Conv3d(3, 768, kernel_size=(2,16,16), stride=(2,16,16))
├── Encoder
│   └── 12× VideoMAELayer (768-dim, 12-head attention)
│       ├── Self-Attention → LayerNorm
│       └── MLP (768 → 3072 → 768) → LayerNorm
├── LayerNorm
└── Classifier: Linear(768, 7)
```

- **Base model:** [`MCG-NJU/videomae-base-finetuned-kinetics`](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) (pre-trained on Kinetics-400)
- **Input:** 16 frames × 224×224 (or 512×512) × 3 channels
- **Classification head:** Re-initialized from 400 → 7 classes

---

## Dataset

**Source:** [`sharjeelmazhar/human-activity-recognition-video-dataset`](https://www.kaggle.com/datasets/sharjeelmazhar/human-activity-recognition-video-dataset)

| Class | Videos (Full) | Videos (Reduced) |
|:------|:-------------|:-----------------|
| Walking While Reading Book | 176 | 31 |
| Standing Still | 174 | 29 |
| Walking | 171 | 37 |
| Sitting | 156 | 27 |
| Meet and Split | 147 | 32 |
| Clapping | 146 | 28 |
| Walking While Using Phone | 143 | 21 |
| **Total** | **1,113** | **205** |

**Split:** 70% train / 15% validation / 15% test (stratified)

---

## Notebooks

| # | Notebook | Description |
|:--|:---------|:------------|
| 01 | [`01_baseline_full_dataset.ipynb`](notebooks/01_baseline_full_dataset.ipynb) | Full dataset (1,113 videos), RTX 4080, complete evaluation suite |
| 02 | [`02_vanilla_reduced.ipynb`](notebooks/02_vanilla_reduced.ipynb) | Reduced dataset baseline (205 videos), RTX 2070 |
| 03 | [`03_less_samples.ipynb`](notebooks/03_less_samples.ipynb) | Reduced dataset with default sampling |
| 04 | [`04_more_frames.ipynb`](notebooks/04_more_frames.ipynb) | Increased temporal frame sampling |
| 05 | [`05_higher_resolution.ipynb`](notebooks/05_higher_resolution.ipynb) | Elevated input resolution (512×512) |

---

## Training Configuration

| Parameter | Value |
|:----------|:------|
| Batch Size | 4 |
| Epochs | 5 |
| Learning Rate | 5e-5 |
| Warmup Ratio | 0.1 |
| Optimizer | AdamW |
| Precision | FP16 (inference) |
| Eval Strategy | Per epoch |
| Best Model Metric | accuracy |

---

## Evaluation Pipeline

Each notebook includes:
- ✅ **Confusion Matrix** (seaborn heatmap)
- ✅ **Classification Report** (per-class precision, recall, F1)
- ✅ **ROC Curves** (per-class with AUC annotation)
- ✅ **Precision-Recall Curves** (with Average Precision)
- ✅ **Custom Video Prediction** (GIF visualization)

---

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_baseline_full_dataset.ipynb
```

**Hardware tested:** NVIDIA RTX 2070 (8GB) and RTX 4080 Laptop (12GB)

---

## Results

The `results/` directory contains pre-generated ablation experiment outputs:

| File | Description |
|:-----|:------------|
| `confusion_matrices_comparison.png` | Side-by-side baseline vs ablated confusion matrices |
| `per_class_accuracy_comparison.png` | Grouped bar chart of per-class accuracy |
| `model_summary.txt` | Ablated model architecture and parameter count |

---

## Citation

If you use this work, please cite:

```bibtex
@misc{aung2025videomae-har,
  author = {Nay Linn Aung and Dimaranan Ram},
  title  = {VideoMAE Fine-Tuning for Human Activity Recognition: Ablation and Resolution Study},
  year   = {2025},
  url    = {https://github.com/naylinnaungHoodedu/videomae-activity-recognition}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
