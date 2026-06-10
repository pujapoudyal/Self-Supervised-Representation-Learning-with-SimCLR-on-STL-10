# Self-Supervised Representation Learning with SimCLR on STL-10

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1WKFuKp4476eaY7-_379uiVIdFdZbY2s-?usp=sharing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

A clean, fully documented implementation of **SimCLR** (Chen et al., 2020) on the
**STL-10** dataset, designed to run on Google Colab free tier (T4 GPU).

---

## What this is

SimCLR is a *contrastive self-supervised learning* method: it trains a visual encoder
to produce similar representations for two augmented views of the same image, and
dissimilar representations for different images — **without any labels**.

This implementation demonstrates:

- The full SimCLR pipeline (pretraining → linear probe → visualisation)
- Why the evaluation protocol matters: a random encoder and a pretrained encoder
  can have similar *training* accuracy while differing sharply on *test* accuracy
- How the learned representation space develops semantic structure (t-SNE)

---

## Repository structure

```
self-supervised-simclr-stl10/
├── simclr_stl10.ipynb    # Main experiment notebook (Colab-ready)
├── README.md
├── requirements.txt      # pip dependencies
├── environment.yml       # conda environment
├── LICENSE               # MIT
└── .gitignore
```

---

## Quick start

### Option A — Google Colab (recommended)

Click the badge at the top of this README.  
Runtime → Change runtime type → **GPU (T4)**.  
Then: Runtime → Run all.

STL-10 (~2.5 GB) downloads automatically on the first run.

### Option B — Local

```bash
# 1. Clone
git clone https://github.com/pujapoudyal/self-supervised-simclr-stl10.git
cd self-supervised-simclr-stl10

# 2. Environment (choose one)
pip install -r requirements.txt
# or
conda env create -f environment.yml && conda activate simclr-env

# 3. Launch
jupyter notebook simclr_stl10.ipynb
```

---

## Experiment summary

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Encoder | ResNet-18 | Colab free-tier feasibility; swap to ResNet-50 for paper setting |
| Projection head | Linear → BN → ReLU → Linear (512 → 128) | Chen et al. default |
| Loss | NT-Xent, τ = 0.5 | Optimal temperature for STL-10 (paper) |
| Optimiser | Adam, lr = 3e-4, cosine decay | Standard for vision SSL |
| Pretraining data | STL-10 unlabeled (100k images) | Designed for SSL |
| Linear eval data | STL-10 train (5k labelled) | Standard benchmark split |

### Results (30 pretraining epochs on Colab T4)

| Model | Test Accuracy |
|-------|--------------|
| Random ResNet-18 (baseline) | ~30–35% |
| SimCLR ResNet-18 (30 ep) | ~55–65% |
| SimCLR ResNet-18 (200 ep) | ~75–80% |
| SimCLR ResNet-50 (1000 ep, Chen et al.) | 91.2% |

---

## Notebook structure

| Cell | Content |
|------|---------|
| 0 | Title, motivation, dataset overview |
| 1 | Dependency check |
| 2 | Imports and reproducibility setup |
| 3 | `Config` dataclass (all hyperparameters in one place) |
| 4–5 | SimCLR augmentation pipeline with theory |
| 6 | Data loading (unlabeled + labeled splits) |
| 7–8 | ResNet-18 encoder + projection head |
| 9–10 | NT-Xent loss with derivation and sanity check |
| 11 | Pretraining loop with cosine LR schedule |
| 12 | Training curves |
| 13–14 | Linear probe evaluation + random baseline |
| 15 | t-SNE visualisation (SimCLR vs random) |
| 16 | Per-class accuracy bar charts |
| 17 | Results summary table |
| 18 | Analysis: regime-dependence of model selection |

---

## Key design decisions

**Projection head is discarded at evaluation time.**  
The NT-Xent loss is applied to the projection **z**, not the encoder output **h**.
This lets the projection head absorb augmentation artefacts, preserving the
encoder's semantic structure. Chen et al. (2020) show this improves linear probe
accuracy by ~10 pp.

**`drop_last=True` in the pretraining DataLoader.**  
NT-Xent builds negative pairs from within the batch. An incomplete final batch
would reduce the number of negatives, making the loss numerically inconsistent
across epochs.

**Gradient clipping (max_norm=1.0).**  
Not in the original paper but standard practice for training stability,
particularly with smaller batch sizes on Colab.

---

## Extending this notebook

| Extension | Change |
|-----------|--------|
| Stronger encoder | Set `backbone = "resnet50"` in `Config` |
| More pretraining | Set `pretrain_epochs = 200` |
| Label efficiency curve | Re-run linear probe at 100 / 500 / 1000 / 2500 / 5000 labels |
| MoCo comparison | Replace NTXentLoss with a momentum-contrast queue |
| CIFAR-10 | Replace `STL10` with `CIFAR10`; set `image_size = 32` |

---

## References

- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). *A Simple Framework for
  Contrastive Learning of Visual Representations.* ICML.
  [arXiv:2002.05709](https://arxiv.org/abs/2002.05709)
- He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). *Momentum Contrast for
  Unsupervised Visual Representation Learning.* CVPR.
  [arXiv:1911.05722](https://arxiv.org/abs/1911.05722)
- Grill, J.-B., Strub, F., Altché, F., et al. (2020). *Bootstrap Your Own Latent.*
  NeurIPS. [arXiv:2006.07733](https://arxiv.org/abs/2006.07733)
- Coates, A., Ng, A., & Lee, H. (2011). *An Analysis of Single-Layer Networks in
  Unsupervised Feature Learning.* AISTATS.

---

## License

MIT — see [LICENSE](LICENSE).

**Author:** Puja Poudel | [pujapoudyal.github.io](https://pujapoudyal.github.io)
