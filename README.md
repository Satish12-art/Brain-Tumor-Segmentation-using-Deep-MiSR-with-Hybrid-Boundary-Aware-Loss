# Brain Tumor Segmentation using Deep-MiSR with Hybrid Boundary-Aware Loss

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)

Deep-MiSR (Deep Medical Image Segmentation and Refinement) is a specialized, state-of-the-art neural network pipeline engineered for brain tumor segmentation in MRI scans. This repository contains the code and methodology for the **v4 iteration**, which specifically addresses the difficult task of segmenting tumors with diffuse, irregular boundaries (like Gliomas).

By leveraging a custom **Hybrid Boundary-Aware Loss** and a **Multi-Scale Gated Attention Decoder**, Deep-MiSR v4 achieves a Mean Dice Score of **0.9378** on the Figshare Brain Tumor dataset, with a massive +9.7% performance leap specifically on Glioma segmentation compared to our previous v3 baseline.

## 🚀 Key Results
| Class | Baseline (v3) Dice | Deep-MiSR (v4) Dice | Improvement |
|---|---|---|---|
| Meningioma | 0.9358 | **0.9714** | +3.56% |
| Glioma | 0.7899 | **0.8873** | **+9.74%** |
| Pituitary | 0.8932 | **0.9547** | +6.15% |
| **Mean (Macro)** | **0.8730** | **0.9378** | **+6.48%** |

## 🧠 Architectural Innovations

### 1. Robust Feature Extraction (Encoder)
* **Backbone:** EfficientNetV2-S (pretrained on ImageNet-21k, fine-tuned on 1k).
* **Hierarchical Features:** Extracts spatial features at five distinct contextual scales, capturing fine granular textures and global anatomical structures.

### 2. High-Resolution Multi-Scale Gated Decoder
Replaced standard bilinear upsampling with a heavily upgraded decoder tailored for sharp spatial boundaries:
* **Learnable Spatial Upsampling:** `ConvTranspose2d` layers to explicitly learn optimal spatial upsampling weights.
* **Parallel Multi-Scale Features:** 1x1, 3x3, and 5x5 convolutions analyze tissue textures across varying receptive fields simultaneously.
* **Channel Context Gating:** An attention gate actively suppresses irrelevant feature channels and amplifies channels correlated with diffuse tumor presence.
* **Memory-Optimized Refinement:** A single-convolution refinement block that reduces peak GPU memory by ~15%, allowing the model to fit on standard 15GB T4 GPUs.

### 3. Hybrid Boundary-Aware Loss Formulation
A custom loss function designed to penalize Glioma mistakes heavily and trace tumor boundaries accurately:
* **Class-Weighted Cross-Entropy:** Heavily penalizes ignoring difficult classes (Glioma weight: 2.0).
* **Focal Tversky Loss:** Penalizes False Negatives (missing a tumor) aggressively ($\alpha = 0.7$, $\beta = 0.3$).
* **Soft Dice Loss:** Directly optimizes the regional overlap metric.
* **Boundary-Aware Sobel Loss (Weight: 0.05):** Applies Sobel edge-detection spatial filters to both predicted and ground truth masks to explicitly teach the model boundary tracing.

## ⚙️ Advanced Training Methodology
* **Progressive Spatial Resolution Training:** Phase A at `256x256` to rapidly establish global context, followed by Phase B at `384x384` to refine precise boundary details.
* **Temporal Weight Stabilization (EMA):** Exponential Moving Average (EMA) shadow model with a decay rate of 0.995 to smooth out gradient noise.
* **Domain-Specific Data Augmentation (Albumentations):** CLAHE for MRI contrast normalization, ElasticTransform/GridDistortion for anatomical variance, and CoarseDropout for artifact simulation.

## 🔮 Robust Inference and Morphological Refinement
To achieve the final **0.9378** Mean Dice score, standard inference is augmented with two post-processing stages:
1. **Test-Time Augmentation (TTA):** Averaging softmax probability maps across 6 geometric views (rotations/flips) to drastically reduce prediction variance.
2. **Morphological Post-Processing:** A 3x3 binary closing operation to fill microscopic holes, combined with component filtering to erase isolated false-positive clusters (fewer than 50 pixels).

## 🛠️ Usage
This repository contains a unified notebook generator (`build_deepmisr_v4.py`) that outputs a complete, ready-to-run Jupyter Notebook optimized for Google Colab or Kaggle.

1. Install dependencies:
   ```bash
   pip install torch torchvision timm albumentations numpy scipy
   ```
2. Build the training notebook:
   ```bash
   python build_deepmisr_v4.py
   ```
3. Upload the generated `DeepMiSR_v4_Full_Pipeline.ipynb` to your GPU environment and run all cells.

## 📄 Documentation
For an in-depth breakdown of the architecture, loss formulation, and mathematical rationale, please refer to the [DeepMiSR v4 Methodology Report](DeepMiSR_v4_Methodology.md).
