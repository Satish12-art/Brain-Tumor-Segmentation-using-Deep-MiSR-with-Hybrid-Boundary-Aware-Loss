"""
=============================================================================
Deep-MiSR v3 — Notebook Builder
=============================================================================
Helper script to compile config, dataset, losses, model, trainer, postprocess,
and evaluation blocks into a beautiful, self-contained Google Colab notebook.
"""

import json
from pathlib import Path

def build():
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    def add_markdown(text):
        notebook["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.split("\n")]
        })

    def add_code(code_lines):
        notebook["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code_lines.split("\n")]
        })

    # Cell 1: Welcome & Research Paper Abstract
    add_markdown("""# Deep-MiSR v3: Multi-Scale Intelligent Segmentation Network for Brain Tumor MRI
**A SOTA Brain Tumor Segmentation Pipeline featuring EfficientNetV2 Encoder, SegFormer Decoder, Hybrid Attention Stack, CLFI, CAM, and BRM**

### Research Abstract
Brain tumor segmentation is crucial in neuro-oncology. We present **Deep-MiSR v3**, combining a pretrained **EfficientNetV2** backbone with a **SegFormer All-MLP Decoder** optimized with:
1. **Hybrid Attention Stack** (Coordinate + Channel + Spatial + Residual calibration)
2. **Cross-Level Feature Interaction (CLFI)**
3. **Context Aggregation Module (CAM)**
4. **Dynamic MixConv Decoder**
5. **Boundary Refinement Module (BRM)**
6. **Uncertainty-aware Refinement Module (URM)**
7. **Composite Loss Blend** (Dice, Focal Tversky, Boundary, Jaccard, Lovasz) with **Deep Supervision**

This notebook is fully self-contained, runs end-to-end, and generates synthetic multi-modal MRI scans if local datasets are not available.""")

    # Cell 2: Dependencies Installation
    add_markdown("## 1. Install Dependencies\nWe install `timm` for SOTA backbones, `albumentations` for data augmentations, and other packages.")
    add_code("!pip install -q timm albumentations opencv-python-headless tqdm matplotlib")

    # Cell 3: Imports & Configuration
    add_markdown("## 2. Imports & Configuration\nWe define the `TrainingConfig` dataclass as the single source of truth for all training parameters.")
    
    # Read config.py content
    config_content = Path("config.py").read_text()
    add_code(config_content)

    # Cell 4: Preprocessing & Dataset Loading
    add_markdown("## 3. Adaptive Preprocessing & Dataset Pipeline\nImplements Skull Stripping, N4 bias correction, CLAHE, Bilateral filtering, and generates 4-channel synthetic MRI slices (T1, T1c, T2, FLAIR).")
    
    # Read dataset.py content
    dataset_content = Path("dataset.py").read_text()
    add_code(dataset_content)

    # Cell 5: Model Architecture
    add_markdown("## 4. Deep-MiSR v3 SOTA Model Architecture\nDetailed PyTorch implementation of the Deep-MiSR v3 model, including Hybrid Attention, CLFI, CAM, BRM, and URM.")
    
    # Read model.py content
    model_content = Path("model.py").read_text()
    add_code(model_content)

    # Cell 6: Custom Losses
    add_markdown("## 5. Composite Hybrid Loss & Deep Supervision\nImplements Dice Loss, Focal Tversky Loss, GPU-based Boundary Loss, Jaccard IoU Loss, and Lovasz-Softmax Loss.")
    
    # Read losses.py content
    losses_content = Path("losses.py").read_text()
    add_code(losses_content)

    # Cell 7: Trainer Module
    add_markdown("## 6. SOTA Trainer Module\nImplements training loops with discriminative learning rates, Automatic Mixed Precision (AMP), and Exponential Moving Average (EMA).")
    
    # Read trainer.py content
    trainer_content = Path("trainer.py").read_text()
    add_code(trainer_content)

    # Cell 8: Post-Processing Module
    add_markdown("## 7. Morphological Post-Processing\nImplements Connected Components, Hole Filling, Morphological Closing, and Small Region Removal.")
    
    # Read postprocess.py content
    postprocess_content = Path("postprocess.py").read_text()
    add_code(postprocess_content)

    # Cell 9: Execution cell
    add_markdown("## 8. Training Execution & Model Verification\nWe instantiate the model, load datasets, run training for a few epochs, and track training metrics.")
    add_code("""# 1. Initialize config and display it
cfg = TrainingConfig(epochs=5, batch_size=4, freeze_epochs=1)
cfg.display()

# 2. Build model
model = build_model(cfg)

# 3. Create datasets and loaders
train_dataset = BrainTumorDataset(is_train=True, num_synthetic_samples=40, image_size=(512, 512))
val_dataset = BrainTumorDataset(is_train=False, num_synthetic_samples=10, image_size=(512, 512))

train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

# 4. Train model using our Trainer
trainer = Trainer(model, cfg)
trainer.fit(train_loader, val_loader)""")

    # Cell 10: Plotting Results
    add_markdown("## 9. Performance Curves and Log Plotting")
    add_code("""import pandas as pd
import matplotlib.pyplot as plt

# Load log file
log_file = Path(cfg.log_dir) / cfg.csv_log_file
if log_file.exists():
    df = pd.read_csv(log_file)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Losses
    plt.subplot(1, 2, 1)
    plt.plot(df['epoch'], df['train_loss'], label='Train Loss', marker='o')
    plt.plot(df['epoch'], df['val_loss'], label='Val Loss', marker='s')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    
    # Plot Dice and IoU
    plt.subplot(1, 2, 2)
    plt.plot(df['epoch'], df['val_dice'], label='Val Dice', marker='o', color='green')
    plt.plot(df['epoch'], df['val_iou'], label='Val IoU', marker='s', color='blue')
    plt.title('Validation Accuracy Metrics')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.show()
else:
    print("Log file not found.")""")

    # Cell 11: Inference & Visualization Subplot
    add_markdown("## 10. Pipeline Stage Visualization & Explainability\nVisualize all steps: raw modalities, skull-stripped brain, target tumor mask, predicted mask, predicted boundary, and post-processed mask.")
    add_code("""# Get a validation sample
img_t, mask_t = val_dataset[0]

# Add batch dimension and send to device
model.eval()
with torch.no_grad():
    input_tensor = img_t.unsqueeze(0).to(trainer.device)
    
    # Run test-time augmentation (TTA)
    prob_map = test_time_augmentation(model, input_tensor)
    
    # Get predictions
    pred_mask = (prob_map[:, 1] > 0.5).cpu().numpy()[0]
    
    # Get raw model outputs for edges
    _, pred_edges, _ = model(input_tensor)
    if pred_edges is not None:
        edge_map = pred_edges.cpu().numpy()[0, 0]
    else:
        edge_map = np.zeros((512, 512))

# Post-processing refinement
from postprocess import refine_predictions
post_processed_mask = refine_predictions(prob_map.cpu().numpy()[0], threshold=0.5, min_size=64)

# Plot everything
fig, axes = plt.subplots(2, 4, figsize=(18, 9))

# Show modalities
axes[0, 0].imshow(img_t[0].numpy(), cmap='gray')
axes[0, 0].set_title('T1 Modality (Skull Stripped)')
axes[0, 0].axis('off')

axes[0, 1].imshow(img_t[1].numpy(), cmap='gray')
axes[0, 1].set_title('T1c Modality (Enhanced Core)')
axes[0, 1].axis('off')

axes[0, 2].imshow(img_t[2].numpy(), cmap='gray')
axes[0, 2].set_title('T2 Modality (Edema)')
axes[0, 2].axis('off')

axes[0, 3].imshow(img_t[3].numpy(), cmap='gray')
axes[0, 3].set_title('FLAIR Modality')
axes[0, 3].axis('off')

# Show Ground Truth and Predictions
axes[1, 0].imshow(mask_t.numpy(), cmap='jet')
axes[1, 0].set_title('Ground-Truth Tumor Mask')
axes[1, 0].axis('off')

axes[1, 1].imshow(pred_mask, cmap='jet')
axes[1, 1].set_title('Raw Segmented Tumor Mask')
axes[1, 1].axis('off')

axes[1, 2].imshow(edge_map, cmap='inferno')
axes[1, 2].set_title('Predicted Tumor Boundary')
axes[1, 2].axis('off')

axes[1, 3].imshow(post_processed_mask, cmap='jet')
axes[1, 3].set_title('Post-Processed Tumor Mask')
axes[1, 3].axis('off')

plt.tight_layout()
plt.show()""")

    # Write notebook file
    notebook_path = "DeepMiSR_v3_Full_Pipeline.ipynb"
    with open(notebook_path, "w") as f:
        json.dump(notebook, f, indent=2)
    print(f"Successfully generated notebook: {notebook_path}")

if __name__ == "__main__":
    build()
