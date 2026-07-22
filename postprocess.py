"""
=============================================================================
Deep-MiSR v3 — Post-Processing Module
=============================================================================

Implements SOTA post-processing refinements to improve final segmentations:
1. Morphological Closing: Joins fragmented regions and smooths boundaries.
2. Flood-Fill Hole Filling: Fills dark internal holes within segmented tumor masks.
3. Small Region Removal: Filters out spurious false-positive detections.
4. Largest Connected Component (LCC): Retains the primary tumor mass.
"""

import numpy as np
import cv2
import torch


def morphological_closing(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Applies morphological closing (dilation followed by erosion) to close holes and bridge small gaps.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """
    Fills internal holes inside binary segmentation mask using flood-fill.
    """
    h, w = mask.shape[:2]
    # Ensure binary format
    binary = (mask > 0).astype(np.uint8) * 255
    
    # Create copy for flood-fill
    flood_fill = binary.copy()
    
    # Mask used to flood fill (must be 2 pixels wider and taller)
    fill_mask = np.zeros((h + 2, w + 2), np.uint8)
    
    # Floodfill from point (0, 0)
    cv2.floodFill(flood_fill, fill_mask, (0, 0), 255)
    
    # Invert floodfilled image
    flood_fill_inv = cv2.bitwise_not(flood_fill)
    
    # Combine original binary image with inverted floodfilled image
    filled = binary | flood_fill_inv
    return (filled > 0).astype(np.uint8)


def remove_small_regions(mask: np.ndarray, min_size: int = 64) -> np.ndarray:
    """
    Filters out connected components smaller than min_size pixels.
    """
    binary = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    
    cleaned = np.zeros_like(binary)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            cleaned[labels == i] = 1
            
    return cleaned


def extract_largest_component(mask: np.ndarray) -> np.ndarray:
    """
    Extracts the single largest connected component (LCC).
    """
    binary = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    
    if num_labels <= 1:
        return binary
        
    # Stats array: index 0 is background, so look from index 1
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    
    lcc = (labels == largest_label).astype(np.uint8)
    return lcc


def refine_predictions(
    probs: np.ndarray, 
    threshold: float = 0.5,
    min_size: int = 64,
    use_lcc: bool = False
) -> np.ndarray:
    """
    Complete Post-Processing Pipeline:
    1. Threshold probability map -> binary mask
    2. Apply morphological closing to bridge gaps
    3. Flood-fill to fill internal holes
    4. Remove small connected components (noise removal)
    5. Optionally extract only the largest connected component
    """
    # 1. Threshold
    binary = (probs > threshold).astype(np.uint8)
    if binary.sum() == 0:
        return binary
        
    # 2. Morphological Closing
    closed = morphological_closing(binary, kernel_size=5)
    
    # 3. Fill Holes
    filled = fill_holes(closed)
    
    # 4. Remove small regions
    cleaned = remove_small_regions(filled, min_size=min_size)
    
    # 5. Extract Largest component (if configured)
    if use_lcc:
        cleaned = extract_largest_component(cleaned)
        
    return cleaned


def refine_predictions_pytorch(
    logits: torch.Tensor,
    threshold: float = 0.5,
    min_size: int = 64,
    use_lcc: bool = False
) -> torch.Tensor:
    """
    PyTorch wrapper that runs refinement on CPU using OpenCV and transfers results back to GPU.
    """
    device = logits.device
    # Apply softmax and extract foreground tumor channel (idx=1)
    probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
    
    refined_batch = []
    for i in range(probs.shape[0]):
        refined = refine_predictions(probs[i], threshold, min_size, use_lcc)
        refined_batch.append(refined)
        
    refined_tensor = torch.from_numpy(np.stack(refined_batch, axis=0)).long().to(device)
    return refined_tensor
