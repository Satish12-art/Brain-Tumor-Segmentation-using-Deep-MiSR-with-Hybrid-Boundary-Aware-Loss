"""Research viewer for single-channel Figshare CV checkpoints."""
import json
from pathlib import Path

import h5py
import numpy as np
import streamlit as st
import torch
from PIL import Image

from config import TrainingConfig
from dataset import get_val_transforms, prepare_input
from model import build_model

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_model(path, modified, config_text):
    settings = json.loads(config_text)
    if (settings["in_channels"], settings["num_classes"]) != (1, 4):
        raise ValueError("Expected a single-channel, four-class Figshare run.")
    settings.update(pretrained=False, checkpoint_dir=str(path.parent),
                    log_dir=str(path.parent.parent / "runs"))
    cfg = TrainingConfig(**settings)
    model = build_model(cfg)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    return model.eval(), cfg


def prepare_tensor(raw, size):
    image = prepare_input(raw)
    sample = get_val_transforms(tuple(size))(image=image, mask=np.zeros(raw.shape, np.uint8))
    return sample["image"].float().unsqueeze(0)


def main():
    st.title("DeepMiSR segmentation viewer")
    st.caption("Research use only. Predicted regions cannot establish a diagnosis or prognosis.")
    paths = sorted(p for p in (ROOT / "results").glob("*/fold*/checkpoints/best_model.pth")
                   if not p.relative_to(ROOT / "results").parts[0].startswith("smoke"))
    if not paths:
        st.warning("No trained fold found under results/<run>/fold*/checkpoints/.")
        return
    path = st.selectbox("Validation-selected checkpoint", paths,
                        format_func=lambda p: str(p.relative_to(ROOT)))
    upload = st.file_uploader("T1 contrast-enhanced slice. Original Figshare MAT preferred.",
                              type=["mat", "png", "tiff", "tif"])
    if upload is None:
        return
    try:
        config = (path.parent.parent / "config.json").read_text()
        model, cfg = load_model(path, path.stat().st_mtime_ns, config)
        if upload.name.lower().endswith(".mat"):
            with h5py.File(upload, "r") as f:
                raw = np.asarray(f["cjdata/image"], dtype=np.float32)
        else:
            raw = np.asarray(Image.open(upload).convert("F"))
        if raw.ndim != 2 or not np.isfinite(raw).all() or np.ptp(raw) == 0:
            raise ValueError("Expected a nonconstant, finite 2D slice.")
        with torch.inference_mode():
            logits = model(prepare_tensor(raw, cfg.image_size))[0]
            mask = logits.argmax(1)[0].numpy()
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, EOFError) as error:
        st.error(f"Could not run inference. {error}")
        return
    colors = np.array([[0,0,0], [255,165,0], [50,190,255], [200,100,220]], dtype=np.uint8)
    left, right = st.columns(2)
    left.image((raw - raw.min()) / np.ptp(raw), caption="Input slice")
    right.image(colors[mask], caption="Predicted mask")
    st.caption("Orange · meningioma    Blue · glioma    Purple · pituitary")
    st.metric("Predicted foreground pixels", int(np.count_nonzero(mask)))


if __name__ == "__main__":
    main()
