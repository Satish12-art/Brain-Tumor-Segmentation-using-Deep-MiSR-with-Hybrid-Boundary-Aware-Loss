#!/usr/bin/env python3
"""
5-fold cross-validation on the Figshare brain tumour dataset (Cheng et al., 2015).

For fold k in 1..5:
  test  = fold k          (used once, after training finishes)
  val   = fold k % 5 + 1  (used only to pick the best epoch)
  train = the other three folds

Folds come from brain/cvind.mat, which is patient-level: no patient spans two folds.
The index file is assumed to map entry i-1 to slice i.mat (checked: all 3064 files exist).

Examples (run from the repo root; a GPU runtime is strongly recommended):
  python run_cv.py --out results/main --epochs 100
  python run_cv.py --out results/no_attention --epochs 100 --no_attention
  python run_cv.py --out results/no_boundary --epochs 100 --set w_boundary=0.0
  python run_cv.py --out results/no_deep_sup --epochs 100 --no_deep_sup
"""

import argparse
import ast
import json
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import dataset as D
from config import TrainingConfig
from model import build_model
from trainer import Trainer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "brain" / "dataset_files"
CV_FILE = ROOT / "brain" / "cvind.mat"
TUMOUR_CLASSES = {1: "meningioma", 2: "glioma", 3: "pituitary"}
REPORT_KEYS = list(TUMOUR_CLASSES.values()) + ["any_tumour"]
N_FOLDS = 5


class FigshareSlices(Dataset):
    """Reads Figshare .mat slices. Tumour pixels hold the class label (1, 2, 3)."""

    def __init__(self, slice_ids, transforms):
        self.slice_ids = list(slice_ids)
        self.transforms = transforms

    def __len__(self):
        return len(self.slice_ids)

    def __getitem__(self, idx):
        sid = int(self.slice_ids[idx])
        with h5py.File(DATA_DIR / f"{sid}.mat", "r") as f:
            g = f["cjdata"]
            img = np.array(g["image"], dtype=np.float32)
            tumour = np.array(g["tumorMask"], dtype=np.uint8)
            label = int(np.array(g["label"]).ravel()[0])
        mask = (tumour * label).astype(np.uint8)

        img = D.prepare_input(img)  # (H, W, 1), same pipeline the app uses

        out = self.transforms(image=img, mask=mask)
        return out["image"].float(), out["mask"].long()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_fold_labels():
    """Fold id (1..5) for slice i is entry i-1 of cvind."""
    with h5py.File(CV_FILE, "r") as f:
        folds = f["cvind"][0].astype(int)
    if len(folds) != 3064 or set(folds) != set(range(1, 6)):
        raise ValueError("Expected the official Figshare folds")
    return folds


def patient_index(folds):
    patients, seen = {}, {}
    for sid, fold in enumerate(folds, 1):
        with h5py.File(DATA_DIR / f"{sid}.mat", "r") as f:
            pid = tuple(f["cjdata/PID"][()].ravel())
        if not pid or seen.setdefault(pid, fold) != fold:
            raise ValueError(f"Missing PID or patient overlap at slice {sid}")
        patients[sid] = pid
    if len(seen) != 233:
        raise ValueError("Expected 233 Figshare patients")
    return patients


def split_for_fold(folds, k):
    ids = np.arange(1, len(folds) + 1)
    test_fold = k
    val_fold = k % N_FOLDS + 1
    test = ids[folds == test_fold]
    val = ids[folds == val_fold]
    train = ids[(folds != test_fold) & (folds != val_fold)]
    return train, val, test


def dice_or_none(pred, gt):
    """Dice on one slice. If the class is absent from ground truth, a predicted positive scores 0
    (false positives are penalised, not dropped). Returns None only when neither has the class."""
    if gt.sum() == 0:
        return 0.0 if pred.sum() > 0 else None
    inter = np.logical_and(pred, gt).sum()
    return float(2.0 * inter / (pred.sum() + gt.sum()))


@torch.no_grad()
def per_slice_dice(model, loader, device, num_classes):
    model.eval()
    rows = []
    for images, targets in loader:
        logits, _, _ = model(images.to(device))
        pred = logits.argmax(dim=1).cpu().numpy()
        gt = targets.numpy()
        for p, g in zip(pred, gt):
            row = {TUMOUR_CLASSES[c]: dice_or_none(p == c, g == c) for c in range(1, num_classes)}
            row["any_tumour"] = dice_or_none(p > 0, g > 0)
            row["confusion"] = np.bincount(
                (g * num_classes + p).ravel(), minlength=num_classes**2
            ).reshape(num_classes, num_classes).tolist()
            rows.append(row)
    return rows


def bootstrap_ci(values, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise_slices(rows):
    out = {}
    for key in REPORT_KEYS:
        vals = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
        if len(vals) == 0:  # class never appears in this test fold
            out[key] = {"mean": None, "std": None, "ci95": None, "n_slices": 0}
            continue
        lo, hi = bootstrap_ci(vals)
        out[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "ci95": [lo, hi],
            "n_slices": int(len(vals)),
        }
    return out


def parse_override(text):
    key, _, raw = text.partition("=")
    if not key or not _:
        raise argparse.ArgumentTypeError(f"--set expects key=value, got {text!r}")
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        value = raw
    return key.strip(), value


def run_fold(k, args, folds, out_dir):
    train_ids, val_ids, test_ids = split_for_fold(folds, k)
    if args.max_slices:
        train_ids, val_ids, test_ids = (x[: args.max_slices] for x in (train_ids, val_ids, test_ids))

    fold_dir = out_dir / f"fold{k}"
    cfg = TrainingConfig(
        image_size=(args.image_size, args.image_size),
        num_classes=4,          # background + meningioma, glioma, pituitary
        in_channels=1,          # this dataset only has T1c; see README
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        pretrained=not args.no_pretrained,
        seed=args.seed + k,
        num_workers=args.num_workers,
        use_attention=not args.no_attention,
        checkpoint_dir=str(fold_dir / "checkpoints"),
        log_dir=str(fold_dir / "runs"),
    )
    cfg.variant = args.variant
    if args.variant == "v4":
        cfg.embed_dim = 192
        cfg.w_ce, cfg.w_tversky, cfg.w_dice, cfg.w_boundary = 0.30, 0.50, 0.15, 0.05
        cfg.w_iou = cfg.w_lovasz = 0.
    if args.no_deep_sup:
        cfg.use_deep_supervision = False
        cfg.deep_sup_weights = [1.0]
    for key, value in args.overrides:
        if not hasattr(cfg, key):
            raise SystemExit(f"unknown config field: {key}")
        setattr(cfg, key, value)

    if (Path(cfg.checkpoint_dir) / "best_model.pth").exists():
        raise FileExistsError(f"Use a fresh output directory for {fold_dir}")
    (fold_dir / "config.json").write_text(json.dumps(vars(cfg), indent=2))
    seed_everything(cfg.seed)
    print(f"\n===== fold {k}: train {len(train_ids)} | val {len(val_ids)} | test {len(test_ids)} slices =====")

    train_tf = D.get_train_transforms(cfg.image_size)
    if hasattr(train_tf, "set_random_seed"):
        train_tf.set_random_seed(cfg.seed)
    val_tf = D.get_val_transforms(cfg.image_size)
    loader_kw = dict(num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
    train_loader = DataLoader(FigshareSlices(train_ids, train_tf), batch_size=cfg.batch_size,
                              shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(FigshareSlices(val_ids, val_tf), batch_size=cfg.batch_size, **loader_kw)
    test_loader = DataLoader(FigshareSlices(test_ids, val_tf), batch_size=cfg.batch_size, **loader_kw)

    model = build_model(cfg)
    trainer = Trainer(model, cfg)
    trainer.fit(train_loader, val_loader)

    # Test uses the best-validation checkpoint only; the test fold never influenced training
    best = torch.load(Path(cfg.checkpoint_dir) / "best_model.pth", map_location=trainer.device)
    model.load_state_dict(best["model_state_dict"])
    rows = per_slice_dice(model, test_loader, trainer.device, cfg.num_classes)
    summary = summarise_slices(rows)

    fold_dir.mkdir(parents=True, exist_ok=True)
    (fold_dir / "test_per_slice.json").write_text(json.dumps(rows))
    (fold_dir / "test_ids.json").write_text(json.dumps([int(i) for i in test_ids]))  # for paired comparison
    (fold_dir / "test_summary.json").write_text(json.dumps({
        "fold": k,
        "best_epoch": best["epoch"],
        "best_val_dice": best["best_dice"],
        "config": {f: getattr(cfg, f) for f in cfg.__dataclass_fields__},
        "test": summary,
    }, indent=2, default=str))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=["v3", "v4"], default="v3")
    p.add_argument("--out", required=True, help="output folder (relative to repo root)")
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--no_attention", action="store_true", help="ablation: remove hybrid attention stack")
    p.add_argument("--no_deep_sup", action="store_true", help="ablation: single output, no deep supervision")
    p.add_argument("--no_pretrained", action="store_true", help="skip ImageNet weights (offline smoke tests)")
    p.add_argument("--max_slices", type=int, default=0, help="debug: cap slices per split (0 = all)")
    p.add_argument("--set", dest="overrides", action="append", default=[], type=parse_override,
                   metavar="KEY=VALUE", help="override any TrainingConfig field, e.g. w_iou=0.0")
    args = p.parse_args()

    out_dir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    folds = load_fold_labels()
    patient_index(folds)
    per_fold = {k: run_fold(k, args, folds, out_dir) for k in args.folds}

    cross = {}
    for key in REPORT_KEYS:
        per_fold_vals = {int(k): per_fold[k][key]["mean"] for k in args.folds if per_fold[k][key]["mean"] is not None}
        means = np.array(list(per_fold_vals.values()))
        cross[key] = {
            "mean": float(means.mean()) if len(means) else None,
            "std_across_folds": float(means.std(ddof=1)) if len(means) > 1 else 0.0,
            "per_fold_mean": per_fold_vals,
        }
    (out_dir / "cv_summary.json").write_text(json.dumps({"args": vars(args), "cross_fold": cross}, indent=2, default=str))

    print("\n===== test Dice (mean +/- std across folds) =====")
    for key in REPORT_KEYS:
        c = cross[key]
        if c["mean"] is None:
            print(f"  {key:<12} no test slices")
        else:
            print(f"  {key:<12} {c['mean']:.4f} +/- {c['std_across_folds']:.4f}")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
