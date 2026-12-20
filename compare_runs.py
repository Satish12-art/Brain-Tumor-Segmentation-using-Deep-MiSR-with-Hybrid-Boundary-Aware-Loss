"""Paired patient analysis of complete out-of-fold Figshare predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from run_cv import REPORT_KEYS, bootstrap_ci, load_fold_labels, patient_index


def load_run(path, folds, patients):
    pooled = {}
    for k in range(1, 6):
        folder = path / f"fold{k}"
        ids = json.loads((folder / "test_ids.json").read_text())
        rows = json.loads((folder / "test_per_slice.json").read_text())
        if sorted(ids) != (np.flatnonzero(folds == k) + 1).tolist() or len(rows) != len(ids):
            raise ValueError(f"Missing, duplicated or incorrect test cases in {folder}")
        for sid, row in zip(ids, rows):
            matrix = np.asarray(row["confusion"])
            if matrix.shape != (4, 4) or matrix.dtype.kind not in "iu" or matrix.min() < 0:
                raise ValueError(f"Invalid counts for slice {sid}")
            pooled.setdefault(patients[sid], np.zeros((4, 4), dtype=np.int64))[:] += matrix
    return np.stack([pooled[p] for p in sorted(pooled)])


def scores(counts, c):
    # Pool slices within each patient. Class-specific cohorts use the reference only.
    region = slice(1, None) if c == 4 else slice(c, c+1)
    gt = counts[:, region, :].sum((1, 2))
    pred = counts[:, :, region].sum((1, 2))
    tp = counts[:, region, region].sum((1, 2))
    keep = gt > 0
    return 2 * tp[keep] / (gt + pred)[keep]


def compare(a, b):
    if not np.array_equal(a.sum(2), b.sum(2)):
        raise ValueError("Reference pixel counts differ between runs")
    report = {}
    for c, name in enumerate(REPORT_KEYS, 1):
        x, y = scores(a, c), scores(b, c)
        diff = x - y
        if len(diff) < 2:
            raise ValueError(f"Insufficient patients for {name}")
        p = float(wilcoxon(diff, alternative="two-sided").pvalue) if np.any(diff) else 1.
        report[name] = dict(n=len(x), mean_a=x.mean(), mean_b=y.mean(), diff=diff.mean(),
                            ci95=bootstrap_ci(diff, n_boot=5000), p_wilcoxon=p,
                            p_bonferroni=min(1., len(REPORT_KEYS)*p))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    args = parser.parse_args()
    folds = load_fold_labels()
    patients = patient_index(folds)
    report = compare(load_run(args.run_a, folds, patients), load_run(args.run_b, folds, patients))
    result = json.dumps(dict(a=args.run_a.name, b=args.run_b.name, patient_dice=report),
                        indent=2, allow_nan=False)
    (args.run_a / f"compare_vs_{args.run_b.name}.json").write_text(result)
    print(result)
