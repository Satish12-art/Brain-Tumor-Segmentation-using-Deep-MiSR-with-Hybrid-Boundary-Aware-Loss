# DeepMiSR brain tumour segmentation

This repository compares two segmentation models on the [Cheng Figshare dataset](https://doi.org/10.6084/m9.figshare.1512427.v5). Inputs are single-channel contrast-enhanced T1 MRI slices. Outputs are background, meningioma, glioma and pituitary tumour masks.

**Evidence status.** The historical 0.9378 macro Dice and 0.0974 glioma improvement lack matched held-out predictions. Both remain unverified. CPU smoke tests check execution only. The original notebooks and [methodology](DeepMiSR_v4_Methodology.md) describe earlier experiments.

## Controlled comparison

The v3 reference uses the repository's DeepMiSR_v3 and five-term hybrid loss. The v4 arm uses the v4 notebook architecture, 192-channel decoder and weighted CE, Tversky, Dice and Sobel objective. Both use the same trainer, auxiliary edge supervision, preprocessing, resolution, seeds and raw argmax evaluation. This design tests the combined changes. It cannot isolate a single loss term or reproduce the notebooks' historical schedules.

Place cvind.mat in brain/ and files 1.mat through 3064.mat in brain/dataset_files/. In a Colab GPU runtime with the project as the current directory, run the following as shell commands. Use persistent storage for results. The commands use a small batch for GPU memory.

```bash
python -m pip install -r requirements.txt
python run_cv.py --variant v3 --out results/v3 --epochs 100 --image_size 384 --batch_size 2
python run_cv.py --variant v4 --out results/v4 --epochs 100 --image_size 384 --batch_size 2
python compare_runs.py results/v4 results/v3
streamlit run streamlit_app.py
```

Each outer fold is tested once. The next fold cyclically selects checkpoints by foreground macro Dice from validation pixel counts. The remaining three folds train the model. The driver verifies separation of 233 patients. Use --folds 1 through --folds 5 in separate sessions if needed. In that case cv_summary.json covers only the last invocation. The paired report reads all five fold directories. Preserve local per-slice files for comparison. Git includes fold configs, training CSVs and aggregate summaries and excludes checkpoints, case-level outputs and smoke runs.

The viewer uses the selected fold's config and best weights. For matching intensities and orientation, use original MAT images. Research use only.

## Interpreting results

The driver reports descriptive slice Dice and fold variation. Slice bootstrap intervals ignore within-patient dependence. Use compare_vs_v3.json for patient-level inference. It pools pixel counts over each patient's slices, then weights patients equally. Any-tumour Dice merges all foreground labels. Class-specific results use patients with that reference class. Inspect the slice reports for false positives outside these groups.

The paired report gives v4 minus v3 mean Dice, percentile intervals from 5,000 patient resamples and two-sided Wilcoxon signed-rank tests with Bonferroni correction across four endpoints. These intervals condition on the fitted models. Training sets overlap across folds and training variability is unmeasured. Signed-rank tests concern symmetric paired differences and do not directly test mean improvement.

## Published Figshare results

| Study | Reported Dice | Evaluation |
| --- | --- | --- |
| [ISMRM 2022, abstract 2228](https://cds.ismrm.org/protected/22MProceedings/PDFfiles/2228.html) | 0.8048 for 2D U-Net and 0.881 for YOLOv5-guided patches | Held-out 46 patients, 592 images |
| [Two-headed UNetEfficientNets](https://link.springer.com/article/10.1007/s00432-024-05718-1) | 0.8947 for B0 | Average across the three tumour types |

Differences in splits, aggregation and postprocessing limit direct ranking. Neither paper supplies paired predictions for this experiment.
