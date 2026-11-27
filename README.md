# Self-supervised 3D-print image clustering

This project creates a CUDA-enabled Python environment and trains a compact, four-stage
CNN encoder on unlabeled 3D-print images. Its convolution/max-pooling design is inspired
by Khan et al., “Real-time defect detection in 3D printing using machine learning”
(Materials Today: Proceedings 42, 521–528, 2021,
[doi:10.1016/j.matpr.2020.10.482](https://doi.org/10.1016/j.matpr.2020.10.482));
it is not a layer-for-layer reproduction. Instead of the paper's supervised classifier,
the training objective is SimCLR contrastive learning; a two-cluster K-means step
groups held-out embeddings.

The FDM Kaggle dataset has five defect categories but no defect-free class. The
bioprinting dataset linked in the request has mostly missing completeness annotations.
The pipeline intentionally ignores folder names and annotations and does not invent
binary labels. Its `cluster_0` and `cluster_1` assignments are not guaranteed to mean
“defected” and “non-defected”; assigning those meanings requires labeled examples or
human review.

## Environment

The workspace `.venv` was created with Python 3.13. Install dependencies with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The requirements pin CUDA 12.8 PyTorch wheels for Windows; the NVIDIA driver
provides backward-compatible CUDA support, so a separate CUDA toolkit is not needed.
The installed build must report `torch.cuda.is_available()` as `True`.

The default run requires a working NVIDIA driver and a CUDA-enabled PyTorch build.
Check availability with:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

## Prepare data

Download and extract the [FDM 3D Printing Defect Dataset](https://www.kaggle.com/datasets/wengmhu/fdm-3d-printing-defect-dataset)
to a local directory, for example `data\fdm`. The loader searches recursively for
image files, so the five class folders may remain as downloaded; their folder labels
are not used.

The target bioprinting images are already in `images\`. The source for that dataset
is [Zenodo record 19602891](https://zenodo.org/records/19602891). If using a different
location, pass it with `--target-root`.

## Train, fine-tune, and test

From the repository root:

```powershell
.\.venv\Scripts\python.exe train.py --source-root data\fdm --target-root data\images
```

The script makes deterministic 70/15/15 train/validation/test splits separately for
each dataset. It trains on the FDM training split, selects the best checkpoint using
contrastive validation loss, continues training on the bioprint training split, then
reports two-cluster silhouette scores on each held-out test split. Cluster assignments
are written to `outputs\source_test_clusters.csv` and
`outputs\bioprint_test_clusters.csv`; split manifests, checkpoints, and loss histories
are saved under `outputs\`.

Reduce `--batch-size` if GPU memory is limited, or use `--epochs` and
`--finetune-epochs` to shorten a trial run. Silhouette score is an unlabeled clustering
metric, not classification accuracy.

## Labeled binary accuracy test

The [3D printing errors dataset on Kaggle](https://www.kaggle.com/datasets/mikulhe/3d-printing-errors)
contains an `OK` folder and folders for print errors. Download and extract it so the
class folders are directly under `data\3d-printing-errors`, for example:

```text
data\3d-printing-errors\OK\
data\3d-printing-errors\<error-class>\
```

Train a binary head from the existing self-supervised encoder and measure its
performance on a held-out, stratified test split:

```powershell
.\.venv\Scripts\python.exe evaluate_accuracy.py --dataset-root data\3d-printing-errors --checkpoint outputs\bioprint_simclr.pt
```

`OK`, `good`, and `normal` folders map to `non-defected`; every other top-level class
folder is mapped to `defected`. The evaluator fine-tunes the CNN and binary head on
the 70% training split, selects a checkpoint by validation balanced accuracy, and
reports accuracy, balanced accuracy, macro F1, confusion matrix, and per-class metrics
on the untouched 15% test split. It allows up to 20 epochs and stops each trial after
three consecutive epochs without improvement in validation balanced accuracy. By
default, it runs five trials with distinct random seeds; each completed trial saves
its seed, training time, epochs trained, test metrics, checkpoint, and per-image
predictions in a numbered folder such as
`outputs\accuracy_test\trial_001\`. Use `--trials` to change the number of trials.
Pass `--seed` to reproducibly generate the trial seeds, or `--patience` to change
early-stopping patience. This is a binary task: individual error types are grouped
together. The Kaggle images are collected from web image searches, so the result
measures this dataset's held-out performance and should not be treated as a guarantee
of real-world printer-camera accuracy. After each completed trial, the evaluator
updates `training_loss_by_trial.png` with one loss curve per trial and
`test_accuracy_by_trial.png` with the final held-out accuracy for each trial. It
also writes `accuracy_summary.md` and `accuracy_summary.csv`, reporting mean accuracy
and sample standard deviation across completed trials. Training and validation
accuracy are measured on their respective splits using the selected checkpoint and
deterministic evaluation transforms.
