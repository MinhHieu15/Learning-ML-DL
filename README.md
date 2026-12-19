# Learning ML, DL and Computer Vision

![tests](https://github.com/MinhHieu15/Learning-ML-DL/actions/workflows/test.yml/badge.svg)

Machine learning, deep learning and computer vision, written from scratch in Python, NumPy and PyTorch:
linear models, trees, k-means, PCA, an MLP with backprop, autograd, CNNs, detection, segmentation, tracking,
attention and ViT, then a robot perception project.

150-day plan: [ROADMAP.md](ROADMAP.md). One commit per day. Runs in parallel with
[Linear Algebra from scratch](https://github.com/MinhHieu15/Linear-Algebra-from-scratch).

## Layout

```
mlkit/       the library (from-scratch code)
tests/       pytest, results checked against sklearn / torch / OpenCV
notebooks/   dayXXX_<topic>.ipynb
notes/       dayXXX.md (template: notes/_template.md), notes/papers/
projects/    P1–P8 (see projects/README.md)
tools/       Study Hub: the daily reminder for this repo and the LA repo
```

More: [RESOURCES.md](RESOURCES.md) (courses, books) · [PAPERS.md](PAPERS.md) (what to read and when).

## Run

```powershell
.\setup_env.ps1            # creates D:\ml-env (PyTorch CUDA) and installs this repo with pip install -e .
D:\ml-env\Scripts\python -m pytest
```

Study Hub (both roadmaps in one window):

```powershell
.\tools\install_study_hub.ps1   # Start Menu shortcut + daily reminders
```

## Progress

| Day | Topic | Code | Notes |
|---|---|---|---|
| 001 | Project skeleton + environment check | [notebook](notebooks/day001_setup.ipynb) | [notes](notes/day001.md) |
| 002 | set_seed for reproducible runs | [notebook](notebooks/day002_seeds.ipynb) · [utils.py](lkit/utils.py) | [notes](notes/day002.md) |
| 003 | Standardize features | [notebook](notebooks/day003_numpy.ipynb) · [preprocessing.py](lkit/preprocessing.py) | [notes](notes/day003.md) |
| 004 | one_hot + stable softmax | [notebook](notebooks/day004_softmax.ipynb) · [functions.py](lkit/functions.py) | [notes](notes/day004.md) |
| 005 | Pandas basics on titanic | [notebook](notebooks/day005_pandas_titanic.ipynb) | [notes](notes/day005.md) |
