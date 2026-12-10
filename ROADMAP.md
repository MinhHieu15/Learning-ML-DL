# ML, DL and Computer Vision — 150 days, one commit every day

Goal: go from Python data tools to classic ML, neural networks from scratch, PyTorch, computer vision and
foundation models, and finish with a robot perception project. Each day you write one small piece of code in
`mlkit/` (checked by tests against scikit-learn, PyTorch or OpenCV) or one notebook, then commit.

This repo runs **in parallel with** [Linear Algebra from scratch](https://github.com/MinhHieu15/Linear-Algebra-from-scratch).
Every day: one LA day (about 45 minutes) first, then one ML day (about 60 minutes). The Study Hub app shows both.

## 1. The idea: one repo that grows every day

```
mlkit/       the library you write yourself (from scratch, tested)
tests/       pytest, results checked against sklearn / torch / cv2
notebooks/   dayXXX_<topic>.ipynb: experiments, plots, Core and Bonus tasks
notes/       dayXXX.md: theory in your own words
projects/    the 8 bigger projects (specs in projects/README.md)
tools/       Study Hub app (daily reminder for LA + ML)
```

- One day = one commit. A day can be a library function with tests, a notebook, or a project step.
- Rule: write the from-scratch version first, then compare with the library version in a test.
- Datasets and checkpoints never go into the repo. Keep them in `D:\datasets` (see `data/README.md`).

## 1b. How to study

### The daily loop
1. Open the Study Hub. Do the LA day first, then this one.
2. **Watch** what the Study column says (course videos open from the app). Watch at 1.25x, pause and type the code.
3. **Do** the notebook tasks for the day: Core first (about 45 minutes), Bonus only if you have time.
4. **Write** the notes: answer each prompt in your own words, 1–3 lines. No copying.
5. **Check** in the app: tests, notebook and notes. Then commit (the app pushes to GitHub).

### When you get stuck
Ask for the 20%, not the answer: a hint, the name of the idea, or where your reasoning goes wrong. Try again for
10 minutes before asking for more. The Fix button in the app is for the end of the day, not the start.

### Course codes used in the Study column
| Code | Course | Where |
|---|---|---|
| PB | Python for Data Science and ML Bootcamp (Portilla) | `D:\ML bootcamp` (opens locally) |
| PCV | Python for Computer Vision with OpenCV and Deep Learning (Portilla) | `D:\Introduction to computer vision` (opens locally) |
| RR | Modern Computer Vision (Rajeev Ratan). Section numbers = the Drive folder numbers | Drive (link in `tools/courses.local.json`) |
| AC | Autonomous Cars: Deep Learning and Computer Vision in Python | Drive |
| OC | AI Computer Vision Python OpenCV: 40 Real-World Projects | Drive |
| AZ | Machine Learning A-Z: reference only (Model Selection, XGBoost) | Drive |

`PB 15 › 001, 003` means: Bootcamp section 15, lectures 001 and 003. Skip every Keras lecture in RR: this
roadmap uses PyTorch.

### Videos to watch before each phase
| Days | Watch first |
|---|---|
| 1–12 | [Learn NumPy in 40 Minutes](https://www.youtube.com/watch?v=zI5ducyfyNc) · [Pandas Tutorials](https://www.youtube.com/playlist?list=PL-osiE80TeTsWmV9i9c58mdDCSskIFdDS) · [Essence of Calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) |
| 13–40 | [ML Crash Course](https://developers.google.com/machine-learning/crash-course) · [StatQuest Machine Learning](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) · *Bonus:* [CS229 (2018)](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU) |
| 41–55 | [Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) · [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) |
| 56–75 | [PyTorch tutorials](https://pytorch.org/tutorials/beginner/basics/intro.html) · [EECS 498 Deep Learning for CV](https://www.youtube.com/playlist?list=PL5-TkQAfAZFbzxjBHtzdVCWE0Zbhomg7r) |
| 76–115 | [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/) · [OpenCV-Python tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html) · [CS231n (2017)](https://www.youtube.com/playlist?list=PL3FW7Lu3i5JvHM8ljYj-zLfQRF3EO8sYv) |
| 116–135 | [Transformers](https://www.youtube.com/watch?v=wjZofJX0v4M) · [Attention](https://www.youtube.com/watch?v=eMlx5fFNoYc) · [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) |
| 136–150 | [Cyrill Stachniss](https://www.youtube.com/@CyrillStachniss) · [Dive into Deep Learning](https://d2l.ai/) |

### How the two roadmaps fit together
| ML days | LA days (same weeks) | Link between them |
|---|---|---|
| 1–12 Python data tools | 10–21 change of basis, matrices | NumPy arrays are the vectors and matrices of LA |
| 13–40 classic ML | 22–49 inverses, linear mappings, eigenvalues, filling the gaps | Normal equation (Day 15) is LA's "solve a linear system"; PCA (Day 35) uses SVD, which LA rebuilds by hand later (LA Day 54) |
| 41–51 neural nets | 50–60 LA applied to ML | A layer is a matrix multiply plus a nonlinearity |
| 52+ | LA finished | Homography (Day 88) and camera geometry (Day 137) are pure LA |

## 2. Overview

| Phase | Days | Topic | Project |
|---|---|---|---|
| 0 | 1–12 | Python data tools, statistics, calculus | — |
| 1 | 13–40 | Classic machine learning | P1: Kaggle tabular |
| 2 | 41–55 | Neural networks from scratch | P2: MLP from scratch |
| 3 | 56–75 | PyTorch and CNNs | P3: CIFAR-10 ablation |
| 4 | 76–115 | Computer vision: classic, detection, segmentation, tracking | P4: lane detection · P5: PCB defects with YOLO |
| 5 | 116–135 | Transformers and foundation models | P6: foundation model app |
| 6 | 136–150 | Robot perception and a paper | P7: robot perception · P8: paper reimplementation |

## 3. Detailed schedule

### Phase 0 — Python data tools (PB 01–13)

| Day | Study | Coding task | Commit |
|---|---|---|---|
| 1 | PB 01 › 001; PB 02 (skim) | Create the repo, `README.md`, `.gitignore`, `mlkit/__init__.py`. Notebook `day001_setup.ipynb`: print the versions of numpy, pandas, sklearn, torch, cv2; check `torch.cuda.is_available()`; time a 2048x2048 matmul on CPU and GPU. | `init: project skeleton + environment check` |
| 2 | PB 04 (Python crash course, skim the parts you know) | `set_seed(seed)` in `mlkit/utils.py`: seeds `random`, NumPy and torch. Test: two runs with the same seed give the same numbers. | `feat: set_seed for reproducible runs` |
| 3 | PB 05 › 001–004; [Learn NumPy in 40 Minutes](https://www.youtube.com/watch?v=zI5ducyfyNc) | `standardize(X)` in `mlkit/preprocessing.py` (mean 0, std 1 per column). Notebook: time a Python loop vs the vectorized version. | `feat: standardize features` |
| 4 | PB 05 › 005–008 (NumPy exercises) | `one_hot(y, k)` and a numerically stable `softmax(z)` in `mlkit/functions.py`. Test softmax with very large inputs. | `feat: one_hot + stable softmax` |
| 5 | PB 06 › 001–004; Corey Schafer Pandas 1–3 | Notebook: load Titanic (`seaborn.load_dataset`), inspect dtypes, missing values, value counts. | `notebook: pandas basics on titanic` |
| 6 | PB 06 (missing data, groupby, merge) | `train_test_split(X, y, test_size, seed, stratify)` in `mlkit/data.py`. Test: sizes and class ratios match sklearn. | `feat: train/test split with stratify` |
| 7 | PB 07 (Pandas exercises) | Redo the exercises without the solutions in a notebook. | `notebook: pandas exercises` |
| 8 | PB 08 (Matplotlib) | Notebook: line, scatter, hist, subplots; save a figure. Write `plot_history(history)` in `mlkit/plots.py` (train/val curves), used from Day 60. | `feat: plot_history helper` |
| 9 | PB 09 (Seaborn); PB 10 (skim) | Notebook: EDA on penguins: pairplot, boxplot, heatmap of correlations. | `notebook: seaborn EDA` |
| 10 | PB 13 (data capstone) | Do the 911 calls capstone in a notebook. | `notebook: 911 calls capstone` |
| 11 | [StatQuest Machine Learning](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) (mean, variance, normal distribution) | `zscore(x)` and `pearson_r(x, y)` in `mlkit/stats.py`. Test against SciPy. | `feat: z-score and Pearson correlation` |
| 12 | [Essence of Calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) ch. 1–4 | `numerical_grad(f, x, eps)` (central difference) in `mlkit/grad.py`. Test on functions whose gradient you know. | `feat: numerical gradient` |

### Phase 1 — Classic machine learning (PB 14–22)

| Day | Study | Coding task | Commit |
|---|---|---|---|
| 13 | PB 14; [ML Crash Course](https://developers.google.com/machine-learning/crash-course) (framing, linear regression) | `notes/day013.md`: supervised vs unsupervised, train/val/test. `mse_loss` and `mse_grad` in `mlkit/losses.py`; check the gradient with Day 12's `numerical_grad`. | `feat: MSE loss and gradient` |
| 14 | PB 15 › 001 | `LinearRegressionGD` in `mlkit/linear.py` (fit, predict, loss history). Test: coefficients close to sklearn `LinearRegression`. | `feat: linear regression with gradient descent` |
| 15 | PB 15 › 003, 004 | `fit_normal_equation(X, y)` with `np.linalg.solve` (your LA repo does the same by hand). Notebook: GD vs closed form, time and result. | `feat: closed-form linear regression` |
| 16 | PB 15 (project) | Notebook: the Ecommerce project with sklearn, residual plot, interpret coefficients. | `notebook: linear regression project` |
| 17 | PB 16 (bias-variance) | `polynomial_features(x, degree)`. Notebook: train vs validation error as degree grows. | `feat: polynomial features + overfitting demo` |
| 18 | PB 16 (cross-validation) | `kfold_indices(n, k, shuffle, seed)` in `mlkit/data.py`. Test against sklearn `KFold`. | `feat: k-fold indices` |
| 19 | StatQuest: Ridge, Lasso | `ridge_fit(X, y, alpha)` (closed form). Test against sklearn `Ridge`. Notebook: coefficient paths for Ridge and Lasso. | `feat: ridge regression` |
| 20 | PB 17 › theory; StatQuest: logistic regression | `sigmoid` and a stable `binary_cross_entropy(y, p)` in `mlkit/functions.py` and `mlkit/losses.py`. | `feat: sigmoid + binary cross-entropy` |
| 21 | PB 17 (Python) | `LogisticRegressionGD` in `mlkit/linear.py`. Test: accuracy on breast cancer within 2% of sklearn. | `feat: logistic regression with gradient descent` |
| 22 | StatQuest: confusion matrix, sensitivity and specificity | `confusion_matrix` and `precision_recall_f1` in `mlkit/metrics.py`. Test against sklearn. | `feat: classification metrics` |
| 23 | StatQuest: ROC and AUC | `roc_curve(y, scores)` and `auc(x, y)` (trapezoid rule). Test against sklearn. | `feat: ROC curve and AUC` |
| 24 | PB 18 | `KNNClassifier` in `mlkit/neighbors.py` with vectorized distances (no Python loop over pairs). | `feat: k-nearest neighbors` |
| 25 | PB 18 (project) | Notebook: choose k with your own `kfold_indices`; plot error vs k. | `notebook: choosing k with cross-validation` |
| 26 | PB 19 › theory; StatQuest: decision trees | `gini`, `entropy` and `best_split(x, y)` for one feature in `mlkit/tree.py`. | `feat: gini, entropy, best split` |
| 27 | PB 19 | `DecisionTreeClassifier(max_depth)` (recursive). Test: same accuracy as sklearn on iris with the same depth. | `feat: decision tree classifier` |
| 28 | PB 19 (random forests); StatQuest: random forests | `RandomForestClassifier` that bags your own trees. Notebook: 1 tree vs 50 trees. | `feat: random forest from own trees` |
| 29 | StatQuest: gradient boost; AZ (XGBoost, reference) | Notebook: random forest vs `HistGradientBoostingClassifier` on the same split. | `notebook: boosting vs random forest` |
| 30 | PB 20 | Notebook: SVC linear vs RBF; grid of C and gamma; plot decision boundaries on `make_moons`. | `notebook: SVM kernels` |
| 31 | [scikit-learn getting started](https://scikit-learn.org/stable/getting_started.html) (pipelines) | `build_titanic_pipeline()` in `mlkit/pipelines.py` with `ColumnTransformer`. Test: CV accuracy above 0.75. | `feat: preprocessing pipeline for titanic` |
| 32 | AZ (Model Selection, reference) | Notebook: show data leakage (scaling before the split) and fix it with a pipeline. | `notebook: data leakage demo` |
| 33 | AZ (Model Selection) | Notebook: `GridSearchCV` vs `RandomizedSearchCV` on the same model and budget. | `notebook: hyperparameter search` |
| 34 | PB 21 | `KMeans(k, init="k-means++")` in `mlkit/cluster.py`. Test: inertia close to sklearn. | `feat: k-means clustering` |
| 35 | PB 22 | `pca_fit_transform(X, k)` via SVD in `mlkit/decomposition.py`. Test against sklearn `PCA` (up to sign). | `feat: PCA via SVD` |
| 36 | PB 22 (project) | Notebook: PCA on `load_digits`: 2D plot, explained variance, reconstruction. | `notebook: PCA on digits` |
| 37 | [Kaggle Titanic](https://www.kaggle.com/competitions/titanic) or [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) | **P1 day 1** (`projects/p1_tabular/`): EDA and the validation plan. | `project: p1 EDA` |
| 38 | — | **P1 day 2**: baseline + cross-validation score. | `project: p1 baseline` |
| 39 | — | **P1 day 3**: feature engineering + boosting + tuning. | `project: p1 boosting and tuning` |
| 40 | — | **P1 day 4**: submit; write `projects/p1_tabular/README.md` (what worked, what didn't, the score). | `project: p1 report` |

### Phase 2 — Neural networks from scratch

| Day | Study | Coding task | Commit |
|---|---|---|---|
| 41 | [Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) ch. 1–2 | `relu` and `relu_grad` in `mlkit/functions.py`. Notes: what a neuron and a layer compute. | `feat: relu and its gradient` |
| 42 | Neural Networks ch. 3–4 | Notebook: backprop by hand for a 2-2-1 network; check with `numerical_grad`. | `notebook: backprop by hand` |
| 43 | [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) (micrograd, first half) | `Value` in `mlkit/autograd.py`: add, mul, `backward`. | `feat: scalar autograd (add, mul)` |
| 44 | micrograd (second half) | `Value`: tanh, pow, neg, sub, div, exp. Test the gradients with `numerical_grad`. | `feat: more autograd ops` |
| 45 | micrograd (end) | `Neuron`, `Layer`, `MLP` on top of `Value`; train on `make_moons`. | `feat: tiny MLP on scalar autograd` |
| 46 | [CS231n (2017)](https://www.youtube.com/playlist?list=PL3FW7Lu3i5JvHM8ljYj-zLfQRF3EO8sYv) lecture 3 | `softmax_cross_entropy(logits, y)` returning loss and gradient in `mlkit/losses.py`. | `feat: softmax cross-entropy with gradient` |
| 47 | CS231n lecture 4 | `mlkit/mlp_numpy.py`: `init_params` and `forward` for a 2-layer MLP (keep a cache for backward). | `feat: numpy MLP forward` |
| 48 | CS231n lecture 4 | `backward`; a gradient check test against `numerical_grad`. | `feat: numpy MLP backward + gradient check` |
| 49 | — | `train` with mini-batch SGD; reach at least 95% test accuracy on `load_digits`. | `feat: train numpy MLP on digits` |
| 50 | CS231n lecture 7 (optimizers) | `sgd_momentum_step` and `adam_step` in `mlkit/optim.py`. Notebook: compare the loss curves. | `feat: momentum and Adam` |
| 51 | CS231n lecture 6 (initialization) | `xavier_init` and `he_init`. Notebook: activation histograms per layer for each init. | `feat: Xavier and He init` |
| 52 | CS231n lecture 7 (regularization) | `dropout_forward` and `dropout_backward` (inverted dropout). | `feat: dropout` |
| 53 | Zero to Hero: makemore part 1 | Notebook: bigram character model on a list of names. | `notebook: bigram language model` |
| 54 | Zero to Hero: makemore part 2 | Notebook: the MLP character model; plot loss vs learning rate. | `notebook: char-level MLP` |
| 55 | — | **P2** (`projects/p2_mlp_scratch/README.md`): loss curves, learning-rate and init ablation, what you learned. | `project: p2 MLP from scratch report` |

### Phase 3 — PyTorch and CNNs (RR 17–27)

| Day | Study | Coding task | Commit |
|---|---|---|---|
| 56 | [PyTorch tutorials](https://pytorch.org/tutorials/beginner/basics/intro.html) (tensors); RR 18 › 001 | `get_device()` in `mlkit/torch_utils.py`. Notebook: tensor exercises, CPU vs GPU. | `feat: device helper + tensor basics` |
| 57 | PyTorch tutorials (autograd) | Test: your `Value` gradients equal `torch.autograd` on 3 expressions. | `test: autograd matches torch` |
| 58 | RR 18 › 002–004 | `ArrayDataset` (a `torch.utils.data.Dataset` over NumPy arrays). | `feat: simple Dataset class` |
| 59 | RR 18 › 005–007 | `train_one_epoch(model, loader, loss_fn, optimizer, device)`. | `feat: train_one_epoch` |
| 60 | RR 18 › 008, 009 | `evaluate` and `fit` (returns a history; plot it with `plot_history`). | `feat: evaluate + fit loop` |
| 61 | PyTorch tutorials (FashionMNIST) | Notebook: logistic regression vs MLP on FashionMNIST with your `fit`. | `notebook: fashion-mnist MLP` |
| 62 | RR 17 › 001–011 | `conv_out_size(h, k, s, p, d)` in `mlkit/cnn.py`; test against a real `nn.Conv2d`. | `feat: conv output size` |
| 63 | RR 17 › 012–022 | `SmallCNN` (2 conv blocks + head). Test the output shape and that one step lowers the loss. | `feat: small CNN` |
| 64 | RR 20 (PyTorch lectures only) | Notebook: confusion matrix and a grid of misclassified FashionMNIST images. | `notebook: evaluating a CNN` |
| 65 | RR 21 (PyTorch lectures only) | Notebook: no regularization vs augmentation + dropout + BatchNorm. | `notebook: regularization experiments` |
| 66 | [EECS 498 Deep Learning for CV](https://www.youtube.com/playlist?list=PL5-TkQAfAZFbzxjBHtzdVCWE0Zbhomg7r) lecture 11 | `save_checkpoint` and `load_checkpoint`; a learning-rate scheduler in `fit`. | `feat: checkpoints + LR schedule` |
| 67 | — | Notebook: mixed precision (`torch.autocast`) on the 4 GB GPU: speed and memory. | `notebook: mixed precision on 4GB GPU` |
| 68 | RR 24 (Lightning, skim) | Log to TensorBoard from `fit` (optional `writer` argument). | `feat: tensorboard logging` |
| 69 | RR 19 (history and evolution of CNNs) | Notes: LeNet, AlexNet, VGG, Inception: what each one changed. | `notes: CNN architectures` |
| 70 | RR 19 (ResNets); [ResNet paper](https://arxiv.org/abs/1512.03385) (pass 1) | `BasicBlock` with the skip connection. | `feat: ResNet basic block` |
| 71 | — | `resnet_small()` for CIFAR-10; train for a few epochs. | `feat: small ResNet for CIFAR-10` |
| 72 | RR 24 (transfer learning, PyTorch lectures) | Notebook: fine-tune `resnet18` (frozen vs unfrozen) on a small dataset. | `notebook: transfer learning` |
| 73 | RR 22 (Grad-CAM); [Grad-CAM paper](https://arxiv.org/abs/1610.02391) | `grad_cam(model, layer, x, class_idx)` in `mlkit/explain.py`. | `feat: Grad-CAM` |
| 74 | — | **P3 day 1** (`projects/p3_cifar_ablation/`): run the ablation (augmentation, BN, depth). | `project: p3 runs` |
| 75 | — | **P3 day 2**: table of results + plots + conclusions. | `project: p3 report` |

### Phase 4 — Computer vision (PCV, AC, RR 30–51)

| Day | Study | Coding task | Commit |
|---|---|---|---|
| 76 | PCV 02 | `load_rgb(path)` and `to_gray(img)` in `mlkit/vision.py`. Notes: BGR vs RGB, uint8 vs float. | `feat: image loading helpers` |
| 77 | PCV 03 | Notebook: drawing, resizing, color spaces with OpenCV. | `notebook: opencv basics` |
| 78 | PCV 04 › 001–004 | `alpha_blend(a, b, alpha, mask=None)`. Test against `cv2.addWeighted`. | `feat: alpha blending` |
| 79 | PCV 04 › 005–007 | `correlate2d(img, kernel)` from scratch. Test against `cv2.filter2D` (border reflect 101). | `feat: 2D correlation from scratch` |
| 80 | PCV 04 › 008, 009 | `sobel_magnitude(img)`. Notebook: morphology on a noisy mask. | `feat: Sobel edges` |
| 81 | PCV 04 › 010–012 | `equalize_hist(img)`. Test against `cv2.equalizeHist`. | `feat: histogram equalization` |
| 82 | [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/) (edge detection) | Notebook: Canny step by step; effect of the two thresholds. | `notebook: canny edge detection` |
| 83 | AC 05 (Hough transform) | Notebook: Hough lines on road images. | `notebook: hough lines` |
| 84 | AC 04 (lane lines in gray and color) | **P4 day 1** (`projects/p4_lane_detection/`): color mask + ROI. | `project: p4 color mask and ROI` |
| 85 | AC 05 (project solution) | **P4 day 2**: Hough + line averaging on images. | `project: p4 hough lanes` |
| 86 | — | **P4 day 3**: run on a video; write the report (where the classic method fails). | `project: p4 video + report` |
| 87 | [OpenCV-Python tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html) (camera calibration) | Notebook: calibrate from chessboard images; undistort. | `notebook: camera calibration` |
| 88 | AC 05 (perspective transform) | `homography_dlt(src, dst)` with SVD (from your LA repo). Test against `cv2.findHomography`. | `feat: homography with DLT` |
| 89 | PCV 06 | Notebook: template matching and corner detection. | `notebook: template matching and corners` |
| 90 | OpenCV tutorials (ORB, feature matching) | Notebook: ORB + matching + a two-image panorama. | `notebook: ORB matching and stitching` |
| 91 | PCV 07 | Notebook: optical flow and MeanShift tracking. | `notebook: optical flow tracking` |
| 92 | RR 30 › 001–003 | `iou(box_a, box_b)` and a vectorized `box_iou` in `mlkit/detection.py`. | `feat: IoU` |
| 93 | RR 30 › 004, 005 | `nms(boxes, scores, iou_thr)`. Test against `torchvision.ops.nms`. | `feat: non-maximum suppression` |
| 94 | RR 30 › 004 (mAP) | `average_precision(recall, precision)` (all-point interpolation). | `feat: average precision` |
| 95 | RR 30 › 006, 007; [YOLO paper](https://arxiv.org/abs/1506.02640) (pass 1) | Notes: R-CNN, Fast, Faster R-CNN, SSD, YOLO in one table. | `notes: detector families` |
| 96 | RR 31 (YOLOv8); [Ultralytics docs](https://docs.ultralytics.com/) | Notebook: YOLO prediction on your images; read the result objects. | `notebook: YOLO inference` |
| 97 | RR 61 (annotation strategies); [Roboflow Universe](https://universe.roboflow.com/) | Notes: labeling rules. Pick the PCB defect dataset for P5. | `notes: annotation strategy` |
| 98 | — | **P5 day 1** (`projects/p5_pcb_yolo/`): dataset in YOLO format, a check script that draws the labels. | `project: p5 dataset` |
| 99 | — | **P5 day 2**: train a small YOLO (fits in 4 GB). | `project: p5 first training` |
| 100 | — | **P5 day 3**: evaluate mAP with Ultralytics and with your `average_precision`. | `project: p5 evaluation` |
| 101 | — | **P5 day 4**: error analysis: grid of false positives and misses. | `project: p5 error analysis` |
| 102 | — | **P5 day 5**: improve one thing (image size, augmentation, more data) and compare. | `project: p5 improvement` |
| 103 | — | **P5 day 6**: export to ONNX, measure speed, write the report. | `project: p5 report` |
| 104 | RR 44 › 001 | `dice(pred, target)` and `mean_iou(pred, target, n_classes)` in `mlkit/segmentation.py`. | `feat: Dice and mean IoU` |
| 105 | [U-Net paper](https://arxiv.org/abs/1505.04597) (pass 1) | `UNetSmall` (2 down, 2 up). Test the output shape. | `feat: small U-Net` |
| 106 | — | Notebook: train `UNetSmall` on Oxford-IIIT Pet masks (small images). | `notebook: training U-Net` |
| 107 | RR 44 (PyTorch DeepLabV3, Detectron2 Mask R-CNN) | Notebook: torchvision DeepLabV3 and Mask R-CNN inference. | `notebook: pretrained segmentation` |
| 108 | RR 47; [SORT paper](https://arxiv.org/abs/1602.00763) | `KalmanBoxTracker` (constant velocity) in `mlkit/tracking.py`. | `feat: Kalman filter for boxes` |
| 109 | — | `associate(detections, tracks, iou_thr)` with `scipy.optimize.linear_sum_assignment`. | `feat: detection-track association` |
| 110 | — | `Sort` tracker class; run it on a video with YOLO detections. | `feat: SORT tracker` |
| 111 | RR 46 | Notebook: pose estimation with a YOLO pose model. | `notebook: pose estimation` |
| 112 | RR 51 | Notebook: monocular depth with a pretrained model from `transformers`. | `notebook: depth estimation` |
| 113 | OC (pick one MediaPipe project) | Weekend mini-project: hand gesture control (`pip install mediapipe` first). | `project: hand gesture mini-project` |
| 114 | [Gradio quickstart](https://www.gradio.app/guides/quickstart); RR 65 | `app.py` in P5: a Gradio demo of your PCB detector. | `feat: gradio demo for P5` |
| 115 | — | Review: reread notes 76–114, rewrite the 3 weakest ones. | `notes: phase 4 review` |

### Phase 5 — Transformers and foundation models (RR 11–13, 45, 49)

| Day | Study | Coding task | Commit |
|---|---|---|---|
| 116 | [Transformers](https://www.youtube.com/watch?v=wjZofJX0v4M) · [Attention](https://www.youtube.com/watch?v=eMlx5fFNoYc) | Notes: queries, keys, values, in your own words with a small example. | `notes: attention` |
| 117 | [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) (first half) | `scaled_dot_product_attention(q, k, v, mask)` in `mlkit/attention.py`. Test against `F.scaled_dot_product_attention`. | `feat: scaled dot-product attention` |
| 118 | Let's build GPT (second half) | `MultiHeadAttention`. | `feat: multi-head attention` |
| 119 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (pass 1) | `TransformerBlock` (pre-norm, MLP, residuals). | `feat: transformer block` |
| 120 | RR 49; [ViT paper](https://arxiv.org/abs/2010.11929) (pass 1) | `PatchEmbed` (conv with stride = patch size). | `feat: patch embedding` |
| 121 | — | `TinyViT` (CLS token, positional embedding, blocks, head). Train briefly on CIFAR-10. | `feat: tiny ViT` |
| 122 | — | Notebook: TinyViT vs `resnet_small` with the same budget. Why does ViT need more data? | `notebook: ViT vs CNN` |
| 123 | [ConvNeXt paper](https://arxiv.org/abs/2201.03545) (pass 1) | Notebook: fine-tune a pretrained `timm` model on a small dataset. | `notebook: fine-tuning with timm` |
| 124 | RR 13 (MetaCLIP); [CLIP paper](https://arxiv.org/abs/2103.00020) (pass 1) | `clip_zero_shot(images, labels)` with `transformers` in `mlkit/foundation.py`. | `feat: CLIP zero-shot classification` |
| 125 | — | `top_k_similar(query, gallery, k)` with cosine similarity (your LA Day 8 function). Notebook: image search with CLIP. | `feat: embedding search` |
| 126 | [DINOv2 paper](https://arxiv.org/abs/2304.07193) (pass 1) | Notebook: DINOv2 features + your `KNNClassifier`. | `notebook: DINOv2 features + kNN` |
| 127 | RR 45; [SAM paper](https://arxiv.org/abs/2304.02643) (pass 1) | Notebook: SAM with point and box prompts. | `notebook: segment anything` |
| 128 | RR 12 (DINO-GPT4V) | Notebook: open-vocabulary detection (OWL-ViT or Grounding DINO in `transformers`). | `notebook: open-vocabulary detection` |
| 129 | — | Notes: when to fine-tune, when to use zero-shot, when to use embeddings + a small classifier. | `notes: choosing a foundation model approach` |
| 130 | — | **P6 day 1** (`projects/p6_foundation/`): pick the app (e.g. auto-label PCB images with an open-vocabulary detector + SAM). | `project: p6 plan` |
| 131 | — | **P6 day 2**: first working pipeline on 10 images. | `project: p6 first pipeline` |
| 132 | — | **P6 day 3**: measure quality against your P5 labels. | `project: p6 evaluation` |
| 133 | — | **P6 day 4**: improve the weakest step. | `project: p6 improvement` |
| 134 | — | **P6 day 5**: Gradio demo. | `project: p6 demo` |
| 135 | — | **P6 day 6**: report. | `project: p6 report` |

### Phase 6 — Robot perception and a paper

| Day | Study | Coding task | Commit |
|---|---|---|---|
| 136 | [Cyrill Stachniss](https://www.youtube.com/@CyrillStachniss) (camera model) | Notes: pinhole camera, intrinsics K, extrinsics. | `notes: camera model` |
| 137 | Cyrill Stachniss (projection) | `project_points(X, K, R, t)` and `pixel_to_camera(u, v, depth, K)` in `mlkit/geometry.py`. | `feat: camera projection` |
| 138 | — | Notebook: 3D position of a detected object from a depth map + K. | `notebook: object 3D position` |
| 139 | — | **P7 day 1** (`projects/p7_robot_perception/`): design: camera → detector → tracker → 3D position → output. | `project: p7 design` |
| 140 | — | **P7 day 2**: the detector node (ROS 2 on the Raspberry Pi 5 project, or a plain Python loop first). | `project: p7 detector node` |
| 141 | — | **P7 day 3**: the tracker node with your `Sort`. | `project: p7 tracker node` |
| 142 | — | **P7 day 4**: 3D position + visualization. | `project: p7 3D position` |
| 143 | — | **P7 day 5**: measure FPS and latency; find the bottleneck. | `project: p7 profiling` |
| 144 | — | **P7 day 6**: speed it up (smaller model, ONNX, lower resolution). | `project: p7 speedup` |
| 145 | — | **P7 day 7**: test on a recorded run; write failure cases. | `project: p7 field test` |
| 146 | — | **P7 day 8**: report + video. | `project: p7 report` |
| 147 | Pick a paper from `PAPERS.md` | **P8 day 1** (`projects/p8_paper/`): read it 3 passes; list the parts to rebuild. | `project: p8 paper notes` |
| 148 | — | **P8 day 2**: rebuild the core idea. | `project: p8 core implementation` |
| 149 | — | **P8 day 3**: one experiment that reproduces a claim. | `project: p8 experiment` |
| 150 | — | **P8 day 4**: report; update README with the whole journey. | `project: p8 report + final README` |

## 4. When you fall behind
- Never skip the commit: a WIP commit still keeps the streak.
- Behind by more than a week: drop the Bonus tasks and the Study items marked *(skim)*, not the Coding task.
- LA is shorter (60 days) and comes first. When LA is done, do 1.5 ML days per day until you catch up.

## 5. End-of-roadmap checklist
- [ ] `mlkit/` has tested from-scratch versions of: linear and logistic regression, kNN, decision tree, random
      forest, k-means, PCA, an MLP with backprop, autograd, attention, IoU, NMS, AP, Dice, mIoU, SORT.
- [ ] 8 projects, each with a README that a stranger can follow.
- [ ] You can explain each Coding task in 2 minutes without notes.
