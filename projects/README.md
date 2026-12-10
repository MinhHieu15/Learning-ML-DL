# Projects

Each project lives in its own folder (`projects/p1_tabular/`, ...) with a README in this order:
problem → data → method → **results in numbers** (table + plot) → what went wrong and what I learned → how to run it.

| # | Project | Days | What to show |
|---|---|---|---|
| P1 | Kaggle tabular (Titanic or House Prices): EDA, CV, boosting | 37–40 | Public notebook + leaderboard score |
| P2 | MLP from scratch in NumPy on digits | 55 | ≥ 95% accuracy, learning-rate and init ablation |
| P3 | CIFAR-10 CNN ablation (augmentation, BatchNorm, depth) | 74–75 | Ablation table, TensorBoard curves |
| P4 | Lane detection, classic CV (color mask, ROI, Hough) | 84–86 | Video + where the classic method fails |
| P5 | PCB defect detection with YOLO | 98–103, 114 | mAP on a test set, error analysis, Gradio demo |
| P6 | Foundation model app (e.g. auto-labeling with open-vocabulary detection + SAM) | 130–135 | Quality vs P5 labels, demo |
| P7 | Robot perception: detector → SORT tracker → 3D position (ROS 2 on Raspberry Pi 5) | 139–146 | Video, FPS and latency |
| P8 | Reimplement one paper from `PAPERS.md` | 147–150 | One reproduced claim, compared with the paper |

**Weekend ideas:** count parts on a conveyor with contours · control a robot with hand gestures (MediaPipe) ·
read Vietnamese motorbike plates (YOLO + OCR) · measure object size with a calibrated camera.
