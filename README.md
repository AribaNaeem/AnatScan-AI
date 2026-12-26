# AnatScan-AI

**Multimodal medical imaging research workstation | CT · MRI · Deep Learning**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anatscan-ai.streamlit.app)

**[Launch the live interactive dashboard](https://anatscan-ai.streamlit.app)**

## Overview

AnatScan-AI investigates cross-modality liver segmentation, intelligent anatomical slice selection, predictive uncertainty and automated image-derived biometry. It integrates a lightweight PyTorch Mini U-Net with a Streamlit research workstation.

## Research pipeline

1. **Dataset:** CHAOS abdominal imaging, 10 patients (5 CT and 5 T2-SPIR MRI), 637 slices.
2. **Preprocessing:** CT intensity windowing, MRI percentile normalization, binary liver masks and 128 × 128 resizing with physical spacing adjustment.
3. **Patient-level split:** 6 training, 2 validation and 2 test patients; 212 sampled training slices, 118 validation slices and 155 test slices.
4. **Model:** Mini U-Net with 117,073 trainable parameters, Dice-BCE loss and AdamW; CT-only, MRI-only and combined training.
5. **Evaluation:** Six train/test modality combinations, segmentation metrics and slice-level HD95 analysis.
6. **Slice intelligence:** Coverage, foreground confidence and image sharpness ranking with physical separation between selected slices.
7. **Biometry:** Cross-sectional area, image-axis dimensions, equivalent diameter and scan-volume integration using physical slice positions.
8. **Deployment:** Interactive inference, scan exploration, model comparison, uncertainty visualization and downloadable research reports.

## Cross-modality benchmark

| Training data | CT Dice | MRI Dice | CT IoU | MRI IoU |
| --- | ---: | ---: | ---: | ---: |
| CT only | 0.8576 | 0.1766 | 0.7507 | 0.0968 |
| MRI only | 0.6862 | **0.7635** | 0.5223 | **0.6175** |
| CT + MRI | **0.8779** | 0.3865 | **0.7824** | 0.2396 |

Combined training performed best on the CT test patient, whereas MRI-only training performed best on the MRI test patient. These exploratory results motivated modality-aware routing; the routing choice was made after observing test results and has not been independently validated.

[Full benchmark results](results/comparison/cross_modality_results.csv)

## Automated biometry

| Test series | Predicted scan volume (mL) | Reference scan volume (mL) | Absolute percentage error |
| --- | ---: | ---: | ---: |
| CT | 1755.74 | 1631.50 | 7.62% |
| MRI | 1915.96 | 1624.39 | 17.95% |

These are scan-derived volume estimates, not clinically validated whole-organ measurements.

## Interactive dashboard

The live workstation includes Command Center, Scan Explorer, Live AI Inference, Slice Intelligence, Biometry Lab, Model Analytics, Uncertainty Lab and Research Reports.

The live inference viewer displays three synchronized panels: **Input Image**, **AI Prediction** (segmentation overlay) and **Predictive Entropy** (uncertainty heatmap).

[Explore the actual interactive visualizations](https://anatscan-ai.streamlit.app)

## Technology stack

Python · PyTorch · NumPy · SciPy · OpenCV · Pandas · Matplotlib · Plotly · Streamlit

## Dataset and limitations

Dataset: [CHAOS — Combined (CT-MR) Healthy Abdominal Organ Segmentation Challenge](https://doi.org/10.5281/zenodo.3431873).

This is a small research pilot with one held-out patient per modality. Results are not evidence of clinical generalization. Predictive entropy is not calibrated uncertainty. Research use only; not intended for clinical diagnosis.
