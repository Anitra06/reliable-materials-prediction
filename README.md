# Reliable Materials Property Prediction

**Experimental Bandgap Prediction Using CrabNet with Uncertainty Calibration and Out-of-Distribution Detection**

## Overview

Reliable Materials Property Prediction is a machine learning research project focused on predicting the experimental bandgap of materials from their chemical compositions.

The project uses the **Compositionally-Restricted Attention-Based Network (CrabNet)** as its primary deep learning baseline. It aims to improve the reliability of materials property predictions through uncertainty calibration, out-of-distribution (OOD) detection, and comparative evaluation against other machine learning models.

The ultimate goal is to develop a reliable and accessible framework that can assist materials researchers in screening candidate materials.

## Objectives

- Reproduce the original CrabNet implementation for experimental bandgap prediction.
- Evaluate the model using predefined five-fold cross-validation splits.
- Compare CrabNet with Random Forest, XGBoost, MODNet, and Roost.
- Implement uncertainty calibration to estimate reliable prediction intervals.
- Develop OOD detection to identify unfamiliar material compositions.
- Build a Streamlit application for interactive bandgap prediction and reliability assessment.

## Model

CrabNet is a Transformer-based neural network that predicts material properties using chemical composition information without requiring crystal structure data.

**Baseline configuration:**
- Model: Original CrabNet architecture
- Elemental embeddings: Mat2Vec
- Transformer dimension: 512
- Encoder layers: 3
- Attention heads: 4
- Random seed: 42
- Maximum epochs: 300
- Batch size: 256
- Evaluation: Five-fold cross-validation

A compatibility adaptation was applied to the original SWA optimizer implementation to support the project's PyTorch version. The original CrabNet architecture was retained.

## Dataset

The project uses the experimental bandgap dataset (`expt_gap`) from the Matbench benchmark.

- Input: Chemical formula
- Target: Experimental bandgap
- Prediction unit: eV
- Data format: CSV
- Features: Preprocessed elemental composition data and Mat2Vec embeddings
- Evaluation: Predefined five-fold train, validation, and test splits

The existing prepared dataset splits are retained for reproducibility.

## Baseline Results

The original CrabNet baseline has completed training across all five folds.

| Fold | Validation MAE (eV) | Test MAE (eV) |
|---|---:|---:|
| 0 | 0.382 | 0.375 |
| 1 | 0.334 | 0.427 |
| 2 | 0.310 | 0.427 |
| 3 | 0.368 | 0.392 |
| 4 | 0.418 | 0.411 |
| **Average test MAE** | — | **0.4063** |

These are the current baseline results from the project's five-fold experiment. Additional evaluation metrics and comparisons will be documented as they are completed.

## Project Workflow

1. **Baseline reproduction:** Train and evaluate the original CrabNet implementation.
2. **Model comparison:** Evaluate Random Forest, XGBoost, MODNet, and Roost using a consistent evaluation protocol.
3. **Reliability enhancement:** Implement uncertainty calibration and OOD detection.
4. **Application development:** Build an interactive Streamlit application for reliable experimental bandgap prediction.

## Planned Reliability Features

### Uncertainty Calibration
Use conformal prediction or another suitable calibration method to estimate prediction intervals and evaluate their coverage and width.

### Out-of-Distribution Detection
Identify chemical compositions that differ from the training distribution and provide warnings when predictions may be less reliable.

### Ensemble Prediction
Explore combining predictions from multiple models or training runs to assess whether ensemble disagreement improves reliability.

## Technology Stack

- Python
- PyTorch
- CrabNet
- NumPy
- Pandas
- Scikit-learn
- Mat2Vec
- Streamlit (planned application)

## Repository Structure

```text
reliable-materials-prediction/
│
├── data/
│   ├── element_properties/
│   ├── expt_gap/
│   └── matbench_cv/
│
├── experiments/
│   └── matbench_crabnet.py
│
├── models/
│   └── trained_models/
│
├── publication_predictions/
│
├── results/
│   └── original_crabnet_training_log.txt
│
├── src/
│   ├── crabnet/
│   └── utils/
│
├── README.md
└── LICENSE
```

Additional directories for model comparison, uncertainty calibration, OOD detection, and the Streamlit application will be added as those components are implemented.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/reliable-materials-prediction.git
cd reliable-materials-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Install the dependencies specified in the project's requirements file once it is added:

```bash
pip install -r requirements.txt
```

Use a PyTorch installation compatible with your system's CUDA configuration if GPU acceleration is required.

### 4. Configure the source path

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
```

### 5. Run the baseline experiment

```powershell
python -u ".\experiments\matbench_crabnet.py"
```

## Research Reference

The project builds upon the original CrabNet research:

Wang, A. Y.-T., Kauwe, S. K., Murdock, R. J., & Sparks, T. D. (2021).

*Compositionally restricted attention-based network for materials property predictions.*

npj Computational Materials, 7, Article 77.

https://doi.org/10.1038/s41524-021-00545-1

Original implementation: https://github.com/anthony-wang/CrabNet

Please cite the original CrabNet publication when using or building upon its implementation.

## Project Status

- [x] Original CrabNet baseline setup
- [x] Experimental bandgap dataset integration
- [x] Five-fold baseline training
- [x] Model checkpoints and prediction files generated
- [ ] Additional baseline metrics: RMSE and R²
- [ ] Random Forest and XGBoost comparison
- [ ] MODNet and Roost comparison
- [ ] Uncertainty calibration
- [ ] OOD detection
- [ ] Ensemble experiments
- [ ] Streamlit application

## Disclaimer

This project is intended for academic research and experimentation. Predicted bandgap values should not replace experimental validation or expert materials characterization.
