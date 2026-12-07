# Heart Attack Prediction System

> Applied machine learning project for heart attack risk prediction from structured clinical indicators using reproducible model benchmarking.

## Project Context

- Timeline: Jun 2023 - Jul 2023
- Association: Kafr El-Sheikh University
- Project Type: Supervised binary classification on tabular healthcare data

## Overview

This project implements an end-to-end classification pipeline to estimate heart attack risk from routine clinical attributes.
It is structured as a benchmarking workflow, not a single-model experiment, so model behavior can be compared under a shared preprocessing and evaluation contract.

- Problem: binary classification for heart attack risk (`target`).
- Data: 303 patient records, 13 predictive features from `heart.csv`.
- Objective: estimate patient risk levels from medical indicators with measurable, reproducible model performance.

Project focus:
- Data preprocessing for structured healthcare records.
- Feature preparation and scaling for model-ready inputs.
- Classification benchmarking across multiple supervised algorithms.
- Metric-based evaluation using standard classification measures.

Real-world use cases:
- Clinical decision support during outpatient cardiovascular screening.
- Telehealth intake workflows to prioritize high-risk cases.
- Population-level risk segmentation for preventive care programs.

## Architecture

System flow:

`Data Input (heart.csv) -> Preprocessing -> Train/Test Split -> Model Training -> Metric Evaluation -> Model Ranking`

Components:
- Input Layer: tabular clinical records (`heart.csv`) with numeric/categorical encoded features.
- Preprocessing Layer: deterministic split (`test_size=0.2`, `random_state=0`) and feature scaling (`StandardScaler`) for consistent comparisons.
- Modeling Layer: Logistic Regression, Naive Bayes, Linear SVM, Kernel SVM (RBF), KNN, Decision Tree, Random Forest.
- Evaluation Layer: Accuracy, Precision, Recall, and F1 Score captured per model.
- Reporting Layer: per-model notebooks plus consolidated analysis in `8 - Models Evaluation.ipynb`.

### Architecture Diagram

![Heart Attack Prediction System Workflow](assets/Heart%20Attack%20Prediction%20System%20Workflow.png)

The diagram shows the full pipeline from data input to model ranking in a single view: load data, preprocess and scale, train multiple models, evaluate metrics, and report ranked outcomes.

## Features

- Multi-model benchmarking under a standardized pipeline.
- Notebook-per-model structure for traceable experimentation.
- Unified metric tracking for fair cross-model comparison.
- Deterministic experiment setup for repeatability.
- Direct mapping to healthcare risk-assessment use cases.

## Technical Highlights

- Designed as a full ML pipeline (preprocessing -> training -> evaluation) rather than isolated model runs.
- Uses a consistent preprocessing contract to keep multi-model comparisons fair.
- Benchmarks diverse model families (linear, probabilistic, margin-based, distance-based, and tree-based).
- Evaluates performance with Accuracy, Precision, Recall, and F1 for transparent model selection.
- Demonstrates foundational applied AI engineering on structured healthcare data.

## Tech Stack

- Python
- Jupyter Notebook
- pandas
- NumPy
- scikit-learn
- Matplotlib

## Getting Started

### 1) Clone

```bash
git clone https://github.com/kershrita/Heart-Attack-Prediction-Model.git
cd Heart-Attack-Prediction-Model
```

### 2) Create and activate environment

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
```

### 3) Install dependencies

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### 4) Run notebooks in sequence

1. `1 - Logistic Regression.ipynb`
2. `2 - Naive Bayes.ipynb`
3. `3 - Linear SVM.ipynb`
4. `4 - Kernel SVM.ipynb`
5. `5 - KNN.ipynb`
6. `6 - Decision Tree.ipynb`
7. `7 - Random Forest.ipynb`
8. `8 - Models Evaluation.ipynb`

## Results

Single-split benchmark (`test_size=0.2`, `random_state=0`):

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 73.77% | 76.47% | 76.47% | 76.47% |
| Naive Bayes | 70.49% | 73.53% | 73.53% | 73.53% |
| Linear SVM | 80.33% | 84.38% | 79.41% | 81.82% |
| Kernel SVM (RBF) | 83.61% | 85.29% | 85.29% | 85.29% |
| KNN | 78.69% | 83.87% | 76.47% | 80.00% |
| Decision Tree | 77.05% | 79.41% | 79.41% | 79.41% |
| Random Forest | 81.97% | 87.10% | 79.41% | 83.08% |

Result summary:
- Best overall model in the current benchmark: Kernel SVM.
- Highest precision: Random Forest.
- Best balance for this dataset/run: Kernel SVM (highest F1 and Recall tie).

## Model Details

- Model family coverage: linear, probabilistic, kernel-based, instance-based, and ensemble trees.
- Training approach: shared train/test split with consistent scaling and metric collection.
- Evaluation method: holdout validation with model-level metric reporting.
- Selection criteria: prioritize high F1 and Recall for screening-oriented decision support.

## My Role

- Built the full machine learning workflow from data preparation to final evaluation.
- Implemented preprocessing, scaling, and supervised classification models.
- Compared model outputs and selected the best-performing approach based on evaluation metrics.

## Skills Demonstrated

- Data Preprocessing
- Data Analysis
- Feature Engineering
- Classification
- Predictive Modeling
- Machine Learning
- Artificial Intelligence (AI)
- Python
- NumPy
- pandas
- scikit-learn

## License

Released under the MIT License. See `LICENSE` for details.
