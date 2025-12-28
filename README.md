# Explainable Cardiac Arrhythmia Prediction Pipeline

This project implements a comprehensive pipeline for predicting cardiac arrhythmias using Heart Rate Variability (HRV) and ECG features with explainable AI (XAI).

## Project Overview

The pipeline combines multiple approaches to achieve accurate and interpretable cardiac arrhythmia prediction:

- **Data Handling**: Loading and preprocessing of CPSC 2018 and PTB-XL datasets
- **RR-Interval Detection**: Using NeuroKit2 for R-peak detection
- **Feature Engineering**: Handcrafted HRV features, morphology features, and deep learning features
- **Classification**: Hybrid XGBoost classifier with low-latency inference
- **Explainability**: SHAP-based explanations linking decisions to physiological markers
- **Evaluation**: Comprehensive metrics including F1-score, calibration curves, and runtime analysis

## Architecture

The pipeline consists of the following modules:

### Data Layer (`src/data/`)
- `loader.py`: Handles loading and preprocessing of cardiac arrhythmia datasets (CPSC 2018, PTB-XL)

### Feature Engineering (`src/features/`)
- `rr_interval_detector.py`: RR-interval detection using NeuroKit2
- `hrv_features.py`: Time-domain, frequency-domain, and nonlinear HRV feature extraction
- `morphology_features.py`: QRS and QT metric extraction

### Models (`src/models/`)
- `cnn_gru.py`: Compact CNN-GRU model for extracting class probabilities from RR sequences
- `xgboost_classifier.py`: Hybrid XGBoost classifier with concatenated features

### Explainability (`src/explainability/`)
- `shap_explainer.py`: SHAP-based explanations with per-patient waterfall plots

### Utilities (`src/utils/`)
- `augmentation.py`: SMOTE and physiological noise augmentation
- `evaluation.py`: Evaluation metrics (F1-score, calibration, runtime)

### Visualization (`src/visualization/`)
- `plots.py`: Matplotlib/Seaborn visualizations

## Key Features

### 1. Comprehensive Feature Extraction
- **Time-domain HRV**: SDNN, RMSSD, pNN20, pNN50
- **Frequency-domain HRV**: VLF, LF, HF, LF/HF ratio
- **Nonlinear HRV**: Sample Entropy, SD1/SD2, DFA coefficients
- **Morphology**: QRS duration, QT interval, P/T wave features

### 2. Hybrid Architecture
- Combines traditional handcrafted features with deep learning probabilities
- CNN-GRU model for sequence processing
- XGBoost classifier optimized for low-latency inference (<50ms)

### 3. Explainable AI
- SHAP explanations linking predictions to physiological markers
- Per-patient waterfall plots
- Physiological interpretation of feature importance

### 4. Robust Evaluation
- F1-score computation for rare arrhythmias (PVC, AF)
- Calibration curve analysis
- CPU runtime measurement
- Cross-validation on multiple datasets

## Requirements

```bash
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
xgboost>=1.5.0
torch>=1.9.0
shap>=0.40.0
neurokit2>=0.2.0
pyhrv>=0.4.0
wfdb>=3.4.1
scipy>=1.7.0
```

## Usage

```python
from main_pipeline import main

# Run the complete pipeline
main()
```

## Performance Targets

- **F1-score**: Superior performance on rare classes (PVC, AF)
- **Latency**: <50ms inference time on standard CPUs
- **Interpretability**: Physiologically meaningful explanations
- **Generalization**: Robust performance across datasets

## Technical Implementation

The pipeline is implemented with the following technical considerations:

- Modular architecture for easy maintenance
- Efficient data processing with NumPy/Pandas
- GPU-optimized deep learning components with PyTorch
- Fast tree-based inference with XGBoost
- Comprehensive error handling and logging
- Performance optimization for real-time applications

## References

Based on the research paper "Explainable Prediction of Cardiac Arrhythmia Using Machine Learning" and related work in the field.