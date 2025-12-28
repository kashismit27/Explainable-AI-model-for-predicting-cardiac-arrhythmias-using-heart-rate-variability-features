"""
Explainable Cardiac Arrhythmia Prediction Pipeline
Author: Kashinath Nair
Date: December 2025
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_mock_ecg_signal(length: int) -> np.ndarray:
    """
    Generate a mock ECG-like signal
    
    Args:
        length: Length of the signal
        
    Returns:
        Mock ECG signal
    """
    time_axis = np.linspace(0, 10, length)  # 10 second signal
    
    # Create a simplified ECG signal with P, QRS, T waves
    signal = np.zeros_like(time_axis)
    
    # Add heartbeats
    heart_rate = 70  # beats per minute
    heartbeat_period = 60 / heart_rate  # seconds per beat
    
    for i in range(int(len(time_axis) * heart_rate / 60)):
        start_time = i * heartbeat_period
        start_idx = int(start_time * len(time_axis) / 10)
        
        if start_idx < len(signal):
            # Add a simple heartbeat pattern
            t = np.linspace(0, 0.8, min(400, len(signal) - start_idx))
            
            if len(t) > 0:
                # P wave
                p_wave = 0.1 * np.sin(np.pi * t / 0.2) * (t < 0.2)
                
                # QRS complex
                qrs = 0.8 * np.sin(2 * np.pi * 5 * t) * np.exp(-((t - 0.3) / 0.1) ** 2) * (t >= 0.2) * (t < 0.4)
                
                # T wave
                t_wave = 0.25 * np.sin(np.pi * (t - 0.4) / 0.4) * (t >= 0.4) * (t < 0.8)
                
                # Combine waves
                heartbeat = p_wave + qrs + t_wave
                
                # Add to signal
                end_idx = min(start_idx + len(heartbeat), len(signal))
                signal[start_idx:end_idx] += heartbeat[:end_idx - start_idx]
    
    # Add baseline wander and noise
    baseline_wander = 0.05 * np.sin(2 * np.pi * 0.1 * time_axis)
    noise = np.random.normal(0, 0.02, len(signal))
    
    signal = signal + baseline_wander + noise
    
    return signal

def main():
    """
    Main function to execute the cardiac arrhythmia prediction pipeline
    """
    logger.info("Starting Cardiac Arrhythmia Prediction Pipeline")
    
    # Import modules
    from src.data.loader import DataLoader
    from src.features.hrv_features import HRVFeatureExtractor
    from src.features.morphology_features import MorphologyFeatureExtractor
    from src.models.cnn_gru import CNN_GRU_Model
    from src.models.xgboost_classifier import XGBoostClassifier
    from src.explainability.shap_explainer import SHAPExplainer
    from src.visualization.plots import Visualizer
    
    # Initialize components
    data_loader = DataLoader()
    hrv_extractor = HRVFeatureExtractor()
    morphology_extractor = MorphologyFeatureExtractor()
    cnn_gru_model = CNN_GRU_Model()
    xgb_classifier = XGBoostClassifier()
    shap_explainer = SHAPExplainer()
    visualizer = Visualizer()
    
    # Execute pipeline
    logger.info("Loading and preprocessing data...")
    # Load datasets (using mock data for this example)
    from src.data.loader import DataLoader
    data_loader = DataLoader()
    
    # Generate mock dataset
    n_samples = 100
    mock_records = []
    
    for i in range(n_samples):
        # Generate mock ECG signal
        duration = 10  # 10 seconds
        fs = 500  # 500 Hz sampling frequency
        time_axis = np.linspace(0, duration, int(duration * fs))
        
        # Create a simplified ECG-like signal
        signal = generate_mock_ecg_signal(len(time_axis))
        
        # Create mock labels (0: Normal, 1: AF, 2: PVC, 3: Other)
        label = np.random.choice([0, 1, 2, 3], p=[0.6, 0.2, 0.1, 0.1])
        
        mock_records.append({
            'record_name': f'MOCK_{i:04d}',
            'signal': signal,
            'fs': fs,
            'labels': label,
            'dataset': 'MOCK'
        })
    
    df = pd.DataFrame(mock_records)
    
    # Preprocess signals
    for idx in df.index:
        signal = df.loc[idx, 'signal']
        fs = df.loc[idx, 'fs']
        
        # Preprocess the signal
        preprocessed_signal = data_loader.preprocess_signal(signal, fs)
        df.at[idx, 'preprocessed_signal'] = preprocessed_signal
    
    logger.info(f"Loaded and preprocessed {len(df)} records")
    
    logger.info("Detecting RR intervals...")
    from src.features.rr_interval_detector import RRIntervalDetector
    rr_detector = RRIntervalDetector(method='neurokit2')
    df = rr_detector.process_dataset(df)
    
    logger.info("Extracting HRV features...")
    from src.features.hrv_features import HRVFeatureExtractor
    hrv_extractor = HRVFeatureExtractor()
    hrv_df = hrv_extractor.extract_features_from_dataset(df)
    
    logger.info("Extracting morphology features...")
    from src.features.morphology_features import MorphologyFeatureExtractor
    morphology_extractor = MorphologyFeatureExtractor()
    morphology_df = morphology_extractor.extract_features_from_dataset(df)
    
    logger.info("Preparing data for CNN-GRU model...")
    # Extract RR intervals for CNN-GRU input
    rr_sequences = []
    labels = []
    
    for idx in df.index:
        rr_intervals = df.loc[idx, 'rr_intervals']
        label = df.loc[idx, 'labels']
        
        if len(rr_intervals) > 0:
            rr_sequences.append(rr_intervals)
            labels.append(label)
    
    logger.info("Training CNN-GRU model...")
    from src.models.cnn_gru import CNN_GRU_Classifier
    cnn_gru_model = CNN_GRU_Classifier(sequence_length=300, n_classes=4)
    
    # Train the CNN-GRU model
    cnn_gru_history = cnn_gru_model.train(rr_sequences, np.array(labels), validation_split=0.2)
    
    # Get CNN-GRU probabilities for the full dataset
    cnn_gru_probabilities = cnn_gru_model.predict_probabilities(rr_sequences)
    
    logger.info("Training XGBoost classifier...")
    from src.models.xgboost_classifier import XGBoostClassifier
    xgb_classifier = XGBoostClassifier(num_class=4)
    
    # Prepare concatenated features (HRV/Morphology + CNN-GRU probabilities)
    hrv_feature_cols = [col for col in hrv_df.columns 
                        if col not in ['record_name', 'dataset', 'labels', 'rr_intervals', 'r_peaks']]
    
    morphology_feature_cols = [col for col in morphology_df.columns 
                              if col not in ['record_name', 'dataset', 'labels', 'rr_intervals', 'r_peaks']]
    
    # Combine HRV and morphology features
    combined_features = hrv_df[hrv_feature_cols + ['record_name', 'dataset', 'labels']].merge(
        morphology_df[morphology_feature_cols + ['record_name', 'dataset']],
        on=['record_name', 'dataset']
    )
    
    # Get the feature matrix and labels
    feature_cols = [col for col in combined_features.columns 
                    if col not in ['record_name', 'dataset', 'labels']]
    
    X_features = combined_features[feature_cols].values
    y_labels = combined_features['labels'].values
    
    # Handle missing values
    X_features = np.nan_to_num(X_features, nan=0.0)
    
    # Prepare concatenated features (HRV/Morphology + CNN-GRU probabilities)
    if len(cnn_gru_probabilities) == len(X_features):
        X_concatenated = np.concatenate([X_features, cnn_gru_probabilities], axis=1)
    else:
        # If lengths don't match, use the minimum
        min_len = min(len(X_features), len(cnn_gru_probabilities))
        X_concatenated = np.concatenate([X_features[:min_len], cnn_gru_probabilities[:min_len]], axis=1)
        y_labels = y_labels[:min_len]
    
    # Train XGBoost classifier
    xgb_results = xgb_classifier.train(X_concatenated, y_labels, validation_split=0.2)
    
    # Make predictions
    y_pred = xgb_classifier.predict(X_concatenated)
    y_pred_proba = xgb_classifier.predict_proba(X_concatenated)
    
    logger.info("Generating SHAP explanations...")
    from src.explainability.shap_explainer import SHAPExplainer
    shap_explainer = SHAPExplainer()
    
    # Setup SHAP explainer
    shap_explainer.setup_explainer(
        xgb_classifier.model, 
        X_concatenated[:min(10, len(X_concatenated))],  # Use subset for efficiency
        feature_names=feature_cols + [f'cnn_gru_prob_class_{i}' for i in range(cnn_gru_probabilities.shape[1])]
    )
    
    # Generate explanation for one instance
    sample_idx = 0
    explanation = shap_explainer.explain_instance(
        X_concatenated[sample_idx], 
        instance_index=sample_idx, 
        plot=False,  # Skip plotting in main for speed
        patient_id=f"Patient_{sample_idx}"
    )
    
    logger.info("Creating visualizations...")
    from src.visualization.plots import Visualizer
    visualizer = Visualizer()
    
    # Create sample visualizations
    class_dist_fig = visualizer.plot_class_distribution(y_labels)
    if class_dist_fig:
        plt.close(class_dist_fig)  # Close to save memory
    
    perf_fig = visualizer.plot_prediction_performance(y_labels, y_pred)
    if perf_fig:
        plt.close(perf_fig)  # Close to save memory
    
    logger.info("Pipeline execution completed!")
    
    # Print summary metrics
    from sklearn.metrics import accuracy_score, f1_score
    accuracy = accuracy_score(y_labels, y_pred)
    f1 = f1_score(y_labels, y_pred, average='weighted')
    logger.info(f"Final Model Accuracy: {accuracy:.4f}")
    logger.info(f"Final Model F1-Score: {f1:.4f}")
    
    logger.info("Pipeline completed successfully!")
    
if __name__ == "__main__":
    main()