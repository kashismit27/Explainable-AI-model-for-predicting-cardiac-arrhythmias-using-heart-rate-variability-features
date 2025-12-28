"""
Hybrid XGBoost classifier that takes concatenated handcrafted features and CNN-GRU probabilities
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, f1_score, accuracy_score
import time
import logging
from typing import Dict, List, Tuple, Union, Optional

logger = logging.getLogger(__name__)

class XGBoostClassifier:
    """
    Hybrid XGBoost classifier that combines handcrafted features with CNN-GRU probabilities
    """
    
    def __init__(self, 
                 learning_rate: float = 0.1,
                 max_depth: int = 6,
                 n_estimators: int = 100,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 random_state: int = 42,
                 objective: str = 'multi:softprob',  # For multiclass probability output
                 num_class: int = 4,  # Number of classes
                 n_jobs: int = -1):
        """
        Initialize XGBoost classifier with optimized parameters for low-latency inference
        
        Args:
            learning_rate: Learning rate for boosting
            max_depth: Maximum depth of trees
            n_estimators: Number of boosting rounds
            subsample: Subsample ratio
            colsample_bytree: Subsample ratio of columns when constructing each tree
            random_state: Random state for reproducibility
            objective: Learning objective
            num_class: Number of classes for multiclass
            n_jobs: Number of parallel jobs
        """
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.objective = objective
        self.num_class = num_class
        self.n_jobs = n_jobs
        
        # Initialize model
        self.model = xgb.XGBClassifier(
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            n_estimators=self.n_estimators,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            objective=self.objective,
            num_class=self.num_class,
            n_jobs=self.n_jobs,
            eval_metric='mlogloss'
        )
        
        # Scalers and encoders
        self.feature_scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Store feature names
        self.feature_names = None
        
        # Training metrics
        self.train_time = 0
        self.feature_importance = None
        
        logger.info("Initialized XGBoost classifier for hybrid model")
    
    def prepare_features(self, 
                        hrv_features: pd.DataFrame,
                        morphology_features: pd.DataFrame, 
                        cnn_gru_probabilities: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare and concatenate features from different sources
        
        Args:
            hrv_features: DataFrame with HRV features
            morphology_features: DataFrame with morphology features
            cnn_gru_probabilities: Array of CNN-GRU class probabilities
            
        Returns:
            Tuple of (X: feature matrix, y: labels)
        """
        logger.info("Preparing concatenated features for XGBoost")
        
        # Merge HRV and morphology features on record identifier
        merged_features = hrv_features.merge(
            morphology_features[['record_name', 'dataset'] + [col for col in morphology_features.columns 
                                                            if col not in hrv_features.columns and 
                                                            col not in ['record_name', 'dataset']]], 
            on=['record_name', 'dataset'], 
            how='inner'
        )
        
        # Get feature columns (exclude identifier columns)
        feature_cols = [col for col in merged_features.columns 
                       if col not in ['record_name', 'dataset', 'labels', 'label']]
        
        # Extract feature matrix
        X_hrv_morph = merged_features[feature_cols].values
        
        # Handle missing values
        X_hrv_morph = np.nan_to_num(X_hrv_morph, nan=0.0)
        
        # Concatenate with CNN-GRU probabilities
        if cnn_gru_probabilities.ndim == 1:
            cnn_gru_probabilities = cnn_gru_probabilities.reshape(-1, 1)
        
        # Make sure dimensions match
        min_samples = min(X_hrv_morph.shape[0], cnn_gru_probabilities.shape[0])
        X_hrv_morph = X_hrv_morph[:min_samples]
        X_cnn_gru = cnn_gru_probabilities[:min_samples]
        
        # Concatenate features
        X = np.concatenate([X_hrv_morph, X_cnn_gru], axis=1)
        
        # Get labels
        if 'labels' in merged_features.columns:
            y = merged_features['labels'].values[:min_samples]
        elif 'label' in merged_features.columns:
            y = merged_features['label'].values[:min_samples]
        else:
            # If no labels available, return zeros (for prediction mode)
            y = np.zeros(min_samples)
        
        # Store feature names for later use
        cnn_gru_feature_names = [f'cnn_gru_prob_class_{i}' for i in range(X_cnn_gru.shape[1])]
        self.feature_names = feature_cols + cnn_gru_feature_names
        
        logger.info(f"Concatenated features: HRV/Morphology ({X_hrv_morph.shape[1]}) + "
                   f"CNN-GRU Probabilities ({X_cnn_gru.shape[1]}) = Total ({X.shape[1]}) features")
        
        return X, y
    
    def train(self, 
              X: np.ndarray, 
              y: np.ndarray, 
              validation_split: float = 0.2,
              eval_metric: str = 'mlogloss') -> Dict[str, Union[float, np.ndarray]]:
        """
        Train the XGBoost classifier
        
        Args:
            X: Feature matrix (concatenated handcrafted + CNN-GRU probabilities)
            y: Labels
            validation_split: Fraction of data to use for validation
            eval_metric: Evaluation metric for training
            
        Returns:
            Dictionary with training metrics
        """
        logger.info("Starting XGBoost classifier training")
        
        start_time = time.time()
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_encoded, test_size=validation_split, 
            random_state=self.random_state, stratify=y_encoded
        )
        
        # Scale features
        X_train_scaled = self.feature_scaler.fit_transform(X_train)
        X_val_scaled = self.feature_scaler.transform(X_val)
        
        # Update model with correct number of classes if needed
        unique_classes = len(np.unique(y_encoded))
        if unique_classes != self.num_class:
            logger.info(f"Updating number of classes from {self.num_class} to {unique_classes}")
            self.model = xgb.XGBClassifier(
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                n_estimators=self.n_estimators,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                random_state=self.random_state,
                objective=self.objective,
                num_class=unique_classes,
                n_jobs=self.n_jobs,
                eval_metric=eval_metric
            )
        
        # Train the model
        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_val_scaled, y_val)],
            verbose=False
        )
        
        # Record training time
        self.train_time = time.time() - start_time
        
        # Get feature importance
        self.feature_importance = self.model.feature_importances_
        
        # Evaluate on validation set
        y_pred = self.model.predict(X_val_scaled)
        val_accuracy = accuracy_score(y_val, y_pred)
        val_f1 = f1_score(y_val, y_pred, average='weighted')
        
        logger.info(f"XGBoost training completed in {self.train_time:.2f}s")
        logger.info(f"Validation Accuracy: {val_accuracy:.4f}, Validation F1: {val_f1:.4f}")
        
        return {
            'train_time': self.train_time,
            'val_accuracy': val_accuracy,
            'val_f1': val_f1,
            'feature_importance': self.feature_importance
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model
        
        Args:
            X: Feature matrix (concatenated handcrafted + CNN-GRU probabilities)
            
        Returns:
            Array of predicted class labels
        """
        # Scale features
        X_scaled = self.feature_scaler.transform(X)
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        
        # Decode labels back to original format
        predicted_labels = self.label_encoder.inverse_transform(predictions)
        
        return predicted_labels
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities
        
        Args:
            X: Feature matrix (concatenated handcrafted + CNN-GRU probabilities)
            
        Returns:
            Array of class probabilities
        """
        # Scale features
        X_scaled = self.feature_scaler.transform(X)
        
        # Get probabilities
        probabilities = self.model.predict_proba(X_scaled)
        
        return probabilities
    
    def get_inference_time(self, X: np.ndarray, num_samples: int = 1000) -> float:
        """
        Measure average inference time per sample
        
        Args:
            X: Feature matrix for timing test
            num_samples: Number of samples to test
            
        Returns:
            Average inference time per sample in milliseconds
        """
        if X.shape[0] < num_samples:
            # Repeat samples if not enough
            repeat_times = int(np.ceil(num_samples / X.shape[0]))
            X_test = np.tile(X, (repeat_times, 1))[:num_samples]
        else:
            X_test = X[:num_samples]
        
        X_scaled = self.feature_scaler.transform(X_test)
        
        start_time = time.time()
        
        # Perform multiple predictions to get average
        for _ in range(10):  # Run multiple times for better measurement
            _ = self.model.predict_proba(X_scaled)
        
        end_time = time.time()
        total_time = (end_time - start_time) * 1000 / 10  # Convert to ms and average over 10 runs
        avg_time_per_sample = total_time / num_samples
        
        logger.info(f"Average XGBoost inference time: {avg_time_per_sample:.4f} ms per sample")
        
        # Check if it meets the <50ms requirement
        if avg_time_per_sample > 50:
            logger.warning(f"XGBoost inference time ({avg_time_per_sample:.4f} ms) exceeds 50ms target")
        else:
            logger.info(f"XGBoost inference time ({avg_time_per_sample:.4f} ms) meets <50ms requirement")
        
        return avg_time_per_sample
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict[str, float]:
        """
        Perform cross-validation to assess model performance
        
        Args:
            X: Feature matrix
            y: Labels
            cv: Number of cross-validation folds
            
        Returns:
            Dictionary with cross-validation metrics
        """
        logger.info(f"Performing {cv}-fold cross-validation")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Scale features
        X_scaled = self.feature_scaler.fit_transform(X)
        
        # Perform cross-validation
        f1_scores = cross_val_score(self.model, X_scaled, y_encoded, cv=cv, 
                                   scoring='f1_weighted', n_jobs=1)  # Use single job to avoid issues
        accuracy_scores = cross_val_score(self.model, X_scaled, y_encoded, cv=cv, 
                                         scoring='accuracy', n_jobs=1)
        
        cv_results = {
            'f1_mean': f1_scores.mean(),
            'f1_std': f1_scores.std(),
            'accuracy_mean': accuracy_scores.mean(),
            'accuracy_std': accuracy_scores.std(),
            'f1_scores': f1_scores,
            'accuracy_scores': accuracy_scores
        }
        
        logger.info(f"Cross-validation results - F1: {cv_results['f1_mean']:.4f}±{cv_results['f1_std']:.4f}, "
                   f"Accuracy: {cv_results['accuracy_mean']:.4f}±{cv_results['accuracy_std']:.4f}")
        
        return cv_results
    
    def get_feature_importance_df(self) -> pd.DataFrame:
        """
        Get feature importance as a DataFrame
        
        Returns:
            DataFrame with feature names and importance scores
        """
        if self.feature_importance is None or self.feature_names is None:
            logger.warning("Feature importance not available. Train the model first.")
            return pd.DataFrame()
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.feature_importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def optimize_for_inference(self):
        """
        Optimize the model for faster inference (reduce complexity if needed)
        """
        logger.info("Optimizing model for faster inference")
        
        # If inference time is too high, reduce model complexity
        # This is a simplified approach - in practice, you might want to implement
        # more sophisticated optimization techniques
        current_estimators = self.model.n_estimators
        current_max_depth = self.model.max_depth
        
        # For now, just log the current parameters
        logger.info(f"Current model parameters: n_estimators={current_estimators}, max_depth={current_max_depth}")
        
        # In a real implementation, you could reduce complexity here if needed
        # For example: reduce n_estimators or max_depth to improve speed at the cost of accuracy