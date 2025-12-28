"""
Evaluation metrics module for cardiac arrhythmia prediction
Includes F1-score, calibration curves, and CPU runtime measurement
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (f1_score, accuracy_score, precision_score, recall_score,
                           classification_report, confusion_matrix, brier_score_loss)
from sklearn.calibration import calibration_curve
from scipy import interpolate
import time
import logging
from typing import Dict, List, Tuple, Union, Optional

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """
    Class to evaluate cardiac arrhythmia prediction models
    """
    
    def __init__(self):
        """
        Initialize ModelEvaluator
        """
        self.metrics = {}
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray, 
                      y_pred_proba: np.ndarray = None,
                      class_names: List[str] = None) -> Dict:
        """
        Comprehensive model evaluation
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (optional)
            class_names: Names of the classes (optional)
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("Starting model evaluation")
        
        # Calculate basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        f1_micro = f1_score(y_true, y_pred, average='micro', zero_division=0)
        f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Calculate per-class F1 scores
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(len(f1_per_class))]
        
        f1_dict = {class_names[i]: f1_per_class[i] for i in range(len(f1_per_class))}
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report as dict
        report = classification_report(y_true, y_pred, target_names=class_names, 
                                     output_dict=True, zero_division=0)
        
        # If probabilities are provided, calculate additional metrics
        if y_pred_proba is not None:
            # Brier score (for probability calibration)
            brier_scores = []
            for i in range(y_pred_proba.shape[1]):
                # Brier score for each class
                binary_true = (y_true == i).astype(int)
                brier = brier_score_loss(binary_true, y_pred_proba[:, i])
                brier_scores.append(brier)
            
            brier_score_avg = np.mean(brier_scores)
        else:
            brier_score_avg = None
        
        # Store metrics
        self.metrics = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_micro': f1_micro,
            'f1_weighted': f1_weighted,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_per_class': f1_dict,
            'confusion_matrix': cm,
            'classification_report': report,
            'brier_score_avg': brier_score_avg
        }
        
        logger.info(f"Model evaluation completed. Accuracy: {accuracy:.4f}, F1-weighted: {f1_weighted:.4f}")
        
        return self.metrics
    
    def measure_runtime(self, model_func, *args, num_runs: int = 100, **kwargs) -> Dict[str, float]:
        """
        Measure CPU runtime for model inference
        
        Args:
            model_func: Function to measure (e.g., model.predict)
            *args: Arguments to pass to the function
            num_runs: Number of runs to average over
            **kwargs: Keyword arguments to pass to the function
            
        Returns:
            Dictionary with runtime metrics
        """
        logger.info(f"Measuring runtime for {num_runs} runs")
        
        runtimes = []
        
        for i in range(num_runs):
            start_time = time.perf_counter()
            _ = model_func(*args, **kwargs)
            end_time = time.perf_counter()
            runtimes.append((end_time - start_time) * 1000)  # Convert to milliseconds
        
        runtime_metrics = {
            'mean_runtime_ms': np.mean(runtimes),
            'std_runtime_ms': np.std(runtimes),
            'min_runtime_ms': np.min(runtimes),
            'max_runtime_ms': np.max(runtimes),
            'median_runtime_ms': np.median(runtimes),
            'p95_runtime_ms': np.percentile(runtimes, 95)
        }
        
        logger.info(f"Runtime measurement completed. Mean: {runtime_metrics['mean_runtime_ms']:.4f}ms, "
                   f"95th percentile: {runtime_metrics['p95_runtime_ms']:.4f}ms")
        
        return runtime_metrics
    
    def plot_calibration_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray, 
                              class_idx: int = 0, n_bins: int = 10, 
                              title: str = "Calibration Plot") -> plt.Figure:
        """
        Plot calibration curve for a specific class
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            class_idx: Index of the class to plot calibration for
            n_bins: Number of bins for calibration curve
            title: Title for the plot
            
        Returns:
            Matplotlib figure with calibration curve
        """
        if y_pred_proba is None:
            logger.warning("Predicted probabilities not provided for calibration curve")
            return None
        
        # Get probabilities for the specific class
        prob_pos = y_pred_proba[:, class_idx]
        
        # Create binary labels for this class
        y_true_binary = (y_true == class_idx).astype(int)
        
        # Calculate calibration curve
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true_binary, prob_pos, n_bins=n_bins
        )
        
        # Create the plot
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Plot calibration curve
        ax.plot(mean_predicted_value, fraction_of_positives, "s-", 
                label=f"Class {class_idx} Calibration", linewidth=2)
        
        # Plot diagonal (perfect calibration)
        ax.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated", alpha=0.7)
        
        ax.set_ylabel("Fraction of Positives")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_title(title)
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_calibration_curves_all_classes(self, y_true: np.ndarray, 
                                          y_pred_proba: np.ndarray,
                                          class_names: List[str] = None) -> plt.Figure:
        """
        Plot calibration curves for all classes
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            class_names: Names of the classes
            
        Returns:
            Matplotlib figure with calibration curves for all classes
        """
        if y_pred_proba is None:
            logger.warning("Predicted probabilities not provided for calibration curves")
            return None
        
        n_classes = y_pred_proba.shape[1]
        
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(n_classes)]
        
        # Create subplots
        n_cols = 2
        n_rows = int(np.ceil(n_classes / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 6 * n_rows))
        if n_classes == 1:
            axes = [axes]
        elif n_rows == 1 and n_classes > 1:
            axes = axes if n_classes > 1 else [axes]
        else:
            axes = axes.flatten()
        
        for i in range(n_classes):
            y_true_binary = (y_true == i).astype(int)
            prob_pos = y_pred_proba[:, i]
            
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_true_binary, prob_pos, n_bins=10
            )
            
            axes[i].plot(mean_predicted_value, fraction_of_positives, "s-", 
                        label=f"{class_names[i]}", linewidth=2)
            axes[i].plot([0, 1], [0, 1], "k:", label="Perfect", alpha=0.7)
            axes[i].set_ylabel("Fraction of Positives")
            axes[i].set_xlabel("Mean Predicted Probability")
            axes[i].set_title(f"Calibration: {class_names[i]}")
            axes[i].legend(loc="best")
            axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_classes, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    def calculate_auc_per_class(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> Dict:
        """
        Calculate AUC for each class (one-vs-rest)
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            
        Returns:
            Dictionary with AUC scores per class
        """
        if y_pred_proba is None:
            logger.warning("Predicted probabilities not provided for AUC calculation")
            return {}
        
        from sklearn.metrics import roc_auc_score
        
        n_classes = y_pred_proba.shape[1]
        auc_scores = {}
        
        for i in range(n_classes):
            y_true_binary = (y_true == i).astype(int)
            auc = roc_auc_score(y_true_binary, y_pred_proba[:, i])
            auc_scores[f'Class_{i}'] = auc
        
        return auc_scores
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             class_names: List[str] = None,
                             normalize: bool = False) -> plt.Figure:
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names of the classes
            normalize: Whether to normalize the confusion matrix
            
        Returns:
            Matplotlib figure with confusion matrix
        """
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            title = "Normalized Confusion Matrix"
        else:
            title = "Confusion Matrix"
        
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(cm.shape[0])]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', 
                   xticklabels=class_names, yticklabels=class_names,
                   cmap='Blues', ax=ax)
        
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        ax.set_title(title)
        
        plt.tight_layout()
        return fig
    
    def plot_f1_per_class(self, y_true: np.ndarray, y_pred: np.ndarray,
                         class_names: List[str] = None) -> plt.Figure:
        """
        Plot F1 score for each class
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names of the classes
            
        Returns:
            Matplotlib figure with F1 scores per class
        """
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(len(f1_per_class))]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(class_names, f1_per_class, color='skyblue', edgecolor='navy', linewidth=1)
        
        ax.set_ylabel('F1 Score')
        ax.set_xlabel('Class')
        ax.set_title('F1 Score per Class')
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, f1_score_val in zip(bars, f1_per_class):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{f1_score_val:.3f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
    
    def evaluate_rare_classes(self, y_true: np.ndarray, y_pred: np.ndarray,
                             rare_class_threshold: float = 0.05) -> Dict:
        """
        Evaluate performance specifically on rare classes
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            rare_class_threshold: Threshold for considering a class as rare (fraction of total)
            
        Returns:
            Dictionary with rare class evaluation metrics
        """
        # Find rare classes
        unique, counts = np.unique(y_true, return_counts=True)
        total_samples = len(y_true)
        rare_classes = unique[counts / total_samples < rare_class_threshold]
        
        rare_class_metrics = {}
        
        for rare_class in rare_classes:
            # Create binary masks for this rare class
            true_mask = (y_true == rare_class)
            pred_mask = (y_pred == rare_class)
            
            # Calculate metrics for this rare class
            tp = np.sum(true_mask & pred_mask)
            fp = np.sum(~true_mask & pred_mask)
            fn = np.sum(true_mask & ~pred_mask)
            tn = np.sum(~true_mask & ~pred_mask)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            rare_class_metrics[f'Class_{rare_class}'] = {
                'support': np.sum(true_mask),
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
        
        return rare_class_metrics
    
    def generate_evaluation_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                 y_pred_proba: np.ndarray = None,
                                 class_names: List[str] = None,
                                 model_name: str = "Model") -> Dict:
        """
        Generate a comprehensive evaluation report
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            class_names: Names of the classes
            model_name: Name of the model for the report
            
        Returns:
            Dictionary with comprehensive evaluation report
        """
        logger.info(f"Generating comprehensive evaluation report for {model_name}")
        
        # Basic metrics
        basic_metrics = self.evaluate_model(y_true, y_pred, y_pred_proba, class_names)
        
        # AUC scores if probabilities available
        auc_scores = {}
        if y_pred_proba is not None:
            auc_scores = self.calculate_auc_per_class(y_true, y_pred_proba)
        
        # Rare class evaluation
        rare_class_eval = self.evaluate_rare_classes(y_true, y_pred)
        
        # Create comprehensive report
        report = {
            'model_name': model_name,
            'overall_metrics': {
                'accuracy': basic_metrics['accuracy'],
                'f1_weighted': basic_metrics['f1_weighted'],
                'f1_macro': basic_metrics['f1_macro'],
                'precision_macro': basic_metrics['precision_macro'],
                'recall_macro': basic_metrics['recall_macro'],
                'brier_score_avg': basic_metrics['brier_score_avg']
            },
            'f1_per_class': basic_metrics['f1_per_class'],
            'auc_per_class': auc_scores,
            'rare_class_evaluation': rare_class_eval,
            'classification_report': basic_metrics['classification_report']
        }
        
        logger.info(f"Evaluation report generated for {model_name}")
        return report
    
    def compare_models(self, models_results: List[Dict]) -> pd.DataFrame:
        """
        Compare multiple models based on evaluation metrics
        
        Args:
            models_results: List of evaluation reports from different models
            
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for result in models_results:
            model_name = result.get('model_name', 'Unknown')
            overall_metrics = result.get('overall_metrics', {})
            
            comparison_row = {
                'Model': model_name,
                'Accuracy': overall_metrics.get('accuracy', 0),
                'F1_Weighted': overall_metrics.get('f1_weighted', 0),
                'F1_Macro': overall_metrics.get('f1_macro', 0),
                'Precision_Macro': overall_metrics.get('precision_macro', 0),
                'Recall_Macro': overall_metrics.get('recall_macro', 0),
                'Brier_Score': overall_metrics.get('brier_score_avg', float('inf'))
            }
            
            comparison_data.append(comparison_row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Sort by F1 weighted (primary metric)
        comparison_df = comparison_df.sort_values('F1_Weighted', ascending=False)
        
        return comparison_df