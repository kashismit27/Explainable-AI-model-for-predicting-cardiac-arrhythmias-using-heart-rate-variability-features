"""
Visualization module for cardiac arrhythmia prediction pipeline
Generates plots using Matplotlib and Seaborn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal as scipy_signal
import warnings
import logging
from typing import Dict, List, Tuple, Union, Optional

logger = logging.getLogger(__name__)

# Set style for better looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

class Visualizer:
    """
    Class to create visualizations for cardiac arrhythmia prediction pipeline
    """
    
    def __init__(self):
        """
        Initialize Visualizer
        """
        pass
    
    def plot_ecg_signal(self, signal: np.ndarray, fs: float, 
                       r_peaks: Optional[np.ndarray] = None,
                       title: str = "ECG Signal") -> plt.Figure:
        """
        Plot ECG signal with optional R-peaks annotation
        
        Args:
            signal: ECG signal
            fs: Sampling frequency
            r_peaks: R-peak indices (optional)
            title: Plot title
            
        Returns:
            Matplotlib figure with ECG plot
        """
        time = np.arange(len(signal)) / fs
        
        fig, ax = plt.subplots(figsize=(15, 6))
        ax.plot(time, signal, 'b-', linewidth=0.8, label='ECG Signal')
        
        if r_peaks is not None and len(r_peaks) > 0:
            r_times = r_peaks / fs
            ax.scatter(r_times, signal[r_peaks], color='red', s=30, 
                      zorder=5, label='R-peaks', alpha=0.7)
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_rr_intervals(self, rr_intervals: np.ndarray, 
                         title: str = "RR Intervals") -> plt.Figure:
        """
        Plot RR intervals over time
        
        Args:
            rr_intervals: RR intervals in seconds
            title: Plot title
            
        Returns:
            Matplotlib figure with RR intervals plot
        """
        beat_numbers = np.arange(len(rr_intervals))
        
        fig, ax = plt.subplots(figsize=(15, 6))
        ax.plot(beat_numbers, rr_intervals, 'g-', linewidth=1.2)
        ax.set_xlabel('Beat Number')
        ax.set_ylabel('RR Interval (s)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        # Add horizontal lines for normal ranges
        ax.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='1.0s (60 BPM)')
        ax.axhline(y=0.6, color='r', linestyle='--', alpha=0.5, label='0.6s (100 BPM)')
        ax.legend()
        
        plt.tight_layout()
        return fig
    
    def plot_hrv_timeseries(self, df: pd.DataFrame) -> plt.Figure:
        """
        Plot HRV metrics over time for a dataset
        
        Args:
            df: DataFrame with HRV features
            
        Returns:
            Matplotlib figure with HRV timeseries
        """
        # Select HRV-related columns
        hrv_cols = [col for col in df.columns if any(hrv_term in col.lower() 
                    for hrv_term in ['rr_', 'hrv', 'sdnn', 'rmssd', 'pnn', 'lf', 'hf', 'sampen', 'sd1', 'sd2'])]
        
        if not hrv_cols:
            logger.warning("No HRV columns found for timeseries plot")
            return None
        
        n_cols = 3
        n_rows = int(np.ceil(len(hrv_cols) / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5*n_rows))
        if n_rows == 1:
            axes = axes if len(hrv_cols) > 1 else [axes]
        else:
            axes = axes.flatten()
        
        for i, col in enumerate(hrv_cols):
            if i < len(axes):
                axes[i].plot(df.index, df[col], linewidth=1.2)
                axes[i].set_title(f'{col}')
                axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(len(hrv_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('HRV Metrics Timeseries', fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_class_distribution(self, labels: np.ndarray, 
                               class_names: List[str] = None,
                               title: str = "Class Distribution") -> plt.Figure:
        """
        Plot distribution of classes in the dataset
        
        Args:
            labels: Array of class labels
            class_names: Names of the classes
            title: Plot title
            
        Returns:
            Matplotlib figure with class distribution plot
        """
        unique, counts = np.unique(labels, return_counts=True)
        
        if class_names is None:
            class_names = [f"Class {int(cls)}" for cls in unique]
        else:
            # Ensure class_names matches the unique labels
            if len(class_names) < len(unique):
                class_names = [f"Class {int(cls)}" for cls in unique]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(class_names, counts, color='skyblue', edgecolor='navy', linewidth=1)
        
        ax.set_xlabel('Class')
        ax.set_ylabel('Count')
        ax.set_title(title)
        
        # Add count labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                   f'{count}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
    
    def plot_hrv_feature_distribution(self, df: pd.DataFrame, 
                                    feature_cols: List[str] = None,
                                    class_col: str = 'labels') -> plt.Figure:
        """
        Plot distribution of HRV features by class
        
        Args:
            df: DataFrame with features and labels
            feature_cols: List of feature columns to plot (if None, auto-detect HRV features)
            class_col: Name of the class column
            
        Returns:
            Matplotlib figure with feature distributions
        """
        if feature_cols is None:
            # Auto-detect HRV-related columns
            feature_cols = [col for col in df.columns if any(hrv_term in col.lower() 
                        for hrv_term in ['rmssd', 'sdnn', 'pnn', 'lf_hf', 'sampen', 'sd1', 'sd2', 'mean_nn', 'variance'])]
        
        if not feature_cols:
            logger.warning("No HRV feature columns found for distribution plot")
            return None
        
        # Limit to first 6 features to avoid too many subplots
        feature_cols = feature_cols[:6]
        
        n_features = len(feature_cols)
        n_rows = int(np.ceil(n_features / 2))
        
        fig, axes = plt.subplots(n_rows, 2, figsize=(15, 5*n_rows))
        if n_features == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes if n_features > 1 else [axes]
        else:
            axes = axes.flatten()
        
        for i, feature in enumerate(feature_cols):
            if i < len(axes):
                if class_col in df.columns:
                    sns.boxplot(data=df, x=class_col, y=feature, ax=axes[i])
                else:
                    sns.histplot(data=df, x=feature, ax=axes[i])
                
                axes[i].set_title(f'Distribution of {feature}')
                axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(len(feature_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('HRV Feature Distributions by Class', fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_poincare(self, rr_intervals: np.ndarray, 
                     title: str = "Poincaré Plot") -> plt.Figure:
        """
        Create Poincaré plot of RR intervals
        
        Args:
            rr_intervals: RR intervals
            title: Plot title
            
        Returns:
            Matplotlib figure with Poincaré plot
        """
        if len(rr_intervals) < 2:
            logger.warning("Not enough RR intervals for Poincaré plot")
            return None
        
        x = rr_intervals[:-1]  # RR(i)
        y = rr_intervals[1:]   # RR(i+1)
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.scatter(x, y, alpha=0.6, s=20)
        
        # Add line of identity (y = x)
        min_val = min(min(x), min(y))
        max_val = max(max(x), max(y))
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, label='Line of identity')
        
        ax.set_xlabel('RR(i) (s)')
        ax.set_ylabel('RR(i+1) (s)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Calculate and display SD1 and SD2
        diff = x - y
        SD1 = np.sqrt(np.var(diff) / 2)
        
        summation = x + y
        SD2 = np.sqrt(np.var(summation) / 2)
        
        ax.text(0.05, 0.95, f'SD1 = {SD1:.3f}\nSD2 = {SD2:.3f}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        return fig
    
    def plot_frequency_domain(self, rr_intervals: np.ndarray, fs_resample: float = 4.0,
                             title: str = "Frequency Domain Analysis") -> plt.Figure:
        """
        Plot frequency domain analysis of RR intervals
        
        Args:
            rr_intervals: RR intervals
            fs_resample: Resampling frequency for spectral analysis
            title: Plot title
            
        Returns:
            Matplotlib figure with frequency domain plot
        """
        if len(rr_intervals) < 10:
            logger.warning("Not enough RR intervals for frequency domain analysis")
            return None
        
        try:
            # Interpolate RR intervals to create evenly spaced time series
            total_time = np.cumsum(rr_intervals)
            new_time = np.linspace(total_time[0], total_time[-1], int(total_time[-1] * fs_resample))
            interpolated_rr = np.interp(new_time, total_time, rr_intervals)
            
            # Apply Welch's method for PSD estimation
            freqs, psd = scipy_signal.welch(interpolated_rr, fs=fs_resample, 
                                           nperseg=min(len(interpolated_rr), 256))
            
            # Define frequency bands
            vlf_mask = (freqs >= 0.0033) & (freqs < 0.04)
            lf_mask = (freqs >= 0.04) & (freqs < 0.15)
            hf_mask = (freqs >= 0.15) & (freqs <= 0.4)
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # Plot PSD
            ax1.plot(freqs, psd, 'b-', linewidth=1.5)
            ax1.fill_between(freqs[vlf_mask], psd[vlf_mask], alpha=0.3, label='VLF (0.0033-0.04 Hz)', color='red')
            ax1.fill_between(freqs[lf_mask], psd[lf_mask], alpha=0.3, label='LF (0.04-0.15 Hz)', color='green')
            ax1.fill_between(freqs[hf_mask], psd[hf_mask], alpha=0.3, label='HF (0.15-0.4 Hz)', color='blue')
            ax1.set_xlabel('Frequency (Hz)')
            ax1.set_ylabel('Power Spectral Density')
            ax1.set_title(f'{title} - Power Spectral Density')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # Calculate and show power in each band
            vlf_power = np.trapz(psd[vlf_mask], freqs[vlf_mask]) if np.any(vlf_mask) else 0
            lf_power = np.trapz(psd[lf_mask], freqs[lf_mask]) if np.any(lf_mask) else 0
            hf_power = np.trapz(psd[hf_mask], freqs[hf_mask]) if np.any(hf_mask) else 0
            total_power = vlf_power + lf_power + hf_power
            
            powers = [vlf_power, lf_power, hf_power]
            labels = [f'VLF: {vlf_power:.3f}', f'LF: {lf_power:.3f}', f'HV: {hf_power:.3f}']
            colors = ['red', 'green', 'blue']
            
            ax2.bar(labels, powers, color=colors, alpha=0.7)
            ax2.set_ylabel('Power')
            ax2.set_title('Power in Frequency Bands')
            ax2.grid(True, alpha=0.3)
            
            plt.suptitle('Frequency Domain Analysis of HRV', fontsize=16)
            plt.tight_layout()
            return fig
            
        except Exception as e:
            logger.warning(f"Error in frequency domain analysis: {e}")
            return None
    
    def plot_feature_correlation(self, df: pd.DataFrame, 
                                feature_cols: List[str] = None) -> plt.Figure:
        """
        Plot correlation matrix of features
        
        Args:
            df: DataFrame with features
            feature_cols: List of feature columns to include (if None, auto-select numeric columns)
            
        Returns:
            Matplotlib figure with correlation matrix
        """
        if feature_cols is None:
            # Auto-select numeric columns that are likely features
            feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            # Remove likely non-feature columns
            feature_cols = [col for col in feature_cols 
                           if col not in ['labels', 'label', 'record_name', 'dataset', 'index']]
        
        if len(feature_cols) < 2:
            logger.warning("Not enough numeric feature columns for correlation plot")
            return None
        
        # Limit to 20 features to avoid overcrowded plot
        if len(feature_cols) > 20:
            feature_cols = feature_cols[:20]
            logger.info(f"Limited features to first 20 for correlation plot: {feature_cols}")
        
        # Calculate correlation matrix
        corr_matrix = df[feature_cols].corr()
        
        fig, ax = plt.subplots(figsize=(14, 12))
        
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, ax=ax, cbar_kws={"shrink": .8})
        
        ax.set_title('Feature Correlation Matrix', fontsize=16)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        return fig
    
    def plot_prediction_performance(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   class_names: List[str] = None) -> plt.Figure:
        """
        Plot prediction performance metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names of the classes
            
        Returns:
            Matplotlib figure with performance plots
        """
        from sklearn.metrics import classification_report, confusion_matrix
        
        # Calculate metrics
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        
        if class_names is None:
            class_names = [f"Class {int(cls)}" for cls in np.unique(y_true)]
        
        # Extract metrics for plotting
        classes = [name for name in report.keys() if name not in ['accuracy', 'macro avg', 'weighted avg']]
        precision = [report[cls]['precision'] for cls in classes]
        recall = [report[cls]['recall'] for cls in classes]
        f1 = [report[cls]['f1-score'] for cls in classes]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot precision, recall, F1 for each class
        x = np.arange(len(classes))
        width = 0.25
        
        ax1.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax1.bar(x, recall, width, label='Recall', alpha=0.8)
        ax1.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
        
        ax1.set_xlabel('Class')
        ax1.set_ylabel('Score')
        ax1.set_title('Precision, Recall, and F1-Score by Class')
        ax1.set_xticks(x)
        ax1.set_xticklabels(class_names if len(class_names) <= len(classes) else classes)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        im = ax2.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax2.figure.colorbar(im, ax=ax2)
        
        ax2.set(xticks=np.arange(cm.shape[1]),
               yticks=np.arange(cm.shape[0]),
               xticklabels=class_names if len(class_names) <= len(classes) else classes,
               yticklabels=class_names if len(class_names) <= len(classes) else classes,
               title='Confusion Matrix',
               ylabel='True label',
               xlabel='Predicted label')
        
        # Add text annotations to confusion matrix
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax2.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        fig.suptitle('Model Prediction Performance', fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_pipeline_summary(self, metrics: Dict) -> plt.Figure:
        """
        Create a summary plot of the entire pipeline performance
        
        Args:
            metrics: Dictionary with pipeline metrics
            
        Returns:
            Matplotlib figure with pipeline summary
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Overall metrics
        if 'overall_metrics' in metrics:
            overall = metrics['overall_metrics']
            metric_names = ['Accuracy', 'F1-Weighted', 'F1-Macro', 'Precision', 'Recall']
            metric_values = [
                overall.get('accuracy', 0),
                overall.get('f1_weighted', 0),
                overall.get('f1_macro', 0),
                overall.get('precision_macro', 0),
                overall.get('recall_macro', 0)
            ]
            
            ax1.bar(metric_names, metric_values, color=['skyblue', 'lightgreen', 'salmon', 'gold', 'lightcoral'])
            ax1.set_ylabel('Score')
            ax1.set_title('Overall Model Performance')
            ax1.set_ylim(0, 1)
            ax1.grid(True, alpha=0.3)
            
            # Add value labels
            for i, v in enumerate(metric_values):
                ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        # Plot 2: F1 scores per class
        if 'f1_per_class' in metrics:
            f1_scores = metrics['f1_per_class']
            classes = list(f1_scores.keys())
            f1_values = list(f1_scores.values())
            
            ax2.bar(classes, f1_values, color='lightsteelblue')
            ax2.set_ylabel('F1 Score')
            ax2.set_title('F1 Score per Class')
            ax2.set_ylim(0, 1)
            ax2.grid(True, alpha=0.3)
            
            # Add value labels
            for i, v in enumerate(f1_values):
                ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Plot 3: Class distribution in predictions
        if 'y_true' in metrics and 'y_pred' in metrics:
            y_true, y_pred = metrics['y_true'], metrics['y_pred']
            true_counts = np.bincount(y_true)
            pred_counts = np.bincount(y_pred)
            
            x = np.arange(len(true_counts))
            width = 0.35
            ax3.bar(x - width/2, true_counts, width, label='True', alpha=0.8)
            ax3.bar(x + width/2, pred_counts, width, label='Predicted', alpha=0.8)
            ax3.set_xlabel('Class')
            ax3.set_ylabel('Count')
            ax3.set_title('True vs Predicted Distribution')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Plot 4: Training information (if available)
        if 'training_time' in metrics:
            train_time = metrics['training_time']
            if isinstance(train_time, dict):
                if 'cnn_gru_train_time' in train_time and 'xgb_train_time' in train_time:
                    times = [train_time['cnn_gru_train_time'], train_time['xgb_train_time']]
                    labels = ['CNN-GRU Training', 'XGBoost Training']
                    ax4.pie(times, labels=labels, autopct='%1.1f%%', startangle=90)
                    ax4.set_title('Training Time Distribution')
            else:
                # If it's a single value, show it differently
                ax4.text(0.5, 0.5, f'Training Time:\n{train_time:.2f}s', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax4.transAxes, fontsize=14)
                ax4.set_title('Training Time')
                ax4.set_xlim(0, 1)
                ax4.set_ylim(0, 1)
        
        plt.suptitle('Cardiac Arrhythmia Prediction Pipeline Summary', fontsize=16)
        plt.tight_layout()
        return fig
    
    def save_plot(self, fig: plt.Figure, filename: str, dpi: int = 300):
        """
        Save plot to file
        
        Args:
            fig: Matplotlib figure
            filename: Output filename
            dpi: Resolution for saving
        """
        fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        logger.info(f"Plot saved to {filename}")
    
    def create_dashboard(self, data_summary: Dict) -> List[plt.Figure]:
        """
        Create a comprehensive dashboard with multiple plots
        
        Args:
            data_summary: Dictionary with data for plotting
            
        Returns:
            List of matplotlib figures for the dashboard
        """
        figures = []
        
        # 1. Class distribution
        if 'labels' in data_summary:
            fig1 = self.plot_class_distribution(data_summary['labels'])
            figures.append(fig1)
        
        # 2. HRV feature distributions
        if 'hrv_df' in data_summary:
            fig2 = self.plot_hrv_feature_distribution(data_summary['hrv_df'])
            figures.append(fig2)
        
        # 3. Prediction performance (if true and predicted labels available)
        if 'y_true' in data_summary and 'y_pred' in data_summary:
            fig3 = self.plot_prediction_performance(data_summary['y_true'], data_summary['y_pred'])
            figures.append(fig3)
        
        # 4. Feature correlation
        if 'features_df' in data_summary:
            fig4 = self.plot_feature_correlation(data_summary['features_df'])
            figures.append(fig4)
        
        # 5. Pipeline summary (if metrics available)
        if 'metrics' in data_summary:
            fig5 = self.plot_pipeline_summary(data_summary['metrics'])
            figures.append(fig5)
        
        logger.info(f"Dashboard created with {len(figures)} figures")
        return figures