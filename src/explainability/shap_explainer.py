"""
SHAP explainability module for cardiac arrhythmia prediction
Provides per-patient waterfall plots linking decisions to physiology
"""

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import logging
from typing import Dict, List, Tuple, Union, Optional
import warnings

logger = logging.getLogger(__name__)

class SHAPExplainer:
    """
    Class to generate SHAP explanations for cardiac arrhythmia prediction model
    """
    
    def __init__(self):
        """
        Initialize SHAP Explainer
        """
        self.explainer = None
        self.feature_names = None
        self.background_data = None
        self.model = None
        
    def setup_explainer(self, model: xgb.XGBClassifier, 
                       background_data: np.ndarray, 
                       feature_names: List[str] = None):
        """
        Setup SHAP explainer with the trained model and background data
        
        Args:
            model: Trained XGBoost model
            background_data: Background data for SHAP (typically training data)
            feature_names: List of feature names for better interpretation
        """
        logger.info("Setting up SHAP explainer")
        
        self.model = model
        self.background_data = background_data
        self.feature_names = feature_names
        
        # Create SHAP explainer
        # Use TreeExplainer for tree-based models like XGBoost
        self.explainer = shap.TreeExplainer(model)
        
        logger.info("SHAP explainer setup completed")
    
    def explain_instance(self, instance: np.ndarray, 
                        instance_index: int = None,
                        plot: bool = True,
                        patient_id: str = "Patient") -> Dict:
        """
        Generate SHAP explanation for a single instance (patient)
        
        Args:
            instance: Single instance to explain (feature vector)
            instance_index: Index of the instance in the dataset (for reference)
            plot: Whether to generate a visualization
            patient_id: Patient identifier for the plot
            
        Returns:
            Dictionary with SHAP values and explanation details
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not set up. Call setup_explainer first.")
        
        logger.info(f"Generating SHAP explanation for instance {instance_index}")
        
        # Get SHAP values for the instance
        instance = instance.reshape(1, -1)  # Ensure it's 2D
        shap_values = self.explainer.shap_values(instance)
        base_value = self.explainer.expected_value
        
        # Handle multiclass case
        if isinstance(shap_values, list):
            # For multiclass, shap_values is a list of arrays for each class
            # We'll focus on the predicted class
            pred_proba = self.model.predict_proba(instance)[0]
            predicted_class = np.argmax(pred_proba)
            shap_values_single = shap_values[predicted_class][0]
            base_value_single = base_value[predicted_class] if isinstance(base_value, (list, np.ndarray)) else base_value
        else:
            # For binary classification or single output
            shap_values_single = shap_values[0]
            base_value_single = base_value
        
        # Create explanation dictionary
        explanation = {
            'instance_index': instance_index,
            'patient_id': patient_id,
            'shap_values': shap_values_single,
            'base_value': base_value_single,
            'feature_values': instance[0],
            'feature_names': self.feature_names,
            'predicted_class': predicted_class if 'predicted_class' in locals() else None,
            'prediction_proba': pred_proba if 'pred_proba' in locals() else self.model.predict_proba(instance)[0]
        }
        
        if plot:
            self._plot_waterfall(explanation)
        
        return explanation
    
    def explain_dataset(self, X: np.ndarray, 
                       patient_ids: List[str] = None,
                       max_display: int = 20) -> List[Dict]:
        """
        Generate SHAP explanations for multiple instances in the dataset
        
        Args:
            X: Feature matrix for the dataset
            patient_ids: List of patient identifiers
            max_display: Maximum number of features to display in plots
            
        Returns:
            List of explanation dictionaries for each instance
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not set up. Call setup_explainer first.")
        
        logger.info(f"Generating SHAP explanations for {X.shape[0]} instances")
        
        explanations = []
        
        for i in range(X.shape[0]):
            instance = X[i]
            patient_id = patient_ids[i] if patient_ids else f"Patient_{i}"
            
            explanation = self.explain_instance(
                instance, 
                instance_index=i, 
                plot=False,  # Don't plot each one individually
                patient_id=patient_id
            )
            explanations.append(explanation)
        
        logger.info("SHAP explanations generated for all instances")
        return explanations
    
    def _plot_waterfall(self, explanation: Dict):
        """
        Create a waterfall plot for a single explanation
        
        Args:
            explanation: Explanation dictionary from explain_instance
        """
        shap_values = explanation['shap_values']
        base_value = explanation['base_value']
        feature_values = explanation['feature_values']
        feature_names = explanation['feature_names']
        
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(len(shap_values))]
        
        # Create the waterfall plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Sort features by absolute SHAP value
        feature_importance = list(zip(feature_names, shap_values, feature_values))
        feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # Get the top features
        top_features = feature_importance[:len(feature_importance)]  # Use all features
        
        # Prepare data for waterfall plot
        features = [f[0] for f in top_features]
        shap_vals = [f[1] for f in top_features]
        feat_vals = [f[2] for f in top_features]
        
        # Calculate cumulative values for waterfall plot
        cumulative = base_value
        values = [base_value]
        bars = []
        
        for shap_val in shap_vals:
            cumulative += shap_val
            values.append(cumulative)
            bars.append(shap_val)
        
        # Create the plot
        y_pos = np.arange(len(features) + 1)
        
        # Plot base value
        ax.barh(0, values[0], color='lightgray', alpha=0.7, edgecolor='black')
        
        # Plot each SHAP contribution
        for i, (feature, shap_val, feat_val) in enumerate(zip(features, shap_vals, feat_vals)):
            ax.barh(i + 1, shap_val, left=values[i], 
                   color='red' if shap_val < 0 else 'blue', 
                   alpha=0.7, edgecolor='black')
        
        # Add the final prediction value
        ax.barh(len(features) + 1, values[-1] - values[-2], left=values[-2], 
               color='lightgreen', alpha=0.7, edgecolor='black')
        
        # Add value labels
        ax.text(values[0], 0, f'{values[0]:.3f}', ha='center', va='center')
        for i in range(len(bars)):
            if bars[i] != 0:  # Only label non-zero contributions
                val_at_end = values[i] + bars[i]/2
                ax.text(val_at_end, i+1, f'{bars[i]:.3f}', ha='center', va='center')
        ax.text(values[-1], len(features) + 1, f'{values[-1]:.3f}', ha='center', va='center')
        
        # Add feature names
        ax.set_yticks(range(len(features) + 2))
        y_labels = ['Base value'] + features + ['Final prediction']
        ax.set_yticklabels(y_labels)
        
        ax.set_xlabel('Model output')
        ax.set_title(f'SHAP Waterfall Plot for {explanation["patient_id"]}')
        
        # Add grid
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_summary(self, X: np.ndarray, 
                    feature_names: List[str] = None,
                    plot_type: str = "bar",
                    max_display: int = 20):
        """
        Create a summary plot of SHAP values across the dataset
        
        Args:
            X: Feature matrix
            feature_names: List of feature names
            plot_type: Type of plot ('bar', 'dot', 'violin')
            max_display: Maximum number of features to display
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not set up. Call setup_explainer first.")
        
        logger.info("Generating SHAP summary plot")
        
        # Calculate SHAP values for the dataset
        shap_values = self.explainer.shap_values(X[:min(100, X.shape[0])])  # Use subset for efficiency
        
        # Handle multiclass case
        if isinstance(shap_values, list):
            # For multiclass, use values for the first class as an example
            shap_values = shap_values[0]
        
        # Create summary plot
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
        
        shap.summary_plot(
            shap_values, 
            X[:min(100, X.shape[0])], 
            feature_names=feature_names,
            plot_type=plot_type,
            max_display=max_display,
            show=False
        )
        
        plt.title("SHAP Summary Plot - Feature Importance")
        plt.tight_layout()
        plt.show()
    
    def explain_physiology_links(self, explanation: Dict) -> Dict:
        """
        Interpret SHAP values in terms of physiological significance
        
        Args:
            explanation: Explanation dictionary from explain_instance
            
        Returns:
            Dictionary with physiological interpretations
        """
        physio_interpretations = {}
        
        if explanation['feature_names'] is None:
            logger.warning("No feature names available for physiological interpretation")
            return physio_interpretations
        
        # Map feature names to physiological interpretations
        shap_values = explanation['shap_values']
        feature_names = explanation['feature_names']
        feature_values = explanation['feature_values']
        
        for i, (feature_name, shap_val, feat_val) in enumerate(zip(feature_names, shap_values, feature_values)):
            interpretation = self._interpret_physiological_feature(feature_name, shap_val, feat_val)
            if interpretation:
                physio_interpretations[feature_name] = {
                    'shap_value': shap_val,
                    'feature_value': feat_val,
                    'interpretation': interpretation
                }
        
        return physio_interpretations
    
    def _interpret_physiological_feature(self, feature_name: str, shap_value: float, feature_value: float) -> str:
        """
        Provide physiological interpretation for a specific feature
        
        Args:
            feature_name: Name of the feature
            shap_value: SHAP value for this feature
            feature_value: Actual value of the feature
            
        Returns:
            String with physiological interpretation
        """
        # Time-domain HRV features
        if 'rmssd' in feature_name.lower():
            if shap_value > 0:
                return f"High RMSSD ({feature_value:.3f}) increases parasympathetic activity, reducing AF risk"
            else:
                return f"Low RMSSD ({feature_value:.3f}) indicates reduced parasympathetic activity, increasing AF risk"
        
        elif 'sdnn' in feature_name.lower():
            if shap_value > 0:
                return f"High SDNN ({feature_value:.3f}) indicates good HRV, reducing arrhythmia risk"
            else:
                return f"Low SDNN ({feature_value:.3f}) indicates poor HRV, increasing arrhythmia risk"
        
        elif 'pnn50' in feature_name.lower():
            if shap_value > 0:
                return f"High PNN50 ({feature_value:.2f}%) indicates good parasympathetic modulation"
            else:
                return f"Low PNN50 ({feature_value:.2f}%) indicates reduced parasympathetic modulation"
        
        # Frequency-domain features
        elif 'lf_hf_ratio' in feature_name.lower():
            if shap_value > 0:
                return f"High LF/HF ratio ({feature_value:.3f}) indicates sympathetic dominance"
            else:
                return f"Low LF/HF ratio ({feature_value:.3f}) indicates parasympathetic dominance"
        
        elif 'hf' in feature_name.lower() and 'hfn' not in feature_name.lower():
            if shap_value > 0:
                return f"High HF power ({feature_value:.3f}) indicates strong parasympathetic activity"
            else:
                return f"Low HF power ({feature_value:.3f}) indicates reduced parasympathetic activity"
        
        # Nonlinear features
        elif 'sampen' in feature_name.lower():
            if shap_value > 0:
                return f"High Sample Entropy ({feature_value:.3f}) indicates complex HRV patterns"
            else:
                return f"Low Sample Entropy ({feature_value:.3f}) indicates regular/abnormal HRV patterns, often associated with AF"
        
        elif 'sd1' in feature_name.lower():
            if shap_value > 0:
                return f"High SD1 ({feature_value:.3f}) indicates good short-term HRV variability"
            else:
                return f"Low SD1 ({feature_value:.3f}) indicates reduced short-term HRV variability, often seen in arrhythmias"
        
        elif 'sd2' in feature_name.lower():
            if shap_value > 0:
                return f"High SD2 ({feature_value:.3f}) indicates good long-term HRV variability"
            else:
                return f"Low SD2 ({feature_value:.3f}) indicates reduced long-term HRV variability"
        
        # Morphology features
        elif 'qt_interval' in feature_name.lower():
            if shap_value > 0:
                return f"Long QT interval ({feature_value:.3f}s) increases arrhythmia risk"
            else:
                return f"Normal QT interval ({feature_value:.3f}s) reduces arrhythmia risk"
        
        elif 'qrs_duration' in feature_name.lower():
            if shap_value > 0:
                return f"Long QRS duration ({feature_value:.3f}s) indicates conduction abnormalities"
            else:
                return f"Normal QRS duration ({feature_value:.3f}s) indicates normal conduction"
        
        # Return empty string if no specific interpretation
        return ""
    
    def generate_report(self, explanations: List[Dict], 
                       patient_ids: List[str] = None) -> pd.DataFrame:
        """
        Generate a comprehensive SHAP interpretation report
        
        Args:
            explanations: List of explanation dictionaries
            patient_ids: List of patient identifiers
            
        Returns:
            DataFrame with SHAP interpretation report
        """
        logger.info("Generating SHAP interpretation report")
        
        report_data = []
        
        for i, explanation in enumerate(explanations):
            patient_id = patient_ids[i] if patient_ids else f"Patient_{i}"
            
            # Get physiological interpretations
            physio_interps = self.explain_physiology_links(explanation)
            
            # Get top contributing features
            if len(explanation['shap_values']) > 0:
                top_idx = np.argsort(np.abs(explanation['shap_values']))[-3:]  # Top 3 features
                top_features = [(explanation['feature_names'][idx] if explanation['feature_names'] else f"Feature_{idx}", 
                                explanation['shap_values'][idx], 
                                explanation['feature_values'][idx]) for idx in top_idx]
            else:
                top_features = []
            
            # Add to report
            report_row = {
                'patient_id': patient_id,
                'predicted_class': explanation.get('predicted_class', 'Unknown'),
                'prediction_confidence': np.max(explanation.get('prediction_proba', [0])),
                'base_value': explanation['base_value'],
                'top_feature_1': top_features[0][0] if len(top_features) > 0 else 'None',
                'top_feature_1_shap': top_features[0][1] if len(top_features) > 0 else 0,
                'top_feature_1_value': top_features[0][2] if len(top_features) > 0 else 0,
                'top_feature_2': top_features[1][0] if len(top_features) > 1 else 'None',
                'top_feature_2_shap': top_features[1][1] if len(top_features) > 1 else 0,
                'top_feature_2_value': top_features[1][2] if len(top_features) > 1 else 0,
                'top_feature_3': top_features[2][0] if len(top_features) > 2 else 'None',
                'top_feature_3_shap': top_features[2][1] if len(top_features) > 2 else 0,
                'top_feature_3_value': top_features[2][2] if len(top_features) > 2 else 0,
            }
            
            report_data.append(report_row)
        
        report_df = pd.DataFrame(report_data)
        logger.info(f"SHAP interpretation report generated for {len(report_data)} patients")
        
        return report_df
    
    def plot_cohort_analysis(self, X: np.ndarray, y_true: np.ndarray = None,
                            feature_names: List[str] = None):
        """
        Perform cohort analysis using SHAP values
        
        Args:
            X: Feature matrix
            y_true: True labels (optional)
            feature_names: List of feature names
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not set up. Call setup_explainer first.")
        
        logger.info("Performing SHAP cohort analysis")
        
        # Calculate SHAP values for a sample of the data (for efficiency)
        sample_size = min(200, X.shape[0])
        X_sample = X[:sample_size]
        shap_values = self.explainer.shap_values(X_sample)
        
        # Handle multiclass case
        if isinstance(shap_values, list):
            # Use the first class for demonstration
            shap_values = shap_values[0]
        
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
        
        # Create cohort analysis plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. SHAP summary plot
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, 
                         show=False, plot_size=(6, 4))
        axes[0, 0].set_title("SHAP Summary - Feature Importance")
        
        # 2. Dependence plot for the most important feature
        if X_sample.shape[1] > 0:
            most_important_idx = np.argsort(np.mean(np.abs(shap_values), axis=0))[-1]
            shap.plots.scatter(shap_values[:, most_important_idx], ax=axes[0, 1], show=False)
            axes[0, 1].set_title(f"Dependence Plot - {feature_names[most_important_idx]}")
        
        # 3. Bar plot of mean absolute SHAP values
        mean_shap = np.mean(np.abs(shap_values), axis=0)
        top_features_idx = np.argsort(mean_shap)[-10:]  # Top 10 features
        axes[1, 0].barh(range(len(top_features_idx)), mean_shap[top_features_idx])
        axes[1, 0].set_yticks(range(len(top_features_idx)))
        axes[1, 0].set_yticklabels([feature_names[i] for i in top_features_idx])
        axes[1, 0].set_xlabel("Mean |SHAP Value|")
        axes[1, 0].set_title("Top 10 Features by Mean Absolute SHAP Value")
        
        # 4. Decision plot showing how features push predictions
        if shap_values.shape[0] > 0:
            shap.decision_plot(self.explainer.expected_value, shap_values[:10], 
                             X_sample[:10], show=False, ax=axes[1, 1])
            axes[1, 1].set_title("SHAP Decision Plot (First 10 Samples)")
        
        plt.tight_layout()
        plt.show()
        
        logger.info("Cohort analysis plots generated")