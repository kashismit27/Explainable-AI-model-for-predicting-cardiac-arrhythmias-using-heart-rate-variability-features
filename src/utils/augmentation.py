"""
Physiological noise augmentation and SMOTE implementation for cardiac arrhythmia prediction
"""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from scipy import signal as scipy_signal
import logging
from typing import Tuple, Union, Optional

logger = logging.getLogger(__name__)

class PhysiologicalAugmentation:
    """
    Class to handle SMOTE and physiological noise augmentation for class imbalance
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize PhysiologicalAugmentation
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.scaler = StandardScaler()
    
    def apply_smote(self, X: np.ndarray, y: np.ndarray, sampling_strategy: str = 'auto') -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply SMOTE to balance the dataset
        
        Args:
            X: Feature matrix
            y: Labels
            sampling_strategy: Strategy for SMOTE ('auto', 'minority', or dict)
            
        Returns:
            Tuple of (X_resampled, y_resampled)
        """
        logger.info(f"Applying SMOTE with strategy: {sampling_strategy}")
        
        # Standardize features before applying SMOTE
        X_scaled = self.scaler.fit_transform(X)
        
        # Apply SMOTE
        smote = SMOTE(sampling_strategy=sampling_strategy, random_state=self.random_state, n_jobs=-1)
        X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
        
        # Inverse transform to original scale
        X_resampled = self.scaler.inverse_transform(X_resampled)
        
        logger.info(f"Original dataset shape: {X.shape}, Resampled shape: {X_resampled.shape}")
        logger.info(f"Original label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
        logger.info(f"Resampled label distribution: {dict(zip(*np.unique(y_resampled, return_counts=True)))}")
        
        return X_resampled, y_resampled
    
    def physiological_noise_augmentation(self, signal: np.ndarray, fs: float, 
                                       noise_type: str = 'all', 
                                       noise_level: float = 0.05) -> np.ndarray:
        """
        Add physiological noise to ECG signals to augment data
        
        Args:
            signal: Original ECG signal
            fs: Sampling frequency
            noise_type: Type of noise to add ('baseline_wander', 'muscle_artifact', 'electrode_motion', 'all')
            noise_level: Level of noise to add (0.0 to 1.0)
            
        Returns:
            Augmented signal with added noise
        """
        augmented_signal = signal.copy()
        
        if noise_type in ['baseline_wander', 'all']:
            # Add baseline wander (0.1-0.5 Hz)
            augmented_signal = self._add_baseline_wander(augmented_signal, fs, noise_level)
        
        if noise_type in ['muscle_artifact', 'all']:
            # Add muscle artifact (EMG-like noise)
            augmented_signal = self._add_muscle_artifact(augmented_signal, fs, noise_level)
        
        if noise_type in ['electrode_motion', 'all']:
            # Add electrode motion artifact
            augmented_signal = self._add_electrode_motion(augmented_signal, fs, noise_level)
        
        # Add white Gaussian noise
        augmented_signal = self._add_white_noise(augmented_signal, noise_level)
        
        return augmented_signal
    
    def _add_baseline_wander(self, signal: np.ndarray, fs: float, noise_level: float) -> np.ndarray:
        """
        Add baseline wander to signal (low frequency drift)
        
        Args:
            signal: Original signal
            fs: Sampling frequency
            noise_level: Level of noise
            
        Returns:
            Signal with added baseline wander
        """
        # Generate low frequency baseline wander (0.1-0.5 Hz)
        duration = len(signal) / fs
        time = np.linspace(0, duration, len(signal))
        
        # Multiple low frequency components to simulate realistic baseline wander
        freqs = [0.1, 0.2, 0.3]  # Hz
        wander = np.zeros_like(time)
        
        for freq in freqs:
            phase = np.random.uniform(0, 2*np.pi)
            amplitude = noise_level * 0.1 * np.random.uniform(0.5, 1.5)
            wander += amplitude * np.sin(2 * np.pi * freq * time + phase)
        
        return signal + wander
    
    def _add_muscle_artifact(self, signal: np.ndarray, fs: float, noise_level: float) -> np.ndarray:
        """
        Add muscle artifact (EMG-like) noise to signal
        
        Args:
            signal: Original signal
            fs: Sampling frequency
            noise_level: Level of noise
            
        Returns:
            Signal with added muscle artifact
        """
        # Generate high frequency noise (20-50 Hz) similar to EMG
        duration = len(signal) / fs
        time = np.linspace(0, duration, len(signal))
        
        # Use filtered white noise to simulate muscle activity
        white_noise = np.random.normal(0, 1, len(signal))
        
        # Bandpass filter to get muscle artifact frequency range (20-50 Hz)
        nyq = fs / 2.0
        low = 20.0 / nyq
        high = 50.0 / nyq
        b, a = scipy_signal.butter(4, [low, high], btype='band')
        muscle_noise = scipy_signal.filtfilt(b, a, white_noise)
        
        # Scale the noise
        scale_factor = noise_level * 0.05 * np.std(signal) / np.std(muscle_noise) if np.std(muscle_noise) > 0 else 0
        muscle_noise = scale_factor * muscle_noise
        
        return signal + muscle_noise
    
    def _add_electrode_motion(self, signal: np.ndarray, fs: float, noise_level: float) -> np.ndarray:
        """
        Add electrode motion artifact to signal
        
        Args:
            signal: Original signal
            fs: Sampling frequency
            noise_level: Level of noise
            
        Returns:
            Signal with added electrode motion artifact
        """
        # Simulate electrode motion as low frequency high amplitude noise
        duration = len(signal) / fs
        time = np.linspace(0, duration, len(signal))
        
        # Low frequency oscillation with random characteristics
        freq = np.random.uniform(0.5, 2.0)  # 0.5-2 Hz
        phase = np.random.uniform(0, 2*np.pi)
        amplitude = noise_level * 0.2 * np.random.uniform(0.5, 1.0) * np.std(signal)
        
        motion_artifact = amplitude * np.sin(2 * np.pi * freq * time + phase)
        
        # Add some random spikes to simulate contact issues
        spike_prob = 0.01  # 1% chance of spike per sample
        spike_positions = np.random.random(len(signal)) < spike_prob
        spike_amplitude = noise_level * 0.3 * np.std(signal)
        motion_artifact[spike_positions] += np.random.uniform(-spike_amplitude, spike_amplitude, np.sum(spike_positions))
        
        return signal + motion_artifact
    
    def _add_white_noise(self, signal: np.ndarray, noise_level: float) -> np.ndarray:
        """
        Add white Gaussian noise to signal
        
        Args:
            signal: Original signal
            noise_level: Level of noise (relative to signal power)
            
        Returns:
            Signal with added white noise
        """
        # Calculate signal power and add appropriate noise
        signal_power = np.mean(signal ** 2)
        noise_power = noise_level * signal_power
        noise = np.random.normal(0, np.sqrt(noise_power), len(signal))
        
        return signal + noise
    
    def augment_rr_intervals(self, rr_intervals: np.ndarray, 
                           augmentation_factor: float = 0.5,
                           noise_level: float = 0.02) -> np.ndarray:
        """
        Augment RR intervals with physiological noise
        
        Args:
            rr_intervals: Original RR intervals
            augmentation_factor: Proportion of intervals to augment
            noise_level: Level of noise to add
            
        Returns:
            Augmented RR intervals
        """
        if len(rr_intervals) == 0:
            return rr_intervals
        
        augmented_rr = rr_intervals.copy()
        
        # Determine how many intervals to augment
        n_augment = int(len(rr_intervals) * augmentation_factor)
        
        if n_augment > 0:
            # Randomly select intervals to augment
            augment_indices = np.random.choice(len(rr_intervals), n_augment, replace=False)
            
            # Add small noise to selected intervals
            noise = np.random.normal(0, noise_level, n_augment)
            augmented_rr[augment_indices] += noise
            
            # Ensure intervals remain physiologically reasonable
            augmented_rr = np.clip(augmented_rr, 0.3, 2.0)  # 30-200 BPM range
        
        return augmented_rr
    
    def augment_dataset(self, df: pd.DataFrame, target_column: str = 'labels') -> pd.DataFrame:
        """
        Augment the entire dataset with both SMOTE and physiological noise
        
        Args:
            df: DataFrame with ECG data
            target_column: Name of the target column for SMOTE
            
        Returns:
            Augmented DataFrame
        """
        logger.info("Starting dataset augmentation with SMOTE and physiological noise")
        
        # Create a copy of the dataset
        augmented_df = df.copy()
        
        # First, apply physiological noise augmentation to existing records
        logger.info("Applying physiological noise augmentation to existing records")
        augmented_records = []
        
        for idx in df.index:
            original_record = df.loc[idx].copy()
            
            # Augment the signal with physiological noise
            if 'preprocessed_signal' in df.columns:
                signal = original_record['preprocessed_signal']
            else:
                signal = original_record['signal']
                
            fs = original_record['fs']
            
            # Create multiple augmented versions of each record
            n_augmented = 2  # Number of augmented versions per original record
            for i in range(n_augmented):
                augmented_signal = self.physiological_noise_augmentation(signal, fs)
                
                new_record = original_record.copy()
                new_record['preprocessed_signal'] = augmented_signal
                new_record['record_name'] = f"{original_record['record_name']}_aug_{i}"
                new_record['is_augmented'] = True
                
                # If RR intervals exist, augment them too
                if 'rr_intervals' in original_record and len(original_record['rr_intervals']) > 0:
                    augmented_rr = self.augment_rr_intervals(original_record['rr_intervals'])
                    new_record['rr_intervals'] = augmented_rr
                
                augmented_records.append(new_record)
        
        # Add augmented records to the dataset
        if augmented_records:
            augmented_df = pd.concat([augmented_df, pd.DataFrame(augmented_records)], ignore_index=True)
        
        logger.info(f"Dataset augmented. Original size: {len(df)}, Augmented size: {len(augmented_df)}")
        
        return augmented_df
    
    def balance_dataset_with_smote(self, X: np.ndarray, y: np.ndarray, 
                                 sampling_strategy: Union[str, dict] = 'auto') -> Tuple[np.ndarray, np.ndarray]:
        """
        Balance dataset using SMOTE
        
        Args:
            X: Feature matrix
            y: Labels
            sampling_strategy: SMOTE sampling strategy
            
        Returns:
            Balanced feature matrix and labels
        """
        return self.apply_smote(X, y, sampling_strategy)
    
    def complete_augmentation_pipeline(self, df: pd.DataFrame, 
                                     feature_columns: list, 
                                     target_column: str = 'labels',
                                     apply_smote: bool = True) -> pd.DataFrame:
        """
        Complete augmentation pipeline: physiological noise augmentation + SMOTE
        
        Args:
            df: Input DataFrame
            feature_columns: List of feature column names to use for SMOTE
            target_column: Target column name
            apply_smote: Whether to apply SMOTE after physiological augmentation
            
        Returns:
            Fully augmented DataFrame
        """
        logger.info("Starting complete augmentation pipeline")
        
        # First, apply physiological noise augmentation
        augmented_df = self.augment_dataset(df, target_column)
        
        if apply_smote and len(feature_columns) > 0:
            # Prepare features for SMOTE
            X = augmented_df[feature_columns].values
            y = augmented_df[target_column].values
            
            # Apply SMOTE
            X_balanced, y_balanced = self.balance_dataset_with_smote(X, y)
            
            # Update the DataFrame with balanced data
            # Note: This creates a new DataFrame with synthetic samples
            balanced_df = pd.DataFrame(X_balanced, columns=feature_columns)
            balanced_df[target_column] = y_balanced
            balanced_df['is_synthetic'] = True  # Mark synthetic samples
            
            logger.info("Complete augmentation pipeline finished")
            return balanced_df
        
        logger.info("Physiological augmentation completed (SMOTE skipped)")
        return augmented_df