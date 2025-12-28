"""
Data loading and preprocessing module for cardiac arrhythmia prediction pipeline
Handles CPSC 2018 and PTB-XL datasets
"""

import os
import numpy as np
import pandas as pd
import wfdb
from pathlib import Path
import logging
from typing import Tuple, Dict, List, Optional

logger = logging.getLogger(__name__)

class DataLoader:
    """
    Class to handle loading and preprocessing of cardiac arrhythmia datasets
    """
    
    def __init__(self, cpsc_path: Optional[str] = None, ptb_xl_path: Optional[str] = None):
        """
        Initialize DataLoader
        
        Args:
            cpsc_path: Path to CPSC 2018 dataset
            ptb_xl_path: Path to PTB-XL dataset
        """
        self.cpsc_path = cpsc_path
        self.ptb_xl_path = ptb_xl_path
        self.cpsc_records = []
        self.ptb_xl_records = []
        
    def load_cpsc_dataset(self, path: Optional[str] = None) -> pd.DataFrame:
        """
        Load CPSC 2018 dataset
        
        Args:
            path: Path to CPSC 2018 dataset (if not provided in __init__)
            
        Returns:
            DataFrame containing ECG signals and labels
        """
        path = path or self.cpsc_path
        
        if not path:
            logger.warning("CPSC 2018 path not provided. Creating mock dataset for demonstration.")
            return self._create_mock_cpsc_data()
        
        logger.info(f"Loading CPSC 2018 dataset from {path}")
        
        # Placeholder for actual dataset loading logic
        # Actual implementation would involve:
        # 1. Reading records from the dataset directory
        # 2. Extracting signals and annotations
        # 3. Preprocessing and normalizing signals
        records = []
        
        try:
            # Walk through the dataset directory
            for root, dirs, files in os.walk(path):
                for file in files:
                    if file.endswith('.hea'):  # Header file for WFDB
                        record_name = file.replace('.hea', '')
                        record_path = os.path.join(root, record_name)
                        
                        try:
                            # Load the record
                            record = wfdb.rdrecord(record_path)
                            signal = record.p_signal[:, 0] if record.p_signal.shape[1] > 0 else record.p_signal.flatten()
                            
                            # Extract annotations if available
                            ann_path = record_path.replace('.hea', '.atr')
                            if os.path.exists(ann_path):
                                annotation = wfdb.rdann(ann_path, 'atr')
                                # Process annotations to get rhythm labels
                                labels = self._process_annotations(annotation, record.fs)
                            else:
                                labels = np.zeros(len(signal))
                            
                            records.append({
                                'record_name': record_name,
                                'signal': signal,
                                'fs': record.fs,
                                'labels': labels,
                                'dataset': 'CPSC2018'
                            })
                            
                        except Exception as e:
                            logger.warning(f"Error loading record {record_name}: {e}")
                            continue
            
            # Convert to DataFrame
            df = pd.DataFrame(records)
            logger.info(f"Loaded {len(df)} records from CPSC 2018 dataset")
            return df
            
        except Exception as e:
            logger.error(f"Error loading CPSC 2018 dataset: {e}")
            logger.warning("Creating mock CPSC 2018 dataset for demonstration")
            return self._create_mock_cpsc_data()
    
    def load_ptb_xl_dataset(self, path: Optional[str] = None) -> pd.DataFrame:
        """
        Load PTB-XL dataset
        
        Args:
            path: Path to PTB-XL dataset (if not provided in __init__)
            
        Returns:
            DataFrame containing ECG signals and labels
        """
        path = path or self.ptb_xl_path
        
        if not path:
            logger.warning("PTB-XL path not provided. Creating mock dataset for demonstration.")
            return self._create_mock_ptb_xl_data()
        
        logger.info(f"Loading PTB-XL dataset from {path}")
        
        # Placeholder for actual dataset loading logic
        records = []
        
        try:
            # Load PTB-XL dataset metadata
            scp_codes_path = os.path.join(path, 'scp_statements.csv')
            if os.path.exists(scp_codes_path):
                scp_codes = pd.read_csv(scp_codes_path)
            
            # Load records metadata
            records_path = os.path.join(path, 'ptbxl_database.csv')
            if os.path.exists(records_path):
                records_meta = pd.read_csv(records_path, index_col='ecg_id')
            
            # Process each record
            for idx, row in records_meta.iterrows():
                try:
                    # Construct file path
                    folder = row['folder']
                    filename = os.path.join(path, folder, str(idx))
                    
                    # Load the record
                    record = wfdb.rdrecord(filename)
                    signal = record.p_signal[:, 0] if record.p_signal.shape[1] > 0 else record.p_signal.flatten()
                    
                    # Get labels from metadata
                    labels = self._extract_ptb_xl_labels(row)
                    
                    records.append({
                        'record_name': str(idx),
                        'signal': signal,
                        'fs': record.fs,
                        'labels': labels,
                        'dataset': 'PTBXL'
                    })
                    
                except Exception as e:
                    logger.warning(f"Error loading PTB-XL record {idx}: {e}")
                    continue
            
            # Convert to DataFrame
            df = pd.DataFrame(records)
            logger.info(f"Loaded {len(df)} records from PTB-XL dataset")
            return df
            
        except Exception as e:
            logger.error(f"Error loading PTB-XL dataset: {e}")
            logger.warning("Creating mock PTB-XL dataset for demonstration")
            return self._create_mock_ptb_xl_data()
    
    def _process_annotations(self, annotation, fs: float) -> np.ndarray:
        """
        Process WFDB annotations to extract rhythm labels
        
        Args:
            annotation: WFDB annotation object
            fs: Sampling frequency
            
        Returns:
            Array of rhythm labels aligned with signal
        """
        # Placeholder implementation
        # In reality, this would map annotation symbols to rhythm classes
        labels = np.zeros(int(len(annotation.sample) * fs / annotation.fs))
        return labels
    
    def _extract_ptb_xl_labels(self, row: pd.Series) -> np.ndarray:
        """
        Extract labels from PTB-XL metadata row
        
        Args:
            row: Row from PTB-XL metadata
            
        Returns:
            Array of rhythm labels
        """
        # Placeholder implementation
        # In reality, this would extract rhythm labels from the metadata
        labels = np.zeros(1000)  # Placeholder
        return labels
    
    def _create_mock_cpsc_data(self) -> pd.DataFrame:
        """
        Create mock CPSC 2018 data for demonstration purposes
        
        Returns:
            DataFrame with mock ECG data
        """
        logger.info("Creating mock CPSC 2018 dataset")
        
        # Generate mock data
        n_records = 100
        records = []
        
        for i in range(n_records):
            # Generate mock ECG signal (simplified)
            duration = 10  # 10 seconds
            fs = 500  # 500 Hz sampling frequency
            time = np.arange(0, duration, 1/fs)
            
            # Create a simplified ECG-like signal
            signal = self._generate_mock_ecg_signal(len(time))
            
            # Create mock labels (0: Normal, 1: AF, 2: PVC, 3: Other)
            labels = np.random.choice([0, 1, 2, 3], size=len(signal), p=[0.7, 0.15, 0.05, 0.1])
            
            records.append({
                'record_name': f'CPS2018_{i:04d}',
                'signal': signal,
                'fs': fs,
                'labels': labels,
                'dataset': 'CPSC2018'
            })
        
        df = pd.DataFrame(records)
        logger.info(f"Created mock CPSC 2018 dataset with {len(df)} records")
        return df
    
    def _create_mock_ptb_xl_data(self) -> pd.DataFrame:
        """
        Create mock PTB-XL data for demonstration purposes
        
        Returns:
            DataFrame with mock ECG data
        """
        logger.info("Creating mock PTB-XL dataset")
        
        # Generate mock data
        n_records = 100
        records = []
        
        for i in range(n_records):
            # Generate mock ECG signal (simplified)
            duration = 10  # 10 seconds
            fs = 500  # 500 Hz sampling frequency
            time = np.arange(0, duration, 1/fs)
            
            # Create a simplified ECG-like signal
            signal = self._generate_mock_ecg_signal(len(time))
            
            # Create mock labels (0: Normal, 1: AF, 2: PVC, 3: Other)
            labels = np.random.choice([0, 1, 2, 3], size=len(signal), p=[0.65, 0.15, 0.05, 0.15])
            
            records.append({
                'record_name': f'PTBXL_{i:04d}',
                'signal': signal,
                'fs': fs,
                'labels': labels,
                'dataset': 'PTBXL'
            })
        
        df = pd.DataFrame(records)
        logger.info(f"Created mock PTB-XL dataset with {len(df)} records")
        return df
    
    def _generate_mock_ecg_signal(self, length: int) -> np.ndarray:
        """
        Generate a mock ECG-like signal
        
        Args:
            length: Length of the signal
            
        Returns:
            Mock ECG signal
        """
        # Create a simplified ECG signal with P, QRS, T waves
        time = np.linspace(0, 10, length)
        
        # Generate a basic ECG-like signal with some noise
        signal = np.zeros_like(time)
        
        # Add heartbeats
        heart_rate = 70  # beats per minute
        heartbeat_period = 60 / heart_rate  # seconds per beat
        
        for i in range(int(len(time) * heart_rate / 60)):
            start_time = i * heartbeat_period
            start_idx = int(start_time * len(time) / 10)
            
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
        baseline_wander = 0.05 * np.sin(2 * np.pi * 0.1 * time)
        noise = np.random.normal(0, 0.02, len(signal))
        
        signal = signal + baseline_wander + noise
        
        return signal
    
    def preprocess_signal(self, signal: np.ndarray, fs: float = 500) -> np.ndarray:
        """
        Preprocess ECG signal (filtering, normalization)
        
        Args:
            signal: Raw ECG signal
            fs: Sampling frequency
            
        Returns:
            Preprocessed signal
        """
        from scipy import signal as scipy_signal
        
        # Apply bandpass filter (0.5 - 40 Hz)
        low_freq = 0.5
        high_freq = 40.0
        nyquist = fs / 2
        low = low_freq / nyquist
        high = high_freq / nyquist
        
        b, a = scipy_signal.butter(3, [low, high], btype='band')
        filtered_signal = scipy_signal.filtfilt(b, a, signal)
        
        # Normalize signal
        normalized_signal = (filtered_signal - np.mean(filtered_signal)) / np.std(filtered_signal)
        
        return normalized_signal
    
    def load_and_preprocess(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load and preprocess both datasets
        
        Returns:
            Tuple of (cpsc_data, ptb_xl_data) DataFrames
        """
        logger.info("Loading and preprocessing datasets...")
        
        # Load datasets
        cpsc_data = self.load_cpsc_dataset()
        ptb_xl_data = self.load_ptb_xl_dataset()
        
        # Preprocess signals
        logger.info("Preprocessing signals...")
        for df, dataset_name in [(cpsc_data, 'CPSC2018'), (ptb_xl_data, 'PTBXL')]:
            for idx in df.index:
                signal = df.loc[idx, 'signal']
                fs = df.loc[idx, 'fs']
                
                # Preprocess the signal
                preprocessed_signal = self.preprocess_signal(signal, fs)
                df.at[idx, 'preprocessed_signal'] = preprocessed_signal
        
        logger.info("Dataset loading and preprocessing completed")
        return cpsc_data, ptb_xl_data