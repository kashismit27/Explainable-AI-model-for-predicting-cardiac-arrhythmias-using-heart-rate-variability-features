"""
RR-interval detection module using NeuroKit2 or GQRS
"""

import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy import signal as scipy_signal
import pywt
import logging
from typing import List, Tuple, Union, Optional

logger = logging.getLogger(__name__)

class RRIntervalDetector:
    """
    Class to detect RR intervals from ECG signals using NeuroKit2 or GQRS
    """
    
    def __init__(self, method: str = 'neurokit2'):
        """
        Initialize RRIntervalDetector
        
        Args:
            method: Detection method ('neurokit2' or 'gqrs')
        """
        self.method = method
        if method not in ['neurokit2', 'gqrs']:
            raise ValueError("Method must be 'neurokit2' or 'gqrs'")
    
    def detect_peaks(self, signal: np.ndarray, fs: float) -> Tuple[np.ndarray, dict]:
        """
        Detect R-peaks in ECG signal
        
        Args:
            signal: ECG signal
            fs: Sampling frequency
            
        Returns:
            Tuple of (r_peaks_indices, info_dict)
        """
        if self.method == 'neurokit2':
            return self._detect_peaks_neurokit2(signal, fs)
        elif self.method == 'gqrs':
            return self._detect_peaks_gqrs(signal, fs)
    
    def _detect_peaks_neurokit2(self, signal: np.ndarray, fs: float) -> Tuple[np.ndarray, dict]:
        """
        Detect R-peaks using NeuroKit2
        
        Args:
            signal: ECG signal
            fs: Sampling frequency
            
        Returns:
            Tuple of (r_peaks_indices, info_dict)
        """
        try:
            # Process ECG signal using NeuroKit2
            processed_ecg, info = nk.ecg_process(signal, sampling_rate=fs)
            
            # Extract R-peaks
            r_peaks = nk.ecg_peaks(processed_ecg["ECG_Clean"], sampling_rate=fs)
            r_peaks_indices = r_peaks["ECG_R_Peaks"]
            
            # Clean up any NaN values
            r_peaks_indices = r_peaks_indices[~np.isnan(r_peaks_indices)]
            r_peaks_indices = r_peaks_indices.astype(int)
            
            # Filter out peaks that are out of bounds
            r_peaks_indices = r_peaks_indices[(r_peaks_indices >= 0) & (r_peaks_indices < len(signal))]
            
            return r_peaks_indices, info
            
        except Exception as e:
            logger.error(f"Error in NeuroKit2 peak detection: {e}")
            # Fallback to a simple peak detection method
            return self._simple_peak_detection(signal, fs)
    
    def _detect_peaks_gqrs(self, signal: np.ndarray, fs: float) -> Tuple[np.ndarray, dict]:
        """
        Detect R-peaks using GQRS (mimicked approach since direct access may not be available)
        
        Args:
            signal: ECG signal
            fs: Sampling frequency
            
        Returns:
            Tuple of (r_peaks_indices, info_dict)
        """
        try:
            # Since direct GQRS access may not be available, implement a QRS detection algorithm
            # This is a simplified version that mimics GQRS functionality
            r_peaks_indices = self._simple_qrs_detection(signal, fs)
            info = {"method": "gqrs_mimic"}
            return r_peaks_indices, info
            
        except Exception as e:
            logger.error(f"Error in GQRS mimic peak detection: {e}")
            # Fallback to simple peak detection
            return self._simple_peak_detection(signal, fs)
    
    def _simple_qrs_detection(self, signal: np.ndarray, fs: float) -> np.ndarray:
        """
        Simple QRS detection algorithm mimicking GQRS
        
        Args:
            signal: ECG signal
            fs: Sampling frequency
            
        Returns:
            Array of R-peak indices
        """
        # Bandpass filter (5-15 Hz) to enhance QRS complexes
        nyq = fs / 2.0
        low = 5.0 / nyq
        high = 15.0 / nyq
        b, a = scipy_signal.butter(2, [low, high], btype='band')
        filtered_signal = scipy_signal.filtfilt(b, a, signal)
        
        # Differentiate to highlight QRS slopes
        differentiated = np.diff(filtered_signal, n=2)
        
        # Square the signal to make peaks more prominent
        squared = differentiated ** 2
        
        # Integrate over a window (moving average)
        window_size = int(0.15 * fs)  # 150ms window
        integrated = np.convolve(squared, np.ones(window_size)/window_size, mode='same')
        
        # Find peaks in the processed signal
        peaks, properties = scipy_signal.find_peaks(integrated, height=np.std(integrated)*2, distance=int(0.2*fs))
        
        return peaks
    
    def _simple_peak_detection(self, signal: np.ndarray, fs: float) -> Tuple[np.ndarray, dict]:
        """
        Simple peak detection as fallback
        
        Args:
            signal: ECG signal
            fs: Sampling frequency
            
        Returns:
            Tuple of (r_peaks_indices, info_dict)
        """
        # Apply bandpass filter
        nyq = fs / 2.0
        low = 5.0 / nyq
        high = 15.0 / nyq
        b, a = scipy_signal.butter(2, [low, high], btype='band')
        filtered_signal = scipy_signal.filtfilt(b, a, signal)
        
        # Use scipy find_peaks with appropriate parameters
        peaks, properties = scipy_signal.find_peaks(
            filtered_signal, 
            height=np.std(filtered_signal)*1.5,
            distance=int(0.2 * fs)  # Minimum distance between peaks (200ms)
        )
        
        info = {"method": "simple_peak_detection"}
        return peaks, info
    
    def extract_rr_intervals(self, signal: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract RR intervals from ECG signal
        
        Args:
            signal: ECG signal
            fs: Sampling frequency
            
        Returns:
            Tuple of (rr_intervals in seconds, r_peak_indices)
        """
        # Detect R-peaks
        r_peaks, info = self.detect_peaks(signal, fs)
        
        if len(r_peaks) < 2:
            logger.warning("Not enough R-peaks detected for RR interval calculation")
            return np.array([]), r_peaks
        
        # Calculate RR intervals (time between consecutive R-peaks)
        rr_intervals = np.diff(r_peaks) / fs  # Convert to seconds
        
        # Remove outliers (RR intervals outside physiologically possible range)
        # Normal heart rate range: 30-200 BPM (0.3-2.0 seconds RR interval)
        rr_intervals = rr_intervals[(rr_intervals >= 0.3) & (rr_intervals <= 2.0)]
        
        return rr_intervals, r_peaks
    
    def process_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process an entire dataset to extract RR intervals
        
        Args:
            df: DataFrame with ECG signals
            
        Returns:
            DataFrame with added RR interval information
        """
        logger.info(f"Processing dataset with {len(df)} records for RR interval detection")
        
        # Prepare columns for RR intervals and R peaks
        rr_intervals_list = []
        r_peaks_list = []
        
        for idx in df.index:
            try:
                signal = df.loc[idx, 'preprocessed_signal'] if 'preprocessed_signal' in df.columns else df.loc[idx, 'signal']
                fs = df.loc[idx, 'fs']
                
                # Extract RR intervals
                rr_intervals, r_peaks = self.extract_rr_intervals(signal, fs)
                
                rr_intervals_list.append(rr_intervals)
                r_peaks_list.append(r_peaks)
                
            except Exception as e:
                logger.error(f"Error processing record {df.loc[idx, 'record_name']}: {e}")
                rr_intervals_list.append(np.array([]))
                r_peaks_list.append(np.array([]))
        
        # Add columns to DataFrame
        df['rr_intervals'] = rr_intervals_list
        df['r_peaks'] = r_peaks_list
        
        # Calculate additional metrics
        df['mean_rr'] = df['rr_intervals'].apply(lambda x: np.mean(x) if len(x) > 0 else np.nan)
        df['std_rr'] = df['rr_intervals'].apply(lambda x: np.std(x) if len(x) > 0 else np.nan)
        df['rr_count'] = df['rr_intervals'].apply(len)
        
        logger.info("RR interval detection completed for all records")
        return df
    
    def detect_artifacts(self, rr_intervals: np.ndarray, method: str = 'kubios') -> np.ndarray:
        """
        Detect artifacts in RR intervals using various methods
        
        Args:
            rr_intervals: RR intervals in seconds
            method: Artifact detection method ('kubios', 'hrvpy', etc.)
            
        Returns:
            Boolean array indicating artifact positions
        """
        if len(rr_intervals) < 2:
            return np.array([], dtype=bool)
        
        # Calculate differences between consecutive RR intervals
        diff_rr = np.diff(rr_intervals)
        
        # Create artifact mask
        artifact_mask = np.zeros(len(rr_intervals), dtype=bool)
        
        if method == 'kubios':
            # Kubios-style artifact detection
            # Threshold based on difference from local mean
            for i in range(1, len(rr_intervals)-1):
                local_mean = np.mean(rr_intervals[max(0, i-5):min(len(rr_intervals), i+6)])
                if abs(rr_intervals[i] - local_mean) > 0.3:  # 300ms threshold
                    artifact_mask[i] = True
                elif abs(diff_rr[i-1]) > 0.3:  # Large difference between intervals
                    artifact_mask[i] = True
                    artifact_mask[i+1] = True
        else:
            # Simple threshold-based method
            # Mark intervals that differ significantly from adjacent intervals
            for i in range(1, len(rr_intervals)-1):
                if (abs(diff_rr[i-1]) > 0.25 or  # 250ms threshold
                    abs(diff_rr[i]) > 0.25 or
                    rr_intervals[i] < 0.3 or  # Below 200 BPM
                    rr_intervals[i] > 2.0):   # Above 30 BPM
                    artifact_mask[i] = True
        
        return artifact_mask
    
    def clean_rr_intervals(self, rr_intervals: np.ndarray, method: str = 'kubios') -> np.ndarray:
        """
        Clean RR intervals by removing artifacts
        
        Args:
            rr_intervals: RR intervals in seconds
            method: Artifact detection method
            
        Returns:
            Cleaned RR intervals
        """
        if len(rr_intervals) == 0:
            return rr_intervals
        
        # Detect artifacts
        artifacts = self.detect_artifacts(rr_intervals, method)
        
        # Remove artifacts
        clean_rr = rr_intervals[~artifacts]
        
        return clean_rr