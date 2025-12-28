"""
Morphology feature extraction module for cardiac arrhythmia prediction
Extracts QRS and QT metrics from ECG signals
"""

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
import pywt
from sklearn.preprocessing import StandardScaler
import logging
from typing import Dict, List, Tuple, Union, Optional

logger = logging.getLogger(__name__)

class MorphologyFeatureExtractor:
    """
    Class to extract ECG morphology features (QRS, QT metrics) from ECG signals
    """
    
    def __init__(self):
        """
        Initialize MorphologyFeatureExtractor
        """
        self.scaler = StandardScaler()
    
    def extract_all_morphology_features(self, signal: np.ndarray, r_peaks: np.ndarray, fs: float) -> Dict[str, float]:
        """
        Extract all morphology features from ECG signal
        
        Args:
            signal: ECG signal
            r_peaks: R-peak indices
            fs: Sampling frequency
            
        Returns:
            Dictionary of morphology features
        """
        if len(r_peaks) < 2 or len(signal) == 0:
            return self._get_default_morphology_features()
        
        features = {}
        
        # QRS complex features
        qrs_features = self._extract_qrs_features(signal, r_peaks, fs)
        features.update(qrs_features)
        
        # QT interval features
        qt_features = self._extract_qt_features(signal, r_peaks, fs)
        features.update(qt_features)
        
        # P and T wave features
        p_t_features = self._extract_p_t_features(signal, r_peaks, fs)
        features.update(p_t_features)
        
        # QRS morphology complexity
        complexity_features = self._extract_complexity_features(signal, r_peaks, fs)
        features.update(complexity_features)
        
        return features
    
    def _get_default_morphology_features(self) -> Dict[str, float]:
        """
        Return default morphology feature values when not enough data is available
        
        Returns:
            Dictionary of default feature values
        """
        return {
            # QRS features
            'qrs_duration_mean': 0.0, 'qrs_duration_std': 0.0,
            'qrs_amplitude_mean': 0.0, 'qrs_amplitude_std': 0.0,
            'qrs_area_mean': 0.0, 'qrs_area_std': 0.0,
            
            # QT features
            'qt_interval_mean': 0.0, 'qt_interval_std': 0.0,
            'qtc_interval_mean': 0.0, 'qtc_interval_std': 0.0,
            'qt_dispersion': 0.0,
            
            # P and T wave features
            'p_wave_amplitude_mean': 0.0, 't_wave_amplitude_mean': 0.0,
            'p_wave_duration_mean': 0.0, 't_wave_duration_mean': 0.0,
            't_wave_inversion_ratio': 0.0,
            
            # Complexity features
            'qrs_complexity': 0.0, 'qrs_symmetry': 0.0,
            'wavelet_energy': 0.0, 'spectral_entropy': 0.0
        }
    
    def _extract_qrs_features(self, signal: np.ndarray, r_peaks: np.ndarray, fs: float) -> Dict[str, float]:
        """
        Extract QRS complex features
        
        Args:
            signal: ECG signal
            r_peaks: R-peak indices
            fs: Sampling frequency
            
        Returns:
            Dictionary of QRS features
        """
        features = {
            'qrs_duration_mean': 0.0, 'qrs_duration_std': 0.0,
            'qrs_amplitude_mean': 0.0, 'qrs_amplitude_std': 0.0,
            'qrs_area_mean': 0.0, 'qrs_area_std': 0.0
        }
        
        if len(r_peaks) < 2:
            return features
        
        try:
            qrs_durations = []
            qrs_amplitudes = []
            qrs_areas = []
            
            # Define window around R peaks to extract QRS complex
            qrs_window_before = int(0.08 * fs)  # 80ms before R peak
            qrs_window_after = int(0.08 * fs)   # 80ms after R peak
            
            for r_peak in r_peaks:
                start_idx = max(0, r_peak - qrs_window_before)
                end_idx = min(len(signal), r_peak + qrs_window_after)
                
                if end_idx > start_idx:
                    qrs_segment = signal[start_idx:end_idx]
                    
                    # QRS duration (simplified as the window size for now)
                    qrs_durations.append((end_idx - start_idx) / fs)
                    
                    # QRS amplitude (peak-to-peak)
                    qrs_amplitudes.append(np.max(qrs_segment) - np.min(qrs_segment))
                    
                    # QRS area (integrated absolute area)
                    qrs_areas.append(np.trapz(np.abs(qrs_segment), dx=1/fs))
            
            if qrs_durations:
                features['qrs_duration_mean'] = np.mean(qrs_durations)
                features['qrs_duration_std'] = np.std(qrs_durations)
            
            if qrs_amplitudes:
                features['qrs_amplitude_mean'] = np.mean(qrs_amplitudes)
                features['qrs_amplitude_std'] = np.std(qrs_amplitudes)
            
            if qrs_areas:
                features['qrs_area_mean'] = np.mean(qrs_areas)
                features['qrs_area_std'] = np.std(qrs_areas)
                
        except Exception as e:
            logger.warning(f"Error in QRS feature extraction: {e}")
        
        return features
    
    def _extract_qt_features(self, signal: np.ndarray, r_peaks: np.ndarray, fs: float) -> Dict[str, float]:
        """
        Extract QT interval features
        
        Args:
            signal: ECG signal
            r_peaks: R-peak indices
            fs: Sampling frequency
            
        Returns:
            Dictionary of QT features
        """
        features = {
            'qt_interval_mean': 0.0, 'qt_interval_std': 0.0,
            'qtc_interval_mean': 0.0, 'qtc_interval_std': 0.0,
            'qt_dispersion': 0.0
        }
        
        if len(r_peaks) < 2:
            return features
        
        try:
            qt_intervals = []
            
            # For each R peak, find the corresponding T wave end
            for i in range(len(r_peaks) - 1):
                r_peak_current = r_peaks[i]
                r_peak_next = r_peaks[i + 1]
                
                # Search for T wave between current R peak and next R peak
                t_wave_search_start = r_peak_current + int(0.15 * fs)  # 150ms after R peak
                t_wave_search_end = min(r_peak_next - int(0.05 * fs), len(signal))  # 50ms before next R peak
                
                if t_wave_search_start < t_wave_search_end:
                    # Find T wave end (where signal returns to baseline)
                    segment = signal[t_wave_search_start:t_wave_search_end]
                    
                    # Find T wave end by looking for return to baseline
                    baseline = np.median(np.concatenate([
                        signal[max(0, r_peak_current - int(0.05 * fs)):r_peak_current],
                        signal[r_peak_next:min(len(signal), r_peak_next + int(0.05 * fs))]
                    ]))
                    
                    # Find where signal returns to baseline after T wave peak
                    t_wave_region = signal[t_wave_search_start:t_wave_search_end]
                    t_peak_idx = np.argmax(np.abs(t_wave_region - baseline)) if len(t_wave_region) > 0 else 0
                    
                    # Simple estimation of T wave end
                    qt_end = t_wave_search_start + t_peak_idx + int(0.05 * fs)
                    qt_end = min(qt_end, t_wave_search_end)
                    
                    # Calculate QT interval
                    qt_interval = (qt_end - r_peak_current) / fs
                    qt_intervals.append(qt_interval)
            
            if qt_intervals:
                features['qt_interval_mean'] = np.mean(qt_intervals)
                features['qt_interval_std'] = np.std(qt_intervals)
                
                # Calculate corrected QT interval (QTc) using Bazett's formula
                rr_intervals = np.diff(r_peaks) / fs
                if len(rr_intervals) > 0:
                    mean_rr = np.mean(rr_intervals)
                    qtc_intervals = [qt / np.sqrt(mean_rr) for qt in qt_intervals]
                    features['qtc_interval_mean'] = np.mean(qtc_intervals)
                    features['qtc_interval_std'] = np.std(qtc_intervals)
                
                # QT dispersion (variability of QT intervals)
                features['qt_dispersion'] = np.std(qt_intervals) if len(qt_intervals) > 1 else 0.0
                
        except Exception as e:
            logger.warning(f"Error in QT feature extraction: {e}")
        
        return features
    
    def _extract_p_t_features(self, signal: np.ndarray, r_peaks: np.ndarray, fs: float) -> Dict[str, float]:
        """
        Extract P wave and T wave features
        
        Args:
            signal: ECG signal
            r_peaks: R-peak indices
            fs: Sampling frequency
            
        Returns:
            Dictionary of P and T wave features
        """
        features = {
            'p_wave_amplitude_mean': 0.0, 't_wave_amplitude_mean': 0.0,
            'p_wave_duration_mean': 0.0, 't_wave_duration_mean': 0.0,
            't_wave_inversion_ratio': 0.0
        }
        
        if len(r_peaks) < 2:
            return features
        
        try:
            p_amplitudes = []
            t_amplitudes = []
            p_durations = []
            t_durations = []
            
            for i in range(len(r_peaks)):
                r_peak = r_peaks[i]
                
                # Find P wave (before R peak)
                p_search_start = max(0, r_peak - int(0.2 * fs))  # 200ms before R peak
                p_search_end = max(0, r_peak - int(0.05 * fs))   # 50ms before R peak
                
                if p_search_end > p_search_start:
                    p_segment = signal[p_search_start:p_search_end]
                    if len(p_segment) > 0:
                        p_amplitude = np.max(np.abs(p_segment))
                        p_amplitudes.append(p_amplitude)
                        
                        # Estimate P wave duration
                        p_durations.append((p_search_end - p_search_start) / fs)
                
                # Find T wave (after R peak)
                if i < len(r_peaks) - 1:
                    next_r = r_peaks[i + 1]
                    t_search_start = r_peak + int(0.1 * fs)    # 100ms after R peak
                    t_search_end = min(next_r - int(0.05 * fs), len(signal))  # 50ms before next R peak
                else:
                    # For the last R peak, search until the end of a reasonable window
                    t_search_start = r_peak + int(0.1 * fs)
                    t_search_end = min(r_peak + int(0.3 * fs), len(signal))
                
                if t_search_end > t_search_start:
                    t_segment = signal[t_search_start:t_search_end]
                    if len(t_segment) > 0:
                        t_amplitude = np.max(np.abs(t_segment))
                        t_amplitudes.append(t_amplitude)
                        
                        # Estimate T wave duration
                        t_durations.append((t_search_end - t_search_start) / fs)
            
            if p_amplitudes:
                features['p_wave_amplitude_mean'] = np.mean(p_amplitudes)
            
            if t_amplitudes:
                features['t_wave_amplitude_mean'] = np.mean(t_amplitudes)
                
                # Calculate T wave inversion ratio (proportion of negative T waves)
                if len(r_peaks) > 0:
                    positive_t_waves = 0
                    negative_t_waves = 0
                    
                    for i in range(len(r_peaks)):
                        r_peak = r_peaks[i]
                        
                        if i < len(r_peaks) - 1:
                            next_r = r_peaks[i + 1]
                            t_search_start = r_peak + int(0.1 * fs)
                            t_search_end = min(next_r - int(0.05 * fs), len(signal))
                        else:
                            t_search_start = r_peak + int(0.1 * fs)
                            t_search_end = min(r_peak + int(0.3 * fs), len(signal))
                        
                        if t_search_end > t_search_start:
                            t_segment = signal[t_search_start:t_search_end]
                            if len(t_segment) > 0:
                                t_peak = np.max(t_segment) if np.max(t_segment) > np.abs(np.min(t_segment)) else np.min(t_segment)
                                if t_peak > 0:
                                    positive_t_waves += 1
                                else:
                                    negative_t_waves += 1
                    
                    total_t_waves = positive_t_waves + negative_t_waves
                    features['t_wave_inversion_ratio'] = negative_t_waves / total_t_waves if total_t_waves > 0 else 0.0
            
            if p_durations:
                features['p_wave_duration_mean'] = np.mean(p_durations)
            
            if t_durations:
                features['t_wave_duration_mean'] = np.mean(t_durations)
                
        except Exception as e:
            logger.warning(f"Error in P and T wave feature extraction: {e}")
        
        return features
    
    def _extract_complexity_features(self, signal: np.ndarray, r_peaks: np.ndarray, fs: float) -> Dict[str, float]:
        """
        Extract QRS morphology complexity features
        
        Args:
            signal: ECG signal
            r_peaks: R-peak indices
            fs: Sampling frequency
            
        Returns:
            Dictionary of complexity features
        """
        features = {
            'qrs_complexity': 0.0, 'qrs_symmetry': 0.0,
            'wavelet_energy': 0.0, 'spectral_entropy': 0.0
        }
        
        if len(r_peaks) < 1:
            return features
        
        try:
            # QRS complexity - based on the number of peaks/troughs in QRS complex
            qrs_complexities = []
            qrs_symmetries = []
            wavelet_energies = []
            spectral_entropies = []
            
            # Define window around R peaks to extract QRS complex
            qrs_window_before = int(0.08 * fs)  # 80ms before R peak
            qrs_window_after = int(0.08 * fs)   # 80ms after R peak
            
            for r_peak in r_peaks:
                start_idx = max(0, r_peak - qrs_window_before)
                end_idx = min(len(signal), r_peak + qrs_window_after)
                
                if end_idx > start_idx:
                    qrs_segment = signal[start_idx:end_idx]
                    
                    # QRS complexity - count local maxima/minima
                    peaks_pos, _ = scipy_signal.find_peaks(qrs_segment)
                    peaks_neg, _ = scipy_signal.find_peaks(-qrs_segment)
                    complexity = len(peaks_pos) + len(peaks_neg)
                    qrs_complexities.append(complexity)
                    
                    # QRS symmetry - compare first half vs second half
                    mid_point = len(qrs_segment) // 2
                    first_half = qrs_segment[:mid_point]
                    second_half = qrs_segment[mid_point:2*mid_point] if len(qrs_segment) >= 2*mid_point else qrs_segment[mid_point:]
                    
                    if len(first_half) > 0 and len(second_half) > 0:
                        # Pad shorter array if needed
                        max_len = max(len(first_half), len(second_half))
                        first_padded = np.pad(first_half, (0, max_len - len(first_half)), mode='constant')
                        second_padded = np.pad(second_half, (0, max_len - len(second_half)), mode='constant')
                        
                        # Calculate symmetry as correlation
                        if np.std(first_padded) > 0 and np.std(second_padded) > 0:
                            symmetry = np.corrcoef(first_padded, second_padded)[0, 1]
                            if not np.isnan(symmetry):
                                qrs_symmetries.append(abs(symmetry))
                        else:
                            qrs_symmetries.append(0.0)
                    
                    # Wavelet energy
                    coeffs = pywt.wavedec(qrs_segment, 'db4', level=3)
                    energy = sum(np.sum(c**2) for c in coeffs)
                    wavelet_energies.append(energy)
                    
                    # Spectral entropy
                    f, psd = scipy_signal.welch(qrs_segment, fs=fs, nperseg=min(len(qrs_segment), 64))
                    psd_norm = psd / np.sum(psd) if np.sum(psd) > 0 else psd
                    psd_norm = psd_norm[psd_norm > 0]  # Remove zeros to avoid log(0)
                    if len(psd_norm) > 0:
                        spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm))
                        spectral_entropies.append(spectral_entropy)
            
            if qrs_complexities:
                features['qrs_complexity'] = np.mean(qrs_complexities)
            
            if qrs_symmetries:
                features['qrs_symmetry'] = np.mean(qrs_symmetries)
            
            if wavelet_energies:
                features['wavelet_energy'] = np.mean(wavelet_energies)
            
            if spectral_entropies:
                features['spectral_entropy'] = np.mean(spectral_entropies)
                
        except Exception as e:
            logger.warning(f"Error in complexity feature extraction: {e}")
        
        return features
    
    def extract_features_from_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract morphology features from an entire dataset
        
        Args:
            df: DataFrame with ECG signals and R peaks
            
        Returns:
            DataFrame with added morphology features
        """
        logger.info(f"Extracting morphology features from {len(df)} records")
        
        # Initialize feature dictionary for each record
        feature_dicts = []
        
        for idx in df.index:
            try:
                # Get signal, R peaks, and sampling frequency
                if 'preprocessed_signal' in df.columns:
                    signal = df.loc[idx, 'preprocessed_signal']
                else:
                    signal = df.loc[idx, 'signal']
                
                r_peaks = df.loc[idx, 'r_peaks']
                fs = df.loc[idx, 'fs']
                
                # Ensure r_peaks is an array
                if not isinstance(r_peaks, np.ndarray):
                    r_peaks = np.array(r_peaks) if r_peaks is not None else np.array([])
                
                # Extract features
                features = self.extract_all_morphology_features(signal, r_peaks, fs)
                
                # Store features
                feature_dicts.append(features)
                
            except Exception as e:
                logger.error(f"Error extracting morphology features for record {df.loc[idx, 'record_name']}: {e}")
                # Add default features in case of error
                feature_dicts.append(self._get_default_morphology_features())
        
        # Create DataFrame with features
        if feature_dicts:
            features_df = pd.DataFrame(feature_dicts)
            
            # Add record identifiers
            features_df['record_name'] = df['record_name'].values
            features_df['dataset'] = df['dataset'].values
            
            # Merge with original DataFrame
            result_df = df.merge(features_df, on=['record_name', 'dataset'], how='left')
        else:
            result_df = df
            logger.warning("No morphology features were extracted")
        
        logger.info(f"Morphology feature extraction completed")
        return result_df
    
    def standardize_features(self, df: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
        """
        Standardize morphology features using StandardScaler
        
        Args:
            df: DataFrame with morphology features
            feature_columns: List of feature column names to standardize
            
        Returns:
            DataFrame with standardized features
        """
        logger.info("Standardizing morphology features")
        
        # Prepare feature matrix
        X = df[feature_columns].values
        
        # Handle missing values by replacing with median
        X = np.nan_to_num(X, nan=np.nanmedian(X, axis=0))
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Update DataFrame with standardized features
        df_scaled = df.copy()
        df_scaled[feature_columns] = X_scaled
        
        logger.info("Morphology feature standardization completed")
        return df_scaled