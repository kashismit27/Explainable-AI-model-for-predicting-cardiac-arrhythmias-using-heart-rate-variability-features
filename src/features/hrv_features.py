"""
HRV feature extraction module for cardiac arrhythmia prediction
Extracts time-domain, frequency-domain, and nonlinear HRV features
"""

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy import stats
import pywt
from sklearn.preprocessing import StandardScaler
import logging
from typing import Dict, List, Tuple, Union, Optional

logger = logging.getLogger(__name__)

class HRVFeatureExtractor:
    """
    Class to extract Heart Rate Variability (HRV) features from RR intervals
    """
    
    def __init__(self):
        """
        Initialize HRVFeatureExtractor
        """
        self.scaler = StandardScaler()
    
    def extract_all_features(self, rr_intervals: np.ndarray) -> Dict[str, float]:
        """
        Extract all HRV features from RR intervals
        
        Args:
            rr_intervals: RR intervals in seconds
            
        Returns:
            Dictionary of HRV features
        """
        if len(rr_intervals) < 2:
            # Return default values if not enough intervals
            return self._get_default_features()
        
        features = {}
        
        # Time-domain features
        time_features = self._extract_time_domain_features(rr_intervals)
        features.update(time_features)
        
        # Frequency-domain features
        freq_features = self._extract_frequency_domain_features(rr_intervals)
        features.update(freq_features)
        
        # Nonlinear features
        nonlinear_features = self._extract_nonlinear_features(rr_intervals)
        features.update(nonlinear_features)
        
        # Additional statistical features
        stat_features = self._extract_statistical_features(rr_intervals)
        features.update(stat_features)
        
        return features
    
    def _get_default_features(self) -> Dict[str, float]:
        """
        Return default feature values when not enough RR intervals are available
        
        Returns:
            Dictionary of default feature values
        """
        return {
            # Time-domain features
            'mean_nn': 0.0, 'sdnn': 0.0, 'rmssd': 0.0, 'pnn20': 0.0, 'pnn50': 0.0,
            'median_nn': 0.0, 'mad_nn': 0.0, 'variance_nn': 0.0,
            
            # Frequency-domain features
            'vlf': 0.0, 'lf': 0.0, 'hf': 0.0, 'lf_hf_ratio': 0.0,
            'lfn': 0.0, 'hfn': 0.0, 'total_power': 0.0,
            
            # Nonlinear features
            'sampen': 0.0, 'sd1': 0.0, 'sd2': 0.0, 'csi': 0.0, 'cdi': 0.0,
            'dfa_alpha1': 0.0, 'dfa_alpha2': 0.0,
            
            # Statistical features
            'skewness': 0.0, 'kurtosis': 0.0, 'entropy': 0.0,
            'cv': 0.0, 'mean_hr': 0.0, 'max_hr': 0.0, 'min_hr': 0.0
        }
    
    def _extract_time_domain_features(self, rr_intervals: np.ndarray) -> Dict[str, float]:
        """
        Extract time-domain HRV features
        
        Args:
            rr_intervals: RR intervals in seconds
            
        Returns:
            Dictionary of time-domain features
        """
        features = {}
        
        # Basic statistics
        features['mean_nn'] = np.mean(rr_intervals)
        features['sdnn'] = np.std(rr_intervals)  # Standard deviation of NN intervals
        features['median_nn'] = np.median(rr_intervals)
        features['mad_nn'] = np.median(np.abs(rr_intervals - np.median(rr_intervals)))  # Median absolute deviation
        
        # Root mean square of successive differences
        if len(rr_intervals) > 1:
            diff_rr = np.diff(rr_intervals)
            features['rmssd'] = np.sqrt(np.mean(diff_rr ** 2))
            
            # Proportion of successive intervals that differ by more than 20ms and 50ms
            features['pnn20'] = 100 * np.sum(np.abs(diff_rr) > 0.02) / len(diff_rr)
            features['pnn50'] = 100 * np.sum(np.abs(diff_rr) > 0.05) / len(diff_rr)
            
            # Variance
            features['variance_nn'] = np.var(rr_intervals)
        else:
            features['rmssd'] = 0.0
            features['pnn20'] = 0.0
            features['pnn50'] = 0.0
            features['variance_nn'] = 0.0
        
        return features
    
    def _extract_frequency_domain_features(self, rr_intervals: np.ndarray) -> Dict[str, float]:
        """
        Extract frequency-domain HRV features using PSD estimation
        
        Args:
            rr_intervals: RR intervals in seconds
            
        Returns:
            Dictionary of frequency-domain features
        """
        features = {
            'vlf': 0.0, 'lf': 0.0, 'hf': 0.0, 'lf_hf_ratio': 0.0,
            'lfn': 0.0, 'hfn': 0.0, 'total_power': 0.0
        }
        
        if len(rr_intervals) < 10:  # Need enough points for reliable PSD
            return features
        
        try:
            # Interpolate RR intervals to create evenly spaced time series
            total_time = np.cumsum(rr_intervals)
            new_time = np.linspace(total_time[0], total_time[-1], int(total_time[-1] * 4))  # 4 Hz sampling
            interpolated_rr = np.interp(new_time, total_time, rr_intervals)
            
            # Apply Welch's method for PSD estimation
            freqs, psd = scipy_signal.welch(interpolated_rr, fs=4.0, nperseg=min(len(interpolated_rr), 256))
            
            # Define frequency bands
            vlf_idx = (freqs >= 0.0033) & (freqs < 0.04)
            lf_idx = (freqs >= 0.04) & (freqs < 0.15)
            hf_idx = (freqs >= 0.15) & (freqs <= 0.4)
            
            # Calculate power in each band
            features['vlf'] = np.trapz(psd[vlf_idx], freqs[vlf_idx]) if np.any(vlf_idx) else 0.0
            features['lf'] = np.trapz(psd[lf_idx], freqs[lf_idx]) if np.any(lf_idx) else 0.0
            features['hf'] = np.trapz(psd[hf_idx], freqs[hf_idx]) if np.any(hf_idx) else 0.0
            features['total_power'] = np.sum(psd) if len(psd) > 0 else 0.0
            
            # Calculate normalized units and ratio
            if features['total_power'] > 0:
                features['lfn'] = 1000 * features['lf'] / (features['lf'] + features['hf']) if (features['lf'] + features['hf']) > 0 else 0.0
                features['hfn'] = 1000 * features['hf'] / (features['lf'] + features['hf']) if (features['lf'] + features['hf']) > 0 else 0.0
                features['lf_hf_ratio'] = features['lf'] / features['hf'] if features['hf'] > 0 else 0.0
            else:
                features['lfn'] = 0.0
                features['hfn'] = 0.0
                features['lf_hf_ratio'] = 0.0
                
        except Exception as e:
            logger.warning(f"Error in frequency domain feature extraction: {e}")
        
        return features
    
    def _extract_nonlinear_features(self, rr_intervals: np.ndarray) -> Dict[str, float]:
        """
        Extract nonlinear HRV features
        
        Args:
            rr_intervals: RR intervals in seconds
            
        Returns:
            Dictionary of nonlinear features
        """
        features = {
            'sampen': 0.0, 'sd1': 0.0, 'sd2': 0.0, 'csi': 0.0, 'cdi': 0.0,
            'dfa_alpha1': 0.0, 'dfa_alpha2': 0.0
        }
        
        if len(rr_intervals) < 3:
            return features
        
        try:
            # Sample Entropy (SampEn)
            features['sampen'] = self._calculate_sample_entropy(rr_intervals)
            
            # Poincaré plot features (SD1, SD2)
            sd1, sd2 = self._calculate_poincare_features(rr_intervals)
            features['sd1'] = sd1
            features['sd2'] = sd2
            
            # Cardiac Sympathetic Index (CSI) and Cardiac Vagal Index (CDI)
            csi, cdi = self._calculate_csi_cdi(rr_intervals)
            features['csi'] = csi
            features['cdi'] = cdi
            
            # Detrended Fluctuation Analysis (DFA) - simplified
            dfa_alpha1, dfa_alpha2 = self._calculate_dfa(rr_intervals)
            features['dfa_alpha1'] = dfa_alpha1
            features['dfa_alpha2'] = dfa_alpha2
            
        except Exception as e:
            logger.warning(f"Error in nonlinear feature extraction: {e}")
        
        return features
    
    def _calculate_sample_entropy(self, rr_intervals: np.ndarray, m: int = 2, r: float = 0.2) -> float:
        """
        Calculate Sample Entropy of RR intervals
        
        Args:
            rr_intervals: RR intervals
            m: Embedding dimension
            r: Tolerance (fraction of standard deviation)
            
        Returns:
            Sample entropy value
        """
        if len(rr_intervals) < m + 1:
            return 0.0
        
        # Set tolerance as fraction of standard deviation
        std_rr = np.std(rr_intervals)
        if std_rr == 0:
            return 0.0
        
        r = r * std_rr
        
        def _maxdist(xi, xj, m):
            """Calculate maximum distance between two sequences"""
            return np.max(np.abs(xi - xj))
        
        # Count template matches
        n = len(rr_intervals)
        B = 0  # Number of template matches for m
        A = 0  # Number of template matches for m+1
        
        for i in range(n - m):
            for j in range(i + 1, n - m):
                if _maxdist(rr_intervals[i:i+m], rr_intervals[j:j+m], m) <= r:
                    B += 1
                    if abs(rr_intervals[i + m] - rr_intervals[j + m]) <= r:
                        A += 1
        
        if B == 0:
            return float('inf')
        
        return -np.log(A / B) if A > 0 else float('inf')
    
    def _calculate_poincare_features(self, rr_intervals: np.ndarray) -> Tuple[float, float]:
        """
        Calculate Poincaré plot features (SD1, SD2)
        
        Args:
            rr_intervals: RR intervals
            
        Returns:
            Tuple of (SD1, SD2)
        """
        if len(rr_intervals) < 2:
            return 0.0, 0.0
        
        # Create Poincaré plot: RR(i) vs RR(i+1)
        x = rr_intervals[:-1]
        y = rr_intervals[1:]
        
        # Calculate SD1 and SD2
        diff = x - y
        SD1 = np.sqrt(np.var(diff) / 2)
        
        summation = x + y
        SD2 = np.sqrt(np.var(summation) / 2)
        
        return SD1, SD2
    
    def _calculate_csi_cdi(self, rr_intervals: np.ndarray) -> Tuple[float, float]:
        """
        Calculate Cardiac Sympathetic Index (CSI) and Cardiac Vagal Index (CDI)
        
        Args:
            rr_intervals: RR intervals
            
        Returns:
            Tuple of (CSI, CDI)
        """
        if len(rr_intervals) < 2:
            return 0.0, 0.0
        
        # Calculate Poincaré plot features
        sd1, sd2 = self._calculate_poincare_features(rr_intervals)
        
        # CSI and CDI
        csi = (sd2 / sd1) if sd1 != 0 else 0.0  # Cardiac Sympathetic Index
        cdi = (sd1 * sd2) ** 0.5  # Cardiac Vagal Index
        
        return csi, cdi
    
    def _calculate_dfa(self, rr_intervals: np.ndarray) -> Tuple[float, float]:
        """
        Calculate Detrended Fluctuation Analysis alpha exponents (simplified)
        
        Args:
            rr_intervals: RR intervals
            
        Returns:
            Tuple of (DFA alpha1, DFA alpha2) - short and long-term correlations
        """
        if len(rr_intervals) < 10:
            return 0.0, 0.0
        
        try:
            # Integrate the time series
            integrated_rr = np.cumsum(rr_intervals - np.mean(rr_intervals))
            
            # Define scales for analysis (short-term and long-term)
            scales_short = np.arange(4, min(16, len(integrated_rr)//4))
            scales_long = np.arange(16, min(64, len(integrated_rr)//4))
            
            def dfa_calc(integrated_signal, scales):
                if len(scales) < 2:
                    return 0.0
                
                fluctuations = []
                for scale in scales:
                    # Divide signal into non-overlapping windows
                    n_windows = len(integrated_signal) // scale
                    if n_windows < 2:
                        continue
                    
                    windowed_signal = integrated_signal[:n_windows*scale].reshape(n_windows, scale)
                    
                    # Create polynomial trends for each window
                    x = np.arange(scale)
                    trend_fluctuations = []
                    
                    for window in windowed_signal:
                        # Fit polynomial trend (linear)
                        p = np.polyfit(x, window, 1)
                        trend = np.polyval(p, x)
                        detrended = window - trend
                        fluctuation = np.sqrt(np.mean(detrended ** 2))
                        trend_fluctuations.append(fluctuation)
                    
                    mean_fluctuation = np.mean(trend_fluctuations)
                    fluctuations.append(mean_fluctuation)
                
                if len(fluctuations) < 2:
                    return 0.0
                
                # Calculate scaling exponent (alpha)
                log_scales = np.log(scales[:len(fluctuations)])
                log_fluctuations = np.log(fluctuations)
                
                # Linear regression to find slope (alpha)
                alpha, _ = np.polyfit(log_scales, log_fluctuations, 1)
                return alpha
            
            alpha1 = dfa_calc(integrated_rr, scales_short)
            alpha2 = dfa_calc(integrated_rr, scales_long)
            
            return alpha1, alpha2
            
        except Exception:
            return 0.0, 0.0
    
    def _extract_statistical_features(self, rr_intervals: np.ndarray) -> Dict[str, float]:
        """
        Extract additional statistical features
        
        Args:
            rr_intervals: RR intervals
            
        Returns:
            Dictionary of statistical features
        """
        features = {
            'skewness': 0.0, 'kurtosis': 0.0, 'entropy': 0.0,
            'cv': 0.0, 'mean_hr': 0.0, 'max_hr': 0.0, 'min_hr': 0.0
        }
        
        if len(rr_intervals) == 0:
            return features
        
        # Statistical moments
        features['skewness'] = stats.skew(rr_intervals) if len(rr_intervals) > 2 else 0.0
        features['kurtosis'] = stats.kurtosis(rr_intervals) if len(rr_intervals) > 3 else 0.0
        
        # Coefficient of variation
        mean_rr = np.mean(rr_intervals)
        std_rr = np.std(rr_intervals)
        features['cv'] = (std_rr / mean_rr) if mean_rr != 0 else 0.0
        
        # Heart rate statistics (convert RR intervals to heart rate)
        heart_rates = 60.0 / rr_intervals  # Convert to BPM
        features['mean_hr'] = np.mean(heart_rates)
        features['max_hr'] = np.max(heart_rates)
        features['min_hr'] = np.min(heart_rates)
        
        # Approximate entropy
        features['entropy'] = self._approximate_entropy(rr_intervals)
        
        return features
    
    def _approximate_entropy(self, rr_intervals: np.ndarray, m: int = 2, r: float = 0.2) -> float:
        """
        Calculate approximate entropy
        
        Args:
            rr_intervals: RR intervals
            m: Embedding dimension
            r: Tolerance
            
        Returns:
            Approximate entropy value
        """
        if len(rr_intervals) < m + 1:
            return 0.0
        
        std_rr = np.std(rr_intervals)
        if std_rr == 0:
            return 0.0
        
        r = r * std_rr
        
        def _maxdist(xi, xj, m):
            return np.max(np.abs(xi - xj))
        
        def _phi(m):
            c = np.zeros(len(rr_intervals) - m + 1)
            for i in range(len(rr_intervals) - m + 1):
                for j in range(len(rr_intervals) - m + 1):
                    if _maxdist(rr_intervals[i:i+m], rr_intervals[j:j+m], m) <= r:
                        c[i] += 1
            c = c / (len(rr_intervals) - m + 1)
            return np.sum(np.log(c)) / (len(rr_intervals) - m + 1)
        
        phi_m = _phi(m)
        phi_mp1 = _phi(m + 1)
        
        return phi_m - phi_mp1
    
    def extract_features_from_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract HRV features from an entire dataset
        
        Args:
            df: DataFrame with RR intervals
            
        Returns:
            DataFrame with added HRV features
        """
        logger.info(f"Extracting HRV features from {len(df)} records")
        
        # Initialize feature dictionary for each record
        feature_columns = []
        feature_dicts = []
        
        for idx in df.index:
            try:
                # Get RR intervals
                if 'rr_intervals' in df.columns:
                    rr_intervals = df.loc[idx, 'rr_intervals']
                    if isinstance(rr_intervals, (list, np.ndarray)):
                        rr_intervals = np.array(rr_intervals)
                    else:
                        rr_intervals = np.array([])
                else:
                    rr_intervals = np.array([])
                
                # Extract features
                features = self.extract_all_features(rr_intervals)
                
                # Store features
                feature_dicts.append(features)
                
                # Get feature names from the first record
                if idx == df.index[0]:
                    feature_columns = list(features.keys())
                
            except Exception as e:
                logger.error(f"Error extracting features for record {df.loc[idx, 'record_name']}: {e}")
                # Add default features in case of error
                feature_dicts.append(self._get_default_features())
        
        # Create DataFrame with features
        features_df = pd.DataFrame(feature_dicts)
        
        # Add record identifiers
        features_df['record_name'] = df['record_name'].values
        features_df['dataset'] = df['dataset'].values
        
        # Merge with original DataFrame
        result_df = df.merge(features_df, on=['record_name', 'dataset'], how='left')
        
        logger.info(f"HRV feature extraction completed. Added {len(feature_columns)} features")
        return result_df
    
    def standardize_features(self, df: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
        """
        Standardize HRV features using StandardScaler
        
        Args:
            df: DataFrame with HRV features
            feature_columns: List of feature column names to standardize
            
        Returns:
            DataFrame with standardized features
        """
        logger.info("Standardizing HRV features")
        
        # Prepare feature matrix
        X = df[feature_columns].values
        
        # Handle missing values by replacing with median
        X = np.nan_to_num(X, nan=np.nanmedian(X, axis=0))
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Update DataFrame with standardized features
        df_scaled = df.copy()
        df_scaled[feature_columns] = X_scaled
        
        logger.info("Feature standardization completed")
        return df_scaled