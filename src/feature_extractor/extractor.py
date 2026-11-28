import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple
from scipy import stats
from collections import defaultdict

class FeatureExtractor:
    """Extracts features from file metadata and access patterns."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.feature_names = []
        
    def extract_file_features(self, files_df: pd.DataFrame) -> pd.DataFrame:
        """Extract static features from file metadata."""
        features = []
        
        for _, file in files_df.iterrows():
            file_features = {
                'file_id': file['file_id'],
                'size_log': np.log10(file['size_bytes']),
                'size_category': self._categorize_size(file['size_bytes']),
                'file_type_encoded': self._encode_file_type(file['file_type']),
                'time_since_creation': self._calculate_time_delta(file['created_time']),
                'hour_of_day_created': file['created_time'].hour,
                'day_of_week_created': file['created_time'].weekday(),
                'directory_depth': len(file['directory_path'].split('/')),
                'sensor_type_encoded': self._encode_sensor_type(file.get('sensor_id', '')),
                'app_type_encoded': self._encode_app_type(file.get('source_app', ''))
            }
            features.append(file_features)
            
        return pd.DataFrame(features)
    
    def extract_access_pattern_features(self, 
                                      files_df: pd.DataFrame, 
                                      access_logs: pd.DataFrame) -> pd.DataFrame:
        """Extract dynamic features from access patterns."""
        # Group access logs by file
        file_access_groups = access_logs.groupby('file_id')
        
        features = []
        for file_id, group in file_access_groups:
            if len(group) == 0:
                continue
                
            access_features = self._calculate_access_statistics(group)
            access_features['file_id'] = file_id
            features.append(access_features)
        
        return pd.DataFrame(features)
    
    def _calculate_access_statistics(self, access_group: pd.DataFrame) -> Dict:
        """Calculate statistical features from access logs."""
        timestamps = access_group['access_time']
        access_times = pd.to_datetime(timestamps)
        
        # Temporal features
        time_diffs = np.diff(access_times.values.astype(np.int64)) / 1e9  # Convert to seconds
        
        if len(time_diffs) > 0:
            # Calculate access frequency (avoid division by zero)
            days_since_first = max(1, (datetime.now() - access_times.min()).days)
            
            stats_features = {
                'access_count': len(access_group),
                'access_frequency': len(access_group) / days_since_first,
                'recency_hours': (datetime.now() - access_times.max()).total_seconds() / 3600,
                'mean_access_interval': np.mean(time_diffs) if len(time_diffs) > 0 else 0,
                'std_access_interval': np.std(time_diffs) if len(time_diffs) > 1 else 0,
                'access_interval_cv': np.std(time_diffs) / np.mean(time_diffs) if len(time_diffs) > 0 and np.mean(time_diffs) > 1e-9 else 0,
                'burstiness': (np.std(time_diffs) - np.mean(time_diffs)) / (np.std(time_diffs) + np.mean(time_diffs)) 
                              if len(time_diffs) > 0 and (np.std(time_diffs) + np.mean(time_diffs)) > 1e-9 else 0,
                'hourly_pattern': self._extract_hourly_pattern(access_times),
                'weekly_pattern': self._extract_weekly_pattern(access_times),
                'access_type_ratio_read': (access_group['access_type'] == 'read').mean(),
                'access_type_ratio_scan': (access_group['access_type'] == 'scan').mean(),
                'unique_users': access_group['user_id'].nunique(),
                'query_cooccurrence': self._calculate_query_cooccurrence(access_group)
            }
        else:
            stats_features = {
                'access_count': 0,
                'access_frequency': 0,
                'recency_hours': 1000000,  # Very old files (use large finite number instead of inf)
                'mean_access_interval': 0,
                'std_access_interval': 0,
                'access_interval_cv': 0,
                'burstiness': 0,
                'hourly_pattern': 0,
                'weekly_pattern': 0,
                'access_type_ratio_read': 0,
                'access_type_ratio_scan': 0,
                'unique_users': 0,
                'query_cooccurrence': 0
            }
        
        return stats_features
    
    def _extract_hourly_pattern(self, timestamps: pd.DatetimeIndex) -> float:
        """Extract pattern strength for hourly access."""
        hours = timestamps.dt.hour
        if len(hours) < 2:
            return 0
        
        # Calculate entropy of hour distribution
        hour_counts = np.bincount(hours, minlength=24)
        prob = hour_counts / hour_counts.sum()
        entropy = -np.sum(prob * np.log2(prob + 1e-10))
        max_entropy = np.log2(24)
        
        return 1 - (entropy / max_entropy)  # Pattern strength (1 = strong pattern)
    
    def _extract_weekly_pattern(self, timestamps: pd.DatetimeIndex) -> float:
        """Extract pattern strength for weekly access."""
        weekdays = timestamps.dt.weekday
        if len(weekdays) < 2:
            return 0
        
        weekday_counts = np.bincount(weekdays, minlength=7)
        prob = weekday_counts / weekday_counts.sum()
        entropy = -np.sum(prob * np.log2(prob + 1e-10))
        max_entropy = np.log2(7)
        
        return 1 - (entropy / max_entropy)
    
    def _calculate_query_cooccurrence(self, access_group: pd.DataFrame) -> float:
        """Calculate how often this file is accessed with others in same query."""
        query_groups = access_group.groupby('query_id')
        if len(query_groups) == 0:
            return 0
        
        cooccurrence_scores = []
        for query_id, query_group in query_groups:
            if len(query_group) > 1:
                # Files accessed together in same query have higher cooccurrence
                cooccurrence_scores.append(1.0)
        
        return np.mean(cooccurrence_scores) if cooccurrence_scores else 0
    
    def _categorize_size(self, size_bytes: int) -> int:
        """Categorize file size."""
        if size_bytes < 4096:  # < 4KB
            return 0
        elif size_bytes < 16384:  # < 16KB
            return 1
        elif size_bytes < 65536:  # < 64KB
            return 2
        else:  # < 100KB
            return 3
    
    def _encode_file_type(self, file_type: str) -> int:
        """Encode file type as integer."""
        type_mapping = {'json': 0, 'csv': 1, 'log': 2, 'parquet': 3, 'avro': 4}
        return type_mapping.get(file_type, 5)
    
    def _encode_sensor_type(self, sensor_id: str) -> int:
        """Encode sensor type."""
        if 'temperature' in sensor_id:
            return 0
        elif 'humidity' in sensor_id:
            return 1
        elif 'pressure' in sensor_id:
            return 2
        elif 'motion' in sensor_id:
            return 3
        elif 'gps' in sensor_id:
            return 4
        else:
            return 5
    
    def _encode_app_type(self, app_name: str) -> int:
        """Encode application type."""
        if 'iot' in app_name:
            return 0
        elif 'mobile' in app_name:
            return 1
        elif 'web' in app_name:
            return 2
        elif 'edge' in app_name:
            return 3
        else:
            return 4
    
    def _calculate_time_delta(self, timestamp: datetime) -> float:
        """Calculate time since creation in days."""
        return (datetime.now() - timestamp).total_seconds() / (3600 * 24)
