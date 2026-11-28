import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
import pickle
import json
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.cluster import KMeans
import xgboost as xgb
import lightgbm as lgb
from scipy.spatial.distance import cosine

class TierMergePredictor:
    """Machine learning models for predicting file behavior and optimal batching."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        
    def train_access_pattern_model(self, 
                                  file_features: pd.DataFrame, 
                                  access_features: pd.DataFrame = None) -> Dict:
        """Train model to predict access patterns (hot/warm/cold)."""
        # If only one argument is passed, assume it's combined features
        if access_features is None:
            # file_features is actually combined_features
            combined_features = file_features.copy()
            print("Training with combined features DataFrame...")
        else:
            # Merge features from two DataFrames
            combined_features = pd.merge(file_features, access_features, on='file_id', how='left')
            print("Training with separate file and access features...")
        
        # Handle missing values and infinities
        combined_features.replace([np.inf, -np.inf], 0, inplace=True)
        combined_features.fillna(0, inplace=True)
        
        # Prepare features and labels
        # First, identify numeric columns only (exclude string/object columns)
        numeric_columns = combined_features.select_dtypes(include=[np.number]).columns.tolist()
        
        # Also exclude non-feature columns
        exclude_cols = ['file_id', 'access_pattern']
        
        # Filter to only include numeric columns that are not in exclude list
        feature_cols = [col for col in numeric_columns if col not in exclude_cols]
        
        print(f"Training with {len(feature_cols)} numeric features")
        
        # Debug: Check what columns we're using
        if len(feature_cols) == 0:
            print("Warning: No numeric features found!")
            print("Available columns:", combined_features.columns.tolist())
            print("Numeric columns:", numeric_columns)
        
        X = combined_features[feature_cols].values
        
        # Convert access pattern labels to numerical values
        if 'access_pattern' in combined_features.columns:
            y = combined_features['access_pattern'].map({'hot': 0, 'warm': 1, 'cold': 2}).values
        else:
            raise ValueError("Access pattern labels not found in features DataFrame")
        
        # Check if we have data
        if len(X) == 0:
            raise ValueError("No features available for training")
        
        # Hold out a stratified test split so reported metrics are measured, not assumed
        test_size = self.config['ml_model'].get('test_size', 0.2)
        stratify = y if np.min(np.bincount(y)) >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )

        # Scale features (fit on the training split only)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        y = y_train
        
        # Train model based on config
        model_type = self.config['ml_model']['type']
        
        if model_type == 'random_forest':
            model = RandomForestClassifier(
                n_estimators=self.config['ml_model']['n_estimators'],
                max_depth=self.config['ml_model']['max_depth'],
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'xgboost':
            model = xgb.XGBClassifier(
                n_estimators=self.config['ml_model']['n_estimators'],
                max_depth=self.config['ml_model']['max_depth'],
                learning_rate=self.config['ml_model']['learning_rate'],
                random_state=42
            )
        elif model_type == 'lightgbm':
            model = lgb.LGBMClassifier(
                n_estimators=self.config['ml_model']['n_estimators'],
                max_depth=self.config['ml_model']['max_depth'],
                learning_rate=self.config['ml_model']['learning_rate'],
                random_state=42,
                verbose=-1
            )
        else:
            model = GradientBoostingClassifier(
                n_estimators=self.config['ml_model']['n_estimators'],
                max_depth=self.config['ml_model']['max_depth'],
                learning_rate=self.config['ml_model']['learning_rate'],
                random_state=42
            )
        
        # Train
        print(f"Training model with {len(X_train)} samples ({len(X_test)} held out)...")
        model.fit(X_scaled, y)
        
        # Calculate accuracy
        train_accuracy = model.score(X_scaled, y)
        print(f"Training accuracy: {train_accuracy:.4f}")

        # Evaluate on the held-out test split
        y_pred = model.predict(X_test_scaled)
        test_metrics = {
            'test_accuracy': accuracy_score(y_test, y_pred),
            'test_precision': precision_score(y_test, y_pred, average='macro', zero_division=0),
            'test_recall': recall_score(y_test, y_pred, average='macro', zero_division=0),
            'test_f1': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'train_samples': len(y_train),
            'test_samples': len(y_test)
        }
        print(f"Test accuracy: {test_metrics['test_accuracy']:.4f} "
              f"(macro precision {test_metrics['test_precision']:.4f}, "
              f"macro recall {test_metrics['test_recall']:.4f}, n={len(y_test)})")
        
        # Store model and scaler
        self.models['access_pattern'] = model
        self.scalers['access_pattern'] = scaler
        
        # Calculate feature importance
        self.feature_importance['access_pattern'] = dict(zip(feature_cols, model.feature_importances_))
        
        # Sort and display top features
        sorted_features = sorted(self.feature_importance['access_pattern'].items(), 
                                key=lambda x: x[1], reverse=True)
        
        print("\nTop 10 most important features:")
        for feature, importance in sorted_features[:10]:
            print(f"  {feature}: {importance:.4f}")
        
        return {
            'model': model,
            'scaler': scaler,
            'feature_importance': self.feature_importance['access_pattern'],
            'feature_cols': feature_cols,
            'sorted_features': sorted_features,
            'train_accuracy': train_accuracy,
            **test_metrics
        }
    
    def predict_access_pattern(self, file_features: pd.DataFrame) -> pd.DataFrame:
        """Predict access patterns for files."""
        if 'access_pattern' not in self.models:
            raise ValueError("Access pattern model not trained")
        
        # Get the feature columns used during training
        feature_cols = list(self.feature_importance['access_pattern'].keys())
        
        # Check if all required features are present
        missing_features = set(feature_cols) - set(file_features.columns)
        if missing_features:
            print(f"Warning: {len(missing_features)} features missing. Filling with 0.")
            for feature in missing_features:
                file_features[feature] = 0
        
        # Prepare features - only use numeric columns
        # First ensure we only have numeric columns
        numeric_features = file_features[feature_cols].copy()
        
        # Convert any non-numeric to numeric, filling with 0
        for col in numeric_features.columns:
            if not pd.api.types.is_numeric_dtype(numeric_features[col]):
                print(f"Warning: Converting non-numeric column {col} to numeric")
                numeric_features[col] = pd.to_numeric(numeric_features[col], errors='coerce')
        
        # Fill NaN values
        numeric_features = numeric_features.fillna(0)
        
        # Get the values
        X = numeric_features.values
        X_scaled = self.scalers['access_pattern'].transform(X)
        
        # Make predictions
        predictions = self.models['access_pattern'].predict(X_scaled)
        probabilities = self.models['access_pattern'].predict_proba(X_scaled)
        
        # Map predictions back to labels
        pattern_mapping = {0: 'hot', 1: 'warm', 2: 'cold'}
        predicted_patterns = [pattern_mapping[p] for p in predictions]
        
        # Create results dataframe
        results = pd.DataFrame({
            'file_id': file_features['file_id'],
            'predicted_pattern': predicted_patterns,
            'probability_hot': probabilities[:, 0],
            'probability_warm': probabilities[:, 1],
            'probability_cold': probabilities[:, 2],
            'confidence': np.max(probabilities, axis=1)
        })
        
        return results
    
    def train_file_similarity_model(self, files_df: pd.DataFrame) -> Dict:
        """Train model to identify similar files for batching."""
        # Extract features for similarity calculation
        similarity_features = self._extract_similarity_features(files_df)
        
        # Use K-means for initial grouping
        n_clusters = min(100, len(files_df) // 100)  # Adaptive clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(similarity_features)
        
        # Store model
        self.models['similarity_clustering'] = kmeans
        
        return {
            'clusters': cluster_labels,
            'centroids': kmeans.cluster_centers_,
            'inertia': kmeans.inertia_
        }
    
    def _extract_similarity_features(self, files_df: pd.DataFrame) -> np.ndarray:
        """Extract features for similarity calculation."""
        features = []
        
        for _, file in files_df.iterrows():
            # Use only numeric or encoded features
            file_vector = [
                file['size_bytes'] / 1024,  # Size in KB
                float(hash(str(file['directory_path'])) % 1000) / 1000.0,  # Directory hash
                self._encode_time_pattern(file['created_time']),
                float(hash(str(file.get('sensor_id', ''))) % 1000) / 1000.0,
                float(hash(str(file.get('source_app', ''))) % 1000) / 1000.0,
                float('json' in str(file['file_type']) or 'parquet' in str(file['file_type']))
            ]
            features.append(file_vector)
        
        return np.array(features)
    
    def _encode_time_pattern(self, timestamp: datetime) -> float:
        """Encode temporal pattern for similarity."""
        # Combine hour and weekday into a single value
        hour_weight = timestamp.hour / 24.0
        weekday_weight = timestamp.weekday() / 7.0
        return hour_weight + weekday_weight
    
    def calculate_file_similarity(self, file1: Dict, file2: Dict) -> float:
        """Calculate similarity score between two files."""
        # Extract feature vectors
        vec1 = self._extract_similarity_features(pd.DataFrame([file1]))
        vec2 = self._extract_similarity_features(pd.DataFrame([file2]))
        
        # Calculate cosine similarity
        similarity = 1 - cosine(vec1.flatten(), vec2.flatten())
        
        # Adjust for access pattern correlation
        if 'access_pattern' in file1 and 'access_pattern' in file2:
            if file1['access_pattern'] == file2['access_pattern']:
                similarity *= 1.2  # Boost similarity for same pattern
        
        return similarity
    
    def incremental_update(self, new_data: pd.DataFrame, access_logs: pd.DataFrame):
        """Update model with new data incrementally."""
        # This is a simplified incremental update
        # In production, you would use online learning algorithms
        
        if 'access_pattern' in self.models:
            # Extract features from new data
            feature_cols = list(self.feature_importance['access_pattern'].keys())
            
            # Get new features (this is simplified)
            new_features = self._extract_features_for_update(new_data, access_logs)
            
            # Update scaler (partial fit if supported)
            if hasattr(self.scalers['access_pattern'], 'partial_fit'):
                self.scalers['access_pattern'].partial_fit(new_features[feature_cols])
            
            # For simplicity, we'll retrain periodically as configured
            # In a real implementation, use online learning methods
    
    def _extract_features_for_update(self, new_data: pd.DataFrame, access_logs: pd.DataFrame) -> pd.DataFrame:
        """Extract features for model update."""
        # This would combine static and dynamic features
        # Similar to FeatureExtractor but for incremental updates
        
        # Simplified implementation
        features = pd.DataFrame()
        features['file_id'] = new_data['file_id']
        features['size_log'] = np.log10(new_data['size_bytes'])
        features['access_count_recent'] = access_logs.groupby('file_id').size()
        
        return features
    
    def save_model(self, path: str):
        """Save trained models to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'models': self.models,
                'scalers': self.scalers,
                'feature_importance': self.feature_importance,
                'config': self.config
            }, f)
    
    def load_model(self, path: str):
        """Load trained models from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.models = data['models']
            self.scalers = data['scalers']
            self.feature_importance = data['feature_importance']