import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Set
from dataclasses import dataclass
from queue import PriorityQueue
import networkx as nx
from datetime import datetime

@dataclass
class Batch:
    """Represents a batch of files to be merged."""
    batch_id: str
    file_ids: List[str]
    total_size: int
    predicted_pattern: str
    similarity_score: float
    access_correlation: float
    creation_time: datetime
    
class TierAwareBatchingEngine:
    """Engine for creating tier-aware micro-batches."""
    
    def __init__(self, config: Dict, predictor):
        self.config = config
        self.predictor = predictor
        self.batches = []
        self.file_to_batch = {}
        
    def create_micro_batches(self, 
                           files_df: pd.DataFrame,
                           similarity_matrix: np.ndarray = None) -> List[Batch]:
        """Create optimal micro-batches based on predictions."""
        print(f"Creating micro-batches for {len(files_df)} files...")
        
        # Step 1: Predict access patterns
        predictions = self.predictor.predict_access_pattern(files_df)
        files_df = pd.merge(files_df, predictions, on='file_id')
        
        # Optimization: Pre-compute feature vectors and lookup maps
        print("Pre-computing feature vectors...")
        feature_vectors = self.predictor._extract_similarity_features(files_df)
        self.file_vectors = dict(zip(files_df['file_id'], feature_vectors))
        self.file_records = files_df.set_index('file_id').to_dict('index')
        
        # Step 2: Group by predicted pattern
        hot_files = files_df[files_df['predicted_pattern'] == 'hot']
        warm_files = files_df[files_df['predicted_pattern'] == 'warm']
        cold_files = files_df[files_df['predicted_pattern'] == 'cold']
        
        # Step 3: Create batches for each pattern group
        print("Grouping files...")
        hot_batches = self._batch_files_by_similarity(hot_files, 'hot')
        warm_batches = self._batch_files_by_similarity(warm_files, 'warm')
        cold_batches = self._batch_files_by_similarity(cold_files, 'cold')
        
        # Combine all batches
        all_batches = hot_batches + warm_batches + cold_batches
        
        # Step 4: Optimize batch sizes
        print("Optimizing batch sizes...")
        optimized_batches = self._optimize_batch_sizes(all_batches)
        
        self.batches = optimized_batches
        
        # Create mapping from file to batch
        for batch in optimized_batches:
            for file_id in batch.file_ids:
                self.file_to_batch[file_id] = batch.batch_id
        
        return optimized_batches
    
    def _batch_files_by_similarity(self, files: pd.DataFrame, pattern: str) -> List[Batch]:
        """Batch files based on similarity metrics."""
        if len(files) == 0:
            return []
        
        batches = []
        target_size = self.config['batching']['target_batch_size_mb'] * 1024 * 1024
        max_files = self.config['batching']['max_files_per_batch']
        
        # Sort files by size (largest first for better packing)
        files = files.sort_values('size_bytes', ascending=False)
        
        current_batch_files = []
        current_batch_size = 0
        
        for _, file in files.iterrows():
            file_id = file['file_id']
            file_size = file['size_bytes']
            
            # Check if adding this file would exceed limits
            if (current_batch_size + file_size > target_size or 
                len(current_batch_files) >= max_files):
                
                # Create batch if we have files
                if current_batch_files:
                    batch = self._create_batch(current_batch_files, pattern)
                    batches.append(batch)
                    current_batch_files = []
                    current_batch_size = 0
            
            # Add file to current batch
            current_batch_files.append(file_id)
            current_batch_size += file_size
        
        # Create final batch
        if current_batch_files:
            batch = self._create_batch(current_batch_files, pattern)
            batches.append(batch)
        
        return batches
    
    def _create_batch(self, file_ids: List[str], pattern: str) -> Batch:
        """Create a batch object with optimized calculations."""
        # Calculate size using pre-computed records
        batch_size = sum(self.file_records[fid]['size_bytes'] for fid in file_ids)
        
        # Calculate similarity score (average pairwise similarity)
        # Optimized to avoid DataFrame lookups
        similarity_scores = []
        
        # Extract vectors for this batch
        vectors = [self.file_vectors[fid] for fid in file_ids]
        
        if len(file_ids) > 1:
            for i in range(len(file_ids)):
                v1 = vectors[i]
                for j in range(i+1, len(file_ids)):
                    v2 = vectors[j]
                    
                    # Manual cosine similarity to avoid overhead
                    norm1 = np.linalg.norm(v1)
                    norm2 = np.linalg.norm(v2)
                    
                    if norm1 > 0 and norm2 > 0:
                        sim = np.dot(v1, v2) / (norm1 * norm2)
                    else:
                        sim = 0.0
                        
                    # Apply pattern boost (same logic as predictor)
                    # Since we grouped by pattern, they should match
                    sim *= 1.2
                    
                    similarity_scores.append(sim)
        
        avg_similarity = np.mean(similarity_scores) if similarity_scores else 1.0
        
        # Calculate access correlation using cached records
        access_correlation = self._calculate_access_correlation_optimized(file_ids)
        
        return Batch(
            batch_id=f"batch_{len(self.batches)}_{pattern}",
            file_ids=file_ids,
            total_size=batch_size,
            predicted_pattern=pattern,
            similarity_score=avg_similarity,
            access_correlation=access_correlation,
            creation_time=datetime.now()
        )
        
    def _calculate_access_correlation_optimized(self, file_ids: List[str]) -> float:
        """Calculate access pattern correlation using cached records."""
        if len(file_ids) < 2:
            return 1.0
            
        patterns = [self.file_records[fid]['predicted_pattern'] for fid in file_ids]
        confidences = [self.file_records[fid]['confidence'] for fid in file_ids]
        
        # Check if all files have same predicted pattern
        if len(set(patterns)) == 1:
            correlation = 1.0
        else:
            # Calculate pattern consistency
            pattern_counts = {}
            for p in patterns:
                pattern_counts[p] = pattern_counts.get(p, 0) + 1
            dominant_pattern_ratio = max(pattern_counts.values()) / len(patterns)
            correlation = dominant_pattern_ratio
        
        # Weight by prediction confidence
        avg_confidence = np.mean(confidences) if confidences else 0.0
        weighted_correlation = correlation * avg_confidence
        
        return weighted_correlation
    
    def _calculate_access_correlation(self, file_ids: List[str], files_df: pd.DataFrame) -> float:
        """Calculate access pattern correlation within batch."""
        if len(file_ids) < 2:
            return 1.0
        
        patterns = files_df[files_df['file_id'].isin(file_ids)]['predicted_pattern'].values
        confidences = files_df[files_df['file_id'].isin(file_ids)]['confidence'].values
        
        # Check if all files have same predicted pattern
        if len(set(patterns)) == 1:
            correlation = 1.0
        else:
            # Calculate pattern consistency
            pattern_counts = {}
            for pattern in patterns:
                pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
            dominant_pattern_ratio = max(pattern_counts.values()) / len(patterns)
            correlation = dominant_pattern_ratio
        
        # Weight by prediction confidence
        avg_confidence = np.mean(confidences)
        weighted_correlation = correlation * avg_confidence
        
        return weighted_correlation
    
    def _optimize_batch_sizes(self, batches: List[Batch]) -> List[Batch]:
        """Optimize batch sizes to meet target constraints."""
        target_size = self.config['batching']['target_batch_size_mb'] * 1024 * 1024
        min_size = target_size * 0.5  # Minimum 50% of target
        
        optimized_batches = []
        
        for batch in batches:
            if batch.total_size < min_size:
                # Try to merge with other small batches of same pattern
                merged = False
                for other_batch in optimized_batches:
                    if (other_batch.predicted_pattern == batch.predicted_pattern and
                        other_batch.total_size + batch.total_size <= target_size):
                        
                        # Merge batches
                        other_batch.file_ids.extend(batch.file_ids)
                        other_batch.total_size += batch.total_size
                        
                        # Recalculate metrics
                        # (In production, this would be more sophisticated)
                        merged = True
                        break
                
                if not merged:
                    # Keep small batch as is
                    optimized_batches.append(batch)
            else:
                optimized_batches.append(batch)
        
        return optimized_batches
    
    def get_batch_recommendations(self, files_df: pd.DataFrame) -> pd.DataFrame:
        """Get batch recommendations for each file."""
        if not self.batches:
            self.create_micro_batches(files_df)
        
        recommendations = []
        for batch in self.batches:
            for file_id in batch.file_ids:
                recommendations.append({
                    'file_id': file_id,
                    'batch_id': batch.batch_id,
                    'batch_pattern': batch.predicted_pattern,
                    'batch_size_mb': batch.total_size / (1024 * 1024),
                    'similarity_score': batch.similarity_score,
                    'access_correlation': batch.access_correlation,
                    'files_in_batch': len(batch.file_ids)
                })
        
        return pd.DataFrame(recommendations)
