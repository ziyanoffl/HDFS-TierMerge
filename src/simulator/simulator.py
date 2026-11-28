import pandas as pd
import numpy as np
import time
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import json
import os

class HDFSTierMergeSimulator:
    """Main simulation engine for HDFS-TierMerge."""
    
    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)
        self.generator = None
        self.feature_extractor = None
        self.predictor = None
        self.batching_engine = None
        self.tier_selector = None
        self.results = {}
        
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def setup_simulation(self):
        """Setup all components for simulation."""
        print("Setting up HDFS-TierMerge simulation...")
        
        # Initialize components
        from data_generator.generator import SyntheticDataGenerator
        from feature_extractor.extractor import FeatureExtractor
        from ml_predictor.predictor import TierMergePredictor
        from batching_engine.engine import TierAwareBatchingEngine
        from tier_selector.selector import TierSelector
        
        self.generator = SyntheticDataGenerator(self.config)
        self.feature_extractor = FeatureExtractor(self.config)
        self.predictor = TierMergePredictor(self.config)
        self.batching_engine = TierAwareBatchingEngine(self.config, self.predictor)
        self.tier_selector = TierSelector(self.config)
        
    def run_simulation(self, num_files: int = None):
        """Run the complete simulation."""
        if num_files is None:
            num_files = self.config['simulation']['total_files']
        
        print(f"\nStarting simulation with {num_files} files...")
        start_time = time.time()
        
        # Step 1: Generate synthetic data
        print("1. Generating synthetic dataset...")
        files = self.generator.generate_time_series_files(num_files)
        files_df = pd.DataFrame([vars(f) for f in files])
        
        # Step 2: Simulate access patterns
        print("2. Simulating access patterns...")
        access_logs = self.generator.simulate_access_patterns(files)
        
        # Step 3: Extract features
        print("3. Extracting features...")
        file_features = self.feature_extractor.extract_file_features(files_df)
        access_features = self.feature_extractor.extract_access_pattern_features(files_df, access_logs)
        
        # Step 4: Create combined features DataFrame for ML training and batching
        print("4. Creating combined feature set...")
        
        # Merge static and dynamic features
        combined_features = pd.merge(file_features, access_features, on='file_id', how='left')
        
        # Fill NaN values for files with no access logs
        access_feature_columns = [
            'access_count', 'access_frequency', 'recency_hours', 'mean_access_interval',
            'std_access_interval', 'access_interval_cv', 'burstiness', 'hourly_pattern',
            'weekly_pattern', 'access_type_ratio_read', 'access_type_ratio_scan',
            'unique_users', 'query_cooccurrence'
        ]
        
        for col in access_feature_columns:
            if col in combined_features.columns:
                combined_features[col] = combined_features[col].fillna(0)
        
        # Add access pattern labels from original files
        combined_features = pd.merge(
            combined_features, 
            files_df[['file_id', 'access_pattern']], 
            on='file_id', 
            how='left'
        )
        
        # Add other file metadata that might be needed for batching
        # But ensure we only include numeric or properly encoded features for ML
        combined_features = pd.merge(
            combined_features,
            files_df[['file_id', 'size_bytes']],  # Only numeric column
            on='file_id',
            how='left'
        )
        
        # Add encoded directory path for similarity calculation (not for ML training)
        combined_features['directory_path'] = files_df['directory_path']
        combined_features['file_type'] = files_df['file_type']
        combined_features['created_time'] = files_df['created_time']
        combined_features['source_app'] = files_df['source_app']
        combined_features['sensor_id'] = files_df['sensor_id']
        
        # Ensure all features are numeric for ML training
        # Convert any remaining object columns to numeric if possible
        for col in combined_features.columns:
            if combined_features[col].dtype == 'object' and col not in ['file_id', 'access_pattern']:
                try:
                    # Try to convert to numeric
                    combined_features[col] = pd.to_numeric(combined_features[col], errors='coerce')
                    print(f"Converted column {col} to numeric")
                except:
                    print(f"Column {col} cannot be converted to numeric, will be excluded from ML features")
        
        # Fill any NaN values from conversion
        combined_features.fillna(0, inplace=True)
        
        # Step 5: Train ML models
        print("5. Training machine learning models...")
        ml_results = self.predictor.train_access_pattern_model(combined_features)
        
        # Step 6: Create micro-batches
        print("6. Creating tier-aware micro-batches...")
        batches = self.batching_engine.create_micro_batches(combined_features)
        
        # Step 7: Select optimal tiers
        print("7. Selecting optimal storage tiers...")
        access_predictions = self.predictor.predict_access_pattern(combined_features)
        tiering_results = self.tier_selector.calculate_cost_savings(batches, access_predictions)
        
        # Step 8: Compare with baselines
        print("8. Comparing with baseline approaches...")
        baseline_results = self._compare_with_baselines(files_df, batches)
        
        # Step 9: Calculate metrics
        print("9. Calculating performance metrics...")
        metrics = self._calculate_metrics(files_df, batches, tiering_results, baseline_results)

        # Model metrics measured on the held-out test split
        metrics['model_train_accuracy'] = ml_results.get('train_accuracy', 0)
        metrics['model_accuracy'] = ml_results.get('test_accuracy', 0)
        metrics['model_precision'] = ml_results.get('test_precision', 0)
        metrics['model_recall'] = ml_results.get('test_recall', 0)
        metrics['model_f1'] = ml_results.get('test_f1', 0)
        metrics['model_test_samples'] = ml_results.get('test_samples', 0)
        
        simulation_time = time.time() - start_time
        
        self.results = {
            'files_generated': len(files_df),
            'batches_created': len(batches),
            'simulation_time_seconds': simulation_time,
            'files_df': files_df,
            'access_logs': access_logs,
            'combined_features': combined_features,
            'batches': batches,
            'tiering_results': tiering_results,
            'baseline_results': baseline_results,
            'metrics': metrics,
            'ml_feature_importance': ml_results['feature_importance'],
            'ml_sorted_features': ml_results.get('sorted_features', [])
        }
        
        print(f"\nSimulation completed in {simulation_time:.2f} seconds")
        print(f"Generated {len(files_df)} files, created {len(batches)} batches")
        print(f"Namespace reduction: {metrics['namespace_reduction']:.2%}")
        print(f"Cost savings: ${tiering_results['cost_savings']:.2f} ({tiering_results['savings_percentage']:.1f}%)")
        print(f"Model training accuracy: {metrics['model_train_accuracy']:.4f}")
        
        return self.results
    
    def _compare_with_baselines(self, files_df: pd.DataFrame, optimized_batches: List) -> Dict:
        """Compare with baseline batching strategies."""
        baselines = self.config['evaluation']['baseline_comparisons']
        results = {}
        
        for baseline in baselines:
            if baseline == 'no_merging':
                # No merging: each file is separate
                namespace_entries = len(files_df)
                avg_batch_size = files_df['size_bytes'].mean() / (1024 * 1024)  # MB
                
            elif baseline == 'size_based_merging':
                # Merge based on file size only
                batches = self._size_based_batching(files_df)
                namespace_entries = len(batches)
                avg_batch_size = np.mean([b['total_size'] for b in batches]) / (1024 * 1024)
                
            elif baseline == 'time_based_merging':
                # Merge files created in same hour
                batches = self._time_based_batching(files_df)
                namespace_entries = len(batches)
                avg_batch_size = np.mean([b['total_size'] for b in batches]) / (1024 * 1024)
                
            elif baseline == 'directory_based_merging':
                # Merge files in same directory
                batches = self._directory_based_batching(files_df)
                namespace_entries = len(batches)
                avg_batch_size = np.mean([b['total_size'] for b in batches]) / (1024 * 1024)
            
            results[baseline] = {
                'namespace_entries': namespace_entries,
                'batch_count': namespace_entries,
                'avg_batch_size_mb': avg_batch_size
            }
        
        # Add HDFS-TierMerge results
        results['hdfs_tiermerge'] = {
            'namespace_entries': len(optimized_batches),
            'batch_count': len(optimized_batches),
            'avg_batch_size_mb': np.mean([b.total_size for b in optimized_batches]) / (1024 * 1024)
        }
        
        return results
    
    def _size_based_batching(self, files_df: pd.DataFrame) -> List[Dict]:
        """Simple size-based batching strategy."""
        target_size = self.config['batching']['target_batch_size_mb'] * 1024 * 1024
        files_sorted = files_df.sort_values('size_bytes', ascending=False)
        
        batches = []
        current_batch = []
        current_size = 0
        
        for _, file in files_sorted.iterrows():
            if current_size + file['size_bytes'] > target_size:
                if current_batch:
                    batches.append({
                        'file_ids': current_batch.copy(),
                        'total_size': current_size
                    })
                current_batch = []
                current_size = 0
            
            current_batch.append(file['file_id'])
            current_size += file['size_bytes']
        
        if current_batch:
            batches.append({
                'file_ids': current_batch,
                'total_size': current_size
            })
        
        return batches
    
    def _time_based_batching(self, files_df: pd.DataFrame) -> List[Dict]:
        """Time-based batching strategy."""
        # Group by creation hour
        files_df['creation_hour'] = files_df['created_time'].dt.floor('H')
        batches = []
        
        for hour, group in files_df.groupby('creation_hour'):
            batches.append({
                'file_ids': group['file_id'].tolist(),
                'total_size': group['size_bytes'].sum()
            })
        
        return batches
    
    def _directory_based_batching(self, files_df: pd.DataFrame) -> List[Dict]:
        """Directory-based batching strategy."""
        batches = []
        
        for directory, group in files_df.groupby('directory_path'):
            batches.append({
                'file_ids': group['file_id'].tolist(),
                'total_size': group['size_bytes'].sum()
            })
        
        return batches
    
    def _calculate_metrics(self, files_df: pd.DataFrame, batches: List, 
                         tiering_results: Dict, baseline_results: Dict) -> Dict:
        """Calculate all evaluation metrics."""
        # Namespace reduction
        original_files = len(files_df)
        final_batches = len(batches)
        namespace_reduction = 1 - (final_batches / original_files)
        
        # Average batch size
        avg_batch_size = np.mean([b.total_size for b in batches]) / (1024 * 1024)  # MB
        
        # Storage efficiency
        total_size = files_df['size_bytes'].sum()
        wasted_space = sum([max(0, 128 * 1024 * 1024 - b.total_size)  # 128MB block size
                           for b in batches]) / (1024 ** 3)  # GB
        
        storage_efficiency = 1 - (wasted_space / (total_size / (1024 ** 3)))
        
        # Query performance proxy (simplified)
        # Assume each file access requires 1 unit of overhead
        # Batched files have reduced overhead based on correlation
        avg_correlation = np.mean([b.access_correlation for b in batches])
        query_performance_gain = avg_correlation * namespace_reduction * 100  # Percentage
        
        # Batch quality metrics
        avg_similarity = np.mean([b.similarity_score for b in batches])
        pattern_consistency = np.mean([1.0 if len(set([f for f in b.file_ids])) == 1 else 0.0 
                                      for b in batches])
        
        # Model metrics are filled in by run_simulation from the held-out test split
        return {
            'namespace_reduction': namespace_reduction,
            'avg_batch_size_mb': avg_batch_size,
            'storage_efficiency': storage_efficiency,
            'query_performance_gain': query_performance_gain,
            'avg_similarity_score': avg_similarity,
            'pattern_consistency': pattern_consistency,
            'wasted_space_gb': wasted_space,
            'total_size_gb': total_size / (1024 ** 3),
            'batch_count': final_batches,
            'file_count': original_files,
            'baseline_comparison': baseline_results
        }
    
    def generate_report(self, output_dir: str = "results"):
        """Generate comprehensive simulation report."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save raw results
        with open(f"{output_dir}/simulation_results.json", 'w') as f:
            # Convert non-serializable objects
            report_data = {
                'metrics': self.results['metrics'],
                'tiering_results': {
                    'total_cost_unoptimized': self.results['tiering_results']['total_cost_unoptimized'],
                    'total_cost_optimized': self.results['tiering_results']['total_cost_optimized'],
                    'cost_savings': self.results['tiering_results']['cost_savings'],
                    'savings_percentage': self.results['tiering_results']['savings_percentage'],
                    'tier_placements': {k: v for k, v in self.results['tiering_results']['tier_placements'].items()},
                    'tier_utilization': self.results['tiering_results']['tier_utilization']
                },
                'simulation_stats': {
                    'files_generated': self.results['files_generated'],
                    'batches_created': self.results['batches_created'],
                    'simulation_time': self.results['simulation_time_seconds']
                },
                'ml_feature_importance': self.results['ml_feature_importance']
            }
            json.dump(report_data, f, indent=2, default=str)
        
        # Save generated file list
        if 'files_df' in self.results:
            self.results['files_df'].to_csv(f"{output_dir}/generated_files.csv", index=False)
            print(f"Generated file list saved to {output_dir}/generated_files.csv")

        # Generate visualizations
        self._generate_visualizations(output_dir)
        
        # Generate summary markdown report
        self._generate_markdown_report(output_dir)
        
        print(f"\nReport generated in {output_dir}/")
    
    def _generate_visualizations(self, output_dir: str):
        """Generate visualization plots."""
        plt.style.use('seaborn-v0_8-darkgrid')
        
        # 1. Namespace reduction comparison
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Namespace entries comparison
        baseline_data = self.results['metrics']['baseline_comparison']
        methods = list(baseline_data.keys())
        entries = [baseline_data[m]['namespace_entries'] for m in methods]
        
        axes[0, 0].bar(methods, entries)
        axes[0, 0].set_title('Namespace Entries Comparison')
        axes[0, 0].set_ylabel('Number of Entries')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Batch size distribution
        batch_sizes = [b.total_size / (1024 * 1024) for b in self.results['batches']]
        axes[0, 1].hist(batch_sizes, bins=30, alpha=0.7)
        axes[0, 1].set_title('Batch Size Distribution')
        axes[0, 1].set_xlabel('Batch Size (MB)')
        axes[0, 1].set_ylabel('Frequency')
        
        # Tier placement
        tier_placements = self.results['tiering_results']['tier_placements']
        tiers = list(tier_placements.keys())
        batch_counts = [len(tier_placements[t]) for t in tiers]
        
        axes[0, 2].pie(batch_counts, labels=tiers, autopct='%1.1f%%')
        axes[0, 2].set_title('Batch Placement by Tier')
        
        # Feature importance
        feature_importance = self.results['ml_feature_importance']
        features = list(feature_importance.keys())[:10]  # Top 10 features
        importance = [feature_importance[f] for f in features]
        
        axes[1, 0].barh(features, importance)
        axes[1, 0].set_title('Top 10 Feature Importances')
        axes[1, 0].set_xlabel('Importance')
        
        # Access pattern distribution
        patterns = ['hot', 'warm', 'cold']
        pattern_counts = [
            len([b for b in self.results['batches'] if b.predicted_pattern == p])
            for p in patterns
        ]
        
        axes[1, 1].bar(patterns, pattern_counts)
        axes[1, 1].set_title('Batch Distribution by Predicted Pattern')
        axes[1, 1].set_ylabel('Number of Batches')
        
        # Cost savings breakdown
        cost_data = self.results['tiering_results']
        cost_labels = ['Unoptimized', 'Optimized']
        cost_values = [
            cost_data['total_cost_unoptimized'],
            cost_data['total_cost_optimized']
        ]
        
        axes[1, 2].bar(cost_labels, cost_values, color=['red', 'green'])
        axes[1, 2].set_title('Storage Cost Comparison')
        axes[1, 2].set_ylabel('Monthly Cost ($)')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/simulation_visualizations.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _generate_markdown_report(self, output_dir: str):
        """Generate markdown report."""
        metrics = self.results['metrics']
        tiering = self.results['tiering_results']
        
        # Get top features
        top_features = ""
        if 'ml_sorted_features' in self.results:
            top_features = "\n### Top 5 Most Important Features:\n"
            for feature, importance in self.results['ml_sorted_features'][:5]:
                top_features += f"- {feature}: {importance:.4f}\n"
        
        report = f"""# HDFS-TierMerge Simulation Report

## Simulation Overview
- **Files Generated**: {self.results['files_generated']:,}
- **Batches Created**: {self.results['batches_created']}
- **Simulation Time**: {self.results['simulation_time_seconds']:.2f} seconds

## Key Performance Metrics

### 1. Namespace Efficiency
- **Namespace Reduction**: {metrics['namespace_reduction']:.2%}
- **Original Files**: {metrics['file_count']:,}
- **Final Batches**: {metrics['batch_count']}
- **Average Batch Size**: {metrics['avg_batch_size_mb']:.2f} MB

### 2. Storage Optimization
- **Storage Efficiency**: {metrics['storage_efficiency']:.2%}
- **Total Data Size**: {metrics['total_size_gb']:.2f} GB
- **Wasted Space**: {metrics['wasted_space_gb']:.2f} GB

### 3. Cost Savings
- **Monthly Cost (Unoptimized)**: ${tiering['total_cost_unoptimized']:.2f}
- **Monthly Cost (Optimized)**: ${tiering['total_cost_optimized']:.2f}
- **Cost Savings**: ${tiering['cost_savings']:.2f}
- **Savings Percentage**: {tiering['savings_percentage']:.1f}%

### 4. Batch Quality
- **Average Similarity Score**: {metrics['avg_similarity_score']:.3f}
- **Pattern Consistency**: {metrics['pattern_consistency']:.2%}
- **Query Performance Gain**: {metrics['query_performance_gain']:.1f}%

### 5. Machine Learning Performance
- **Model Training Accuracy**: {metrics.get('model_train_accuracy', 0):.4f}
- **Model Accuracy (Test)**: {metrics['model_accuracy']:.2%}
- **Model Precision**: {metrics['model_precision']:.2%}
- **Model Recall**: {metrics['model_recall']:.2%}

{top_features}
## Tier Placement Summary
"""
        
        for tier, batches in tiering['tier_placements'].items():
            report += f"- **{tier.upper()}**: {len(batches)} batches\n"
        
        report += f"\n## Baseline Comparison\n"
        
        for method, data in metrics['baseline_comparison'].items():
            reduction = 1 - (data['namespace_entries'] / metrics['file_count'])
            report += f"- **{method.replace('_', ' ').title()}**: {data['namespace_entries']:,} entries ({reduction:.2%} reduction)\n"
        
        report += f"""
## Conclusion
The simulation demonstrates that HDFS-TierMerge successfully reduces namespace pressure by batching small files based on predicted access patterns and optimal storage tier placement. The approach shows significant improvements over traditional batching strategies in terms of namespace reduction, storage efficiency, and cost savings.

## Recommendations for Production Deployment
1. Start with a pilot deployment on a subset of data
2. Monitor model accuracy and retrain periodically
3. Adjust tier cost models based on actual infrastructure costs
4. Implement gradual rollout with A/B testing

---
*Generated by HDFS-TierMerge Simulator on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        with open(f"{output_dir}/simulation_report.md", 'w') as f:
            f.write(report)