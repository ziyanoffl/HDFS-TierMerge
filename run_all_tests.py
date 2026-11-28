#!/usr/bin/env python3
"""
Comprehensive test and validation script for HDFS-TierMerge.
This script tests all components and saves results to a file.
"""

import sys
import os
from pathlib import Path
from datetime import datetime
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

class TestLogger:
    """Logger that captures all output to a file and console."""
    
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log_file = open(filename, 'w', encoding='utf-8')
        
    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()
        
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()
        
    def close(self):
        self.log_file.close()

def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def test_imports():
    """Test that all modules can be imported."""
    print_section("TESTING MODULE IMPORTS")
    
    modules_to_test = [
        ('data_generator.generator', 'SyntheticDataGenerator'),
        ('feature_extractor.extractor', 'FeatureExtractor'),
        ('ml_predictor.predictor', 'TierMergePredictor'),
        ('batching_engine.engine', 'TierAwareBatchingEngine'),
        ('tier_selector.selector', 'TierSelector'),
        ('simulator.simulator', 'HDFSTierMergeSimulator'),
    ]
    
    results = {}
    for module_name, class_name in modules_to_test:
        try:
            module = __import__(module_name, fromlist=[class_name])
            getattr(module, class_name)
            print(f"✓ {module_name}.{class_name}")
            results[module_name] = "SUCCESS"
        except ImportError as e:
            print(f"✗ {module_name}.{class_name} - FAILED: {e}")
            results[module_name] = f"FAILED: {e}"
        except AttributeError as e:
            print(f"✗ {module_name}.{class_name} - MISSING: {e}")
            results[module_name] = f"MISSING: {e}"
    
    return results

def test_data_generator():
    """Test the data generator component."""
    print_section("TESTING DATA GENERATOR")
    
    try:
        from data_generator.generator import SyntheticDataGenerator
        import pandas as pd
        
        config = {
            'simulation': {
                'file_size_range': [1024, 10240],
                'hot_files_ratio': 0.1,
                'warm_files_ratio': 0.3,
                'cold_files_ratio': 0.6,
                'time_periods': 7,
                'partitions': ['year', 'month', 'day']
            }
        }
        
        generator = SyntheticDataGenerator(config)
        print("Creating 100 synthetic files...")
        files = generator.generate_time_series_files(100)
        
        print(f"✓ Generated {len(files)} files")
        print(f"✓ File size range: {min(f.size_bytes for f in files)} - {max(f.size_bytes for f in files)} bytes")
        
        # Check access patterns
        patterns = [f.access_pattern for f in files]
        hot_count = patterns.count('hot')
        warm_count = patterns.count('warm')
        cold_count = patterns.count('cold')
        
        print(f"✓ Access patterns - Hot: {hot_count}, Warm: {warm_count}, Cold: {cold_count}")
        
        # Test access pattern simulation
        print("Simulating access patterns...")
        access_logs = generator.simulate_access_patterns(files)
        print(f"✓ Generated {len(access_logs)} access log entries")
        
        return "SUCCESS"
        
    except Exception as e:
        print(f"✗ Data generator test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return f"FAILED: {e}"

def test_feature_extractor():
    """Test the feature extractor component."""
    print_section("TESTING FEATURE EXTRACTOR")
    
    try:
        from data_generator.generator import SyntheticDataGenerator
        from feature_extractor.extractor import FeatureExtractor
        import pandas as pd
        from datetime import datetime
        
        config = {
            'simulation': {
                'file_size_range': [1024, 10240],
                'hot_files_ratio': 0.1,
                'warm_files_ratio': 0.3,
                'cold_files_ratio': 0.6,
                'time_periods': 7,
                'partitions': ['year', 'month', 'day']
            }
        }
        
        # Generate sample data
        generator = SyntheticDataGenerator(config)
        files = generator.generate_time_series_files(50)
        files_df = pd.DataFrame([vars(f) for f in files])
        access_logs = generator.simulate_access_patterns(files)
        
        # Extract features
        extractor = FeatureExtractor(config)
        print("Extracting file features...")
        file_features = extractor.extract_file_features(files_df)
        print(f"✓ Extracted {len(file_features.columns)} file features for {len(file_features)} files")
        
        print("Extracting access pattern features...")
        access_features = extractor.extract_access_pattern_features(files_df, access_logs)
        print(f"✓ Extracted {len(access_features.columns)} access features for {len(access_features)} files")
        
        return "SUCCESS"
        
    except Exception as e:
        print(f"✗ Feature extractor test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return f"FAILED: {e}"

def run_mini_simulation():
    """Run a mini simulation with 500 files."""
    print_section("RUNNING MINI SIMULATION (500 files)")
    
    try:
        from simulator.simulator import HDFSTierMergeSimulator
        import time
        
        # Create a temporary config
        temp_config_path = 'test_config_temp.yaml'
        config_content = """
project:
  name: "HDFS-TierMerge-Test"
  version: "1.0.0"

simulation:
  total_files: 500
  file_size_range: [1024, 102400]
  hot_files_ratio: 0.10
  warm_files_ratio: 0.30
  cold_files_ratio: 0.60
  time_periods: 7
  partitions: ["year", "month", "day"]
  
storage_tiers:
  nvme:
    name: "NVMe_SSD"
    cost_per_gb: 0.20
    iops: 100000
    latency_ms: 0.1
  ssd:
    name: "SATA_SSD"
    cost_per_gb: 0.10
    iops: 50000
    latency_ms: 0.5
  hdd:
    name: "HDD"
    cost_per_gb: 0.03
    iops: 200
    latency_ms: 10

ml_model:
  type: "random_forest"
  n_estimators: 50
  max_depth: 8
  learning_rate: 0.1
  train_test_split: 0.8
  update_frequency: 24
  
batching:
  target_batch_size_mb: 128
  max_files_per_batch: 1000
  min_similarity_score: 0.7
  access_correlation_threshold: 0.8
  
evaluation:
  metrics:
    - "namespace_reduction"
    - "query_performance_gain"
    - "storage_cost_saving"
    - "batching_overhead"
    - "model_accuracy"
  baseline_comparisons:
    - "no_merging"
    - "size_based_merging"
    - "time_based_merging"
    - "directory_based_merging"
"""
        
        with open(temp_config_path, 'w') as f:
            f.write(config_content)
        
        # Run simulation
        print("Initializing simulator...")
        simulator = HDFSTierMergeSimulator(temp_config_path)
        simulator.setup_simulation()
        
        print("Running simulation...")
        start_time = time.time()
        results = simulator.run_simulation(500)
        end_time = time.time()
        
        print(f"\n✓ Simulation completed in {end_time - start_time:.2f} seconds")
        print(f"✓ Files generated: {results['files_generated']}")
        print(f"✓ Batches created: {results['batches_created']}")
        print(f"✓ Namespace reduction: {results['metrics']['namespace_reduction']:.2%}")
        print(f"✓ Cost savings: ${results['tiering_results']['cost_savings']:.2f} ({results['tiering_results']['savings_percentage']:.1f}%)")
        print(f"✓ Storage efficiency: {results['metrics']['storage_efficiency']:.2%}")
        
        # Generate report
        print("\nGenerating test report...")
        simulator.generate_report('test_results')
        print("✓ Test report saved to test_results/")
        
        # Save detailed results
        detailed_results = {
            'simulation_time_seconds': end_time - start_time,
            'files_generated': results['files_generated'],
            'batches_created': results['batches_created'],
            'metrics': results['metrics'],
            'tiering_results': {
                'total_cost_unoptimized': results['tiering_results']['total_cost_unoptimized'],
                'total_cost_optimized': results['tiering_results']['total_cost_optimized'],
                'cost_savings': results['tiering_results']['cost_savings'],
                'savings_percentage': results['tiering_results']['savings_percentage'],
                'tier_utilization': results['tiering_results']['tier_utilization']
            }
        }
        
        # Cleanup temp config
        os.remove(temp_config_path)
        
        return "SUCCESS", detailed_results
        
    except Exception as e:
        print(f"✗ Mini simulation FAILED: {e}")
        import traceback
        traceback.print_exc()
        return f"FAILED: {e}", None

def main():
    """Main test execution."""
    # Setup logging
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f'test_results_{timestamp}.txt'
    
    logger = TestLogger(log_file)
    sys.stdout = logger
    
    print("=" * 70)
    print("HDFS-TIERMERGE COMPREHENSIVE TEST SUITE")
    print("=" * 70)
    print(f"Test started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results will be saved to: {log_file}")
    
    all_results = {
        'test_time': datetime.now().isoformat(),
        'tests': {}
    }
    
    # Test 1: Module imports
    import_results = test_imports()
    all_results['tests']['imports'] = import_results
    
    # Test 2: Data generator
    data_gen_result = test_data_generator()
    all_results['tests']['data_generator'] = data_gen_result
    
    # Test 3: Feature extractor
    feature_ext_result = test_feature_extractor()
    all_results['tests']['feature_extractor'] = feature_ext_result
    
    # Test 4: Mini simulation
    sim_result, sim_details = run_mini_simulation()
    all_results['tests']['mini_simulation'] = sim_result
    if sim_details:
        all_results['simulation_details'] = sim_details
    
    # Summary
    print_section("TEST SUMMARY")
    print(f"Module Imports: {len([r for r in import_results.values() if r == 'SUCCESS'])}/{len(import_results)} passed")
    print(f"Data Generator: {data_gen_result}")
    print(f"Feature Extractor: {feature_ext_result}")
    print(f"Mini Simulation: {sim_result}")
    
    # Save JSON results
    json_file = f'test_results_{timestamp}.json'
    with open(json_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\n✓ JSON results saved to: {json_file}")
    print(f"✓ Text log saved to: {log_file}")
    
    print(f"\nTest completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Close logger
    logger.close()
    sys.stdout = logger.terminal
    
    print(f"\n{'='*70}")
    print(f"TESTING COMPLETE!")
    print(f"Results saved to:")
    print(f"  - {log_file}")
    print(f"  - {json_file}")
    print(f"  - test_results/ (simulation reports)")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
