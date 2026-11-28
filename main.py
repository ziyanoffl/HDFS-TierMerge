#!/usr/bin/env python3
"""
HDFS-TierMerge: Machine Learning-Driven Tier-Aware Micro-Batching 
for Small File Optimization in Modern Data Lakes

Main entry point for simulation and evaluation.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from simulator.simulator import HDFSTierMergeSimulator

def main():
    parser = argparse.ArgumentParser(
        description='HDFS-TierMerge Simulation System',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--files',
        type=int,
        default=None,
        help='Number of files to simulate (overrides config)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='results',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Run quick simulation with 10,000 files'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("HDFS-TierMerge Simulation System")
    print("Machine Learning-Driven Tier-Aware Micro-Batching")
    print("=" * 70)
    
    # Initialize simulator
    simulator = HDFSTierMergeSimulator(args.config)
    simulator.setup_simulation()
    
    # Determine number of files
    num_files = args.files
    if args.quick:
        num_files = 10000
        print("\nRunning quick simulation with 10,000 files...")
    
    # Run simulation
    results = simulator.run_simulation(num_files)
    
    # Generate report
    simulator.generate_report(args.output)
    
    print("\n" + "=" * 70)
    print("Simulation Complete!")
    print(f"Results saved to: {args.output}/")
    print("=" * 70)

if __name__ == "__main__":
    main()
