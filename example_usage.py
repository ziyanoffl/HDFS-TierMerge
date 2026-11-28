#!/usr/bin/env python3
"""
Example usage script for HDFS-TierMerge.

This script demonstrates basic usage of the simulator.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from simulator.simulator import HDFSTierMergeSimulator

def main():
    """Run a simple example simulation."""
    print("HDFS-TierMerge Example")
    print("=" * 50)
    
    # Initialize simulator
    print("\n1. Initializing simulator...")
    simulator = HDFSTierMergeSimulator('config/config.yaml')
    simulator.setup_simulation()
    
    # Run simulation with 1000 files (quick demo)
    print("\n2. Running simulation with 1,000 files...")
    results = simulator.run_simulation(1000)
    
    # Display key results
    print("\n" + "=" * 50)
    print("KEY RESULTS:")
    print("=" * 50)
    print(f"Namespace Reduction: {results['metrics']['namespace_reduction']:.2%}")
    print(f"Cost Savings: ${results['tiering_results']['cost_savings']:.2f}")
    print(f"Savings %: {results['tiering_results']['savings_percentage']:.1f}%")
    print(f"Storage Efficiency: {results['metrics']['storage_efficiency']:.2%}")
    
    # Generate report
    print("\n3. Generating report...")
    simulator.generate_report('example_results')
    
    print("\n" + "=" * 50)
    print("Example complete! Check example_results/ for detailed report.")
    print("=" * 50)

if __name__ == "__main__":
    main()
