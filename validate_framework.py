"""
HDFS-TierMerge Validation Script
Tests all components and saves results to VALIDATION_RESULTS.txt
"""

import sys
import os
from datetime import datetime
from pathlib import Path

# Results storage
results = []

def log(message):
    """Log message to both console and results list."""
    print(message)
    results.append(message)

def section(title):
    """Print section header."""
    line = "=" * 70
    log(f"\n{line}")
    log(f"  {title}")
    log(line)

def test_project_structure():
    """Verify all files and directories exist."""
    section("1. PROJECT STRUCTURE VALIDATION")
    
    expected_files = [
        'main.py',
        'example_usage.py',
        'run_all_tests.py',
        'requirements.txt',
        'README.md',
        'config/config.yaml',
        'src/__init__.py',
        'src/data_generator/__init__.py',
        'src/data_generator/generator.py',
        'src/feature_extractor/__init__.py',
        'src/feature_extractor/extractor.py',
        'src/ml_predictor/__init__.py',
        'src/ml_predictor/predictor.py',
        'src/batching_engine/__init__.py',
        'src/batching_engine/engine.py',
        'src/tier_selector/__init__.py',
        'src/tier_selector/selector.py',
        'src/simulator/__init__.py',
        'src/simulator/simulator.py',
        'src/evaluation/__init__.py',
        'tests/__init__.py',
        'tests/test_tiermerge.py',
        'notebooks/analysis.ipynb'
    ]
    
    missing = []
    present = []
    
    for file in expected_files:
        if os.path.exists(file):
            present.append(file)
            log(f"  ✓ {file}")
        else:
            missing.append(file)
            log(f"  ✗ MISSING: {file}")
    
    log(f"\nSummary: {len(present)}/{len(expected_files)} files present")
    
    return {
        'total': len(expected_files),
        'present': len(present),
        'missing': len(missing),
        'missing_files': missing
    }

def count_lines_of_code():
    """Count total lines of code."""
    section("2. CODE STATISTICS")
    
    python_files = list(Path('src').rglob('*.py'))
    python_files.extend(list(Path('tests').rglob('*.py')))
    python_files.extend([Path('main.py'), Path('example_usage.py')])
    
    total_lines = 0
    file_stats = {}
    
    for file in python_files:
        if file.exists():
            with open(file, 'r', encoding='utf-8') as f:
                lines = len(f.readlines())
                total_lines += lines
                file_stats[str(file)] = lines
                log(f"  {file.name:30s} {lines:5d} lines")
    
    log(f"\n  Total Python code: {total_lines:,} lines")
    
    return {
        'total_lines': total_lines,
        'file_count': len(python_files),
        'files': file_stats
    }

def test_code_syntax():
    """Test that all Python files have valid syntax."""
    section("3. SYNTAX VALIDATION")
    
    python_files = list(Path('src').rglob('*.py'))
    python_files.extend(list(Path('tests').rglob('*.py')))
    python_files.extend([Path('main.py'), Path('example_usage.py'), Path('run_all_tests.py')])
    
    valid = []
    invalid = []
    
    for file in python_files:
        if file.exists():
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    compile(f.read(), str(file), 'exec')
                valid.append(str(file))
                log(f"  ✓ {file}")
            except SyntaxError as e:
                invalid.append(str(file))
                log(f"  ✗ {file}: {e}")
    
    log(f"\nSummary: {len(valid)}/{len(python_files)} files have valid syntax")
    
    return {
        'total': len(python_files),
        'valid': len(valid),
        'invalid': len(invalid),
        'invalid_files': invalid
    }

def test_imports():
    """Test module structure (not actual imports since dependencies may not be installed)."""
    section("4. MODULE STRUCTURE CHECK")
    
    modules = {
        'Data Generator': 'src/data_generator/generator.py',
        'Feature Extractor': 'src/feature_extractor/extractor.py',
        'ML Predictor': 'src/ml_predictor/predictor.py',
        'Batching Engine': 'src/batching_engine/engine.py',
        'Tier Selector': 'src/tier_selector/selector.py',
        'Simulator': 'src/simulator/simulator.py'
    }
    
    checks = {}
    
    for name, path in modules.items():
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
                # Check for key class definitions
                has_class = 'class ' in content
                has_imports = 'import ' in content
                has_docstring = '"""' in content or "'''" in content
                
                checks[name] = {
                    'exists': True,
                    'has_class': has_class,
                    'has_imports': has_imports,
                    'has_docstring': has_docstring
                }
                
                status = "✓" if all([has_class, has_imports, has_docstring]) else "⚠"
                log(f"  {status} {name:20s} - Class: {has_class}, Imports: {has_imports}, Docs: {has_docstring}")
        else:
            checks[name] = {'exists': False}
            log(f"  ✗ {name} - File not found")
    
    return checks

def test_configuration():
    """Validate configuration file."""
    section("5. CONFIGURATION VALIDATION")
    
    config_path = 'config/config.yaml'
    
    if not os.path.exists(config_path):
        log(f"  ✗ Configuration file not found: {config_path}")
        return {'valid': False}
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Check for key sections
        required_sections = [
            'simulation:',
            'storage_tiers:',
            'ml_model:',
            'batching:',
            'evaluation:'
        ]
        
        missing = []
        for section in required_sections:
            if section in content:
                log(f"  ✓ Section found: {section}")
            else:
                missing.append(section)
                log(f"  ✗ Missing section: {section}")
        
        log(f"\n  Configuration: {len(required_sections) - len(missing)}/{len(required_sections)} sections present")
        
        return {
            'valid': len(missing) == 0,
            'sections_found': len(required_sections) - len(missing),
            'total_sections': len(required_sections),
            'missing': missing
        }
        
    except Exception as e:
        log(f"  ✗ Error reading configuration: {e}")
        return {'valid': False, 'error': str(e)}

def test_documentation():
    """Check documentation files."""
    section("6. DOCUMENTATION CHECK")
    
    doc_files = {
        'README.md': ['Installation', 'Usage', 'Features'],
        'requirements.txt': ['numpy', 'pandas', 'scikit-learn']
    }
    
    doc_results = {}
    
    for doc, keywords in doc_files.items():
        if os.path.exists(doc):
            with open(doc, 'r', encoding='utf-8') as f:
                content = f.read()
            
            found_keywords = [kw for kw in keywords if kw in content]
            doc_results[doc] = {
                'exists': True,
                'keywords_found': len(found_keywords),
                'total_keywords': len(keywords)
            }
            
            log(f"  ✓ {doc:20s} - {len(found_keywords)}/{len(keywords)} key sections found")
        else:
            doc_results[doc] = {'exists': False}
            log(f"  ✗ {doc} - Not found")
    
    return doc_results

def main():
    """Run all validation tests."""
    log("=" * 70)
    log("HDFS-TIERMERGE FRAMEWORK VALIDATION")
    log("=" * 70)
    log(f"Validation started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Working directory: {os.getcwd()}")
    
    all_results = {}
    
    # Run all tests
    all_results['structure'] = test_project_structure()
    all_results['code_stats'] = count_lines_of_code()
    all_results['syntax'] = test_code_syntax()
    all_results['modules'] = test_imports()
    all_results['config'] = test_configuration()
    all_results['documentation'] = test_documentation()
    
    # Final summary
    section("VALIDATION SUMMARY")
    
    log(f"\n  Files Present: {all_results['structure']['present']}/{all_results['structure']['total']}")
    log(f"  Total Code Lines: {all_results['code_stats']['total_lines']:,}")
    log(f"  Syntax Valid: {all_results['syntax']['valid']}/{all_results['syntax']['total']}")
    log(f"  Configuration: {'✓ Valid' if all_results['config'].get('valid', False) else '✗ Invalid'}")
    
    # Overall status
    structure_ok = all_results['structure']['missing'] == 0
    syntax_ok = all_results['syntax']['invalid'] == 0
    config_ok = all_results['config'].get('valid', False)
    
    overall_status = "PASSED" if all([structure_ok, syntax_ok, config_ok]) else "NEEDS ATTENTION"
    
    log(f"\n  Overall Status: {overall_status}")
    
    log(f"\nValidation completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Save results to file
    output_file = 'VALIDATION_RESULTS.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(results))
    
    log(f"\n{'='*70}")
    log(f"Results saved to: {output_file}")
    log(f"{'='*70}")
    
    # Also save a JSON summary
    import json
    json_file = 'VALIDATION_SUMMARY.json'
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'overall_status': overall_status,
            'results': all_results
        }, f, indent=2, default=str)
    
    log(f"JSON summary saved to: {json_file}")

if __name__ == '__main__':
    main()
