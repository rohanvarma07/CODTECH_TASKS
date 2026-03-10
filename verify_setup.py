#!/usr/bin/env python3
"""
Quick Test Script - Verify all tasks are working
Author: Rohan Varma
Date: March 2026
"""

import sys
import os

def test_imports():
    """Test if all required packages can be imported"""
    print("="*80)
    print("Testing Package Imports...")
    print("="*80)
    
    packages = {
        'numpy': 'np',
        'pandas': 'pd',
        'matplotlib.pyplot': 'plt',
        'seaborn': 'sns',
        'sklearn': None,
        'scipy': None,
        'jupyter': None,
        'plotly': None
    }
    
    all_passed = True
    
    for package, alias in packages.items():
        try:
            if alias:
                exec(f"import {package} as {alias}")
            else:
                exec(f"import {package}")
            print(f"✅ {package:25} - OK")
        except ImportError as e:
            print(f"❌ {package:25} - FAILED: {e}")
            all_passed = False
    
    print("="*80)
    if all_passed:
        print("✅ All packages imported successfully!")
        return True
    else:
        print("❌ Some packages failed to import")
        return False


def check_file_structure():
    """Check if all required files exist"""
    print("\n" + "="*80)
    print("Checking File Structure...")
    print("="*80)
    
    required_files = [
        'README.md',
        'SETUP.md',
        'STATUS_REPORT.md',
        'requirements.txt',
        'run_all_tasks.py',
        'task1_data_preprocessing/task1_eda.py',
        'task1_data_preprocessing/README.md',
        'task2_linear_regression/task2_linear_regression.py',
        'task2_linear_regression/README.md',
        'task3_classification/task3_classification.py',
        'task3_classification/README.md',
        'task4_clustering/task4_clustering.py',
        'task4_clustering/README.md',
    ]
    
    all_exist = True
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    for file in required_files:
        filepath = os.path.join(project_root, file)
        if os.path.exists(filepath):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} - NOT FOUND")
            all_exist = False
    
    print("="*80)
    if all_exist:
        print("✅ All required files exist!")
        return True
    else:
        print("❌ Some required files are missing")
        return False


def main():
    """Main test function"""
    print("\n" + "="*80)
    print("MACHINE LEARNING PROJECT - QUICK VERIFICATION TEST")
    print("="*80 + "\n")
    
    # Test imports
    imports_ok = test_imports()
    
    # Check file structure
    files_ok = check_file_structure()
    
    # Final summary
    print("\n" + "="*80)
    print("VERIFICATION SUMMARY")
    print("="*80)
    print(f"Package Imports: {'✅ PASSED' if imports_ok else '❌ FAILED'}")
    print(f"File Structure:  {'✅ PASSED' if files_ok else '❌ FAILED'}")
    print("="*80)
    
    if imports_ok and files_ok:
        print("\n🎉 SUCCESS! Project is ready to run!")
        print("\nNext steps:")
        print("  1. Run all tasks: python run_all_tasks.py")
        print("  2. Or run individual tasks from their respective folders")
        print("="*80)
        return 0
    else:
        print("\n⚠️  WARNING! Some tests failed.")
        print("Please check the errors above and fix them before running.")
        print("="*80)
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
