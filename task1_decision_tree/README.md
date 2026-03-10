# Task 1: Decision Tree Implementation

## Overview
Build and visualize a Decision Tree model using scikit-learn to classify or predict outcomes on a chosen dataset.

## Objective
Implement a comprehensive Decision Tree model with:
- Model training and evaluation
- Tree visualization
- Hyperparameter tuning
- Feature importance analysis
- Performance metrics

## Dataset
Uses the **Iris dataset** (classic multi-class classification):
- 150 samples
- 4 features (sepal length, sepal width, petal length, petal width)
- 3 classes (Setosa, Versicolor, Virginica)

## Files
- `task1_decision_tree.py` - Complete implementation with visualization

## How to Run
```bash
cd task1_decision_tree
python task1_decision_tree.py
```

## Features Implemented

### 1. Model Training
- Decision Tree Classifier with configurable hyperparameters
- Cross-validation for robust evaluation
- Train/test split with stratification

### 2. Model Evaluation
- Accuracy score
- Classification report (precision, recall, f1-score)
- Confusion matrix
- Cross-validation scores

### 3. Visualizations
All visualizations are saved as high-quality PNG files:
- **decision_tree_visualization.png** - Tree structure diagram
- **decision_tree_optimized.png** - Optimized tree after tuning
- **confusion_matrix.png** - Heatmap of predictions
- **feature_importance.png** - Bar chart of feature importance

### 4. Hyperparameter Tuning
Uses GridSearchCV to find optimal parameters:
- max_depth
- min_samples_split
- min_samples_leaf
- criterion (gini/entropy)

### 5. Analysis Output
- **decision_tree_report.txt** - Comprehensive model report

## Output Files

After running, you'll find in the `task1_decision_tree/` folder:
1. `decision_tree_visualization.png` - Initial tree visualization
2. `decision_tree_optimized.png` - Optimized tree visualization  
3. `confusion_matrix.png` - Confusion matrix heatmap
4. `feature_importance.png` - Feature importance chart
5. `decision_tree_report.txt` - Detailed model report

## Key Concepts Covered

✅ Decision Tree algorithm  
✅ Classification metrics  
✅ Tree pruning (max_depth control)  
✅ Feature importance  
✅ Cross-validation  
✅ Hyperparameter optimization  
✅ Model visualization  
✅ Confusion matrix analysis  

## Deliverable
**A complete notebook-style implementation** with:
- Model visualization ✅
- Comprehensive analysis ✅
- Performance metrics ✅
- Feature importance ✅
- Hyperparameter tuning ✅

## Sample Output

```
Model Information:
  Tree Depth: 5
  Number of Leaves: 12
  Number of Features: 4

Performance Metrics:
  Training Accuracy: 0.9917
  Testing Accuracy: 0.9667

Cross-Validation Scores:
  Mean CV Score: 0.9500 (+/- 0.0632)

Feature Importance Ranking:
  1. petal length (cm): 0.5659
  2. petal width (cm): 0.4205
  3. sepal length (cm): 0.0118
  4. sepal width (cm): 0.0018
```

---

**Author**: Rohan Varma  
**Date**: March 2026  
**Task**: Internship Task 1 - Decision Tree Implementation
