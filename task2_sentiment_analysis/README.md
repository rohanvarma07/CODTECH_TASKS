# Task 2: Sentiment Analysis with NLP

## Overview
Perform sentiment analysis on customer reviews using TF-IDF vectorization and Logistic Regression.

## Objective
Build a complete NLP pipeline for sentiment classification:
- Text preprocessing
- TF-IDF vectorization
- Logistic Regression modeling
- Sentiment evaluation and visualization

## Dataset
Sample customer reviews dataset with three sentiment classes:
- **Positive** reviews (~40%)
- **Negative** reviews (~40%)
- **Neutral** reviews (~20%)

## Files
- `task2_sentiment_analysis.py` - Complete NLP implementation

## How to Run
```bash
cd task2_sentiment_analysis
python task2_sentiment_analysis.py
```

## Features Implemented

### 1. Text Preprocessing
- Lowercase conversion
- URL removal
- Punctuation removal
- Whitespace normalization
- Stop words handling

### 2. TF-IDF Vectorization
- Term Frequency-Inverse Document Frequency
- N-gram support (unigrams and bigrams)
- Configurable max features
- English stop words filtering

### 3. Logistic Regression Model
- Multi-class classification
- Regularization (L2)
- Cross-validation
- Probability predictions

### 4. Model Evaluation
- Accuracy score
- Precision, Recall, F1-score
- Confusion matrix
- Per-class performance metrics

### 5. Visualizations
All visualizations saved as high-quality PNG files:
- **confusion_matrix.png** - Classification results heatmap
- **sentiment_distribution.png** - Original vs predicted distribution
- **top_features.png** - Most important words per sentiment
- **sentiment_analysis_report.txt** - Detailed model report

## Output Files

After running, you'll find in the `task2_sentiment_analysis/` folder:
1. `confusion_matrix.png` - Confusion matrix visualization
2. `sentiment_distribution.png` - Sentiment distribution comparison
3. `top_features.png` - Top TF-IDF features per class
4. `sentiment_analysis_report.txt` - Complete model report

## Key NLP Concepts Covered

✅ Text preprocessing and cleaning  
✅ TF-IDF vectorization  
✅ N-gram features  
✅ Logistic Regression for text classification  
✅ Multi-class sentiment analysis  
✅ Feature importance in NLP  
✅ Model evaluation metrics  
✅ Interactive sentiment prediction  

## Deliverable
**A Jupyter notebook-style implementation** showcasing:
- ✅ Text preprocessing pipeline
- ✅ TF-IDF modeling
- ✅ Logistic Regression training
- ✅ Sentiment evaluation
- ✅ Comprehensive visualizations
- ✅ Interactive predictions

## Sample Output

```
DATASET INFORMATION:
  Total samples: 1000
  Training samples: 800
  Testing samples: 200
  Number of features: 1000

MODEL PERFORMANCE:
  Training Accuracy: 0.9875
  Testing Accuracy: 0.9450

CLASSIFICATION REPORT:
                precision    recall  f1-score   support
    negative       0.95      0.94      0.94        80
     neutral       0.92      0.90      0.91        40
    positive       0.96      0.97      0.97        80

TOP FEATURES FOR POSITIVE:
  1. amazing
  2. excellent
  3. love
  4. great
  5. fantastic

Interactive Demo:
  Review: "This product is absolutely amazing!"
  → Predicted: POSITIVE
  → Confidence: 98.5%
```

## Technologies Used
- **scikit-learn**: TfidfVectorizer, LogisticRegression
- **pandas**: Data manipulation
- **numpy**: Numerical operations
- **matplotlib/seaborn**: Visualizations
- **re/string**: Text preprocessing

---

**Author**: Rohan Varma  
**Date**: March 2026  
**Task**: Internship Task 2 - Sentiment Analysis with NLP
