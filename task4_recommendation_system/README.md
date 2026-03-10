# Task 4: Recommendation System

## Overview
This task implements a comprehensive **Recommendation System** using collaborative filtering and matrix factorization techniques. The system provides personalized movie recommendations with multiple algorithms and evaluation metrics.

## Implemented Methods

### 1. User-based Collaborative Filtering
- Finds similar users based on rating patterns
- Recommends items that similar users liked
- Uses cosine similarity for user-user matching

### 2. Item-based Collaborative Filtering
- Finds similar items based on user ratings
- Recommends items similar to what the user liked
- Uses cosine similarity for item-item matching

### 3. Matrix Factorization (SVD)
- Singular Value Decomposition for dimensionality reduction
- Learns latent factors for users and items
- Predicts ratings based on low-rank approximation

## Dataset
The implementation uses a synthetic movie ratings dataset with:
- **200 users**
- **100 movies** (across various genres)
- **~5000 ratings** (1-5 scale)
- Realistic rating patterns with user preferences

## Features
- Comprehensive exploratory data analysis (EDA)
- Multiple recommendation algorithms
- Model evaluation with RMSE and MAE
- Similarity matrix visualization
- Personalized recommendations for any user
- Model performance comparison

## Requirements
- Python 3.8+
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn
- SciPy

## Installation
```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy
```

## Usage
Run the main script:
```bash
python task4_recommendation_system.py
```

## Deliverables
The script generates the following outputs:

1. **eda_analysis.png** - Exploratory data analysis with 4 plots:
   - Rating distribution
   - Ratings per user distribution
   - Ratings per movie distribution
   - Top 20 highest-rated movies

2. **similarity_matrices.png** - Heatmaps showing:
   - User-user similarity matrix
   - Item-item similarity matrix

3. **model_comparison.png** - Bar charts comparing:
   - RMSE across all models
   - MAE across all models

4. **recommendation_system_report.txt** - Comprehensive report including:
   - Dataset statistics
   - Implemented methods
   - Evaluation results for all models
   - Best performing model

## Evaluation Metrics

### RMSE (Root Mean Squared Error)
- Measures average prediction error
- Lower is better
- Penalizes large errors more heavily

### MAE (Mean Absolute Error)
- Measures average absolute prediction error
- Lower is better
- More interpretable than RMSE

## Model Performance
Expected performance on the test set:
- **SVD**: RMSE ~0.8-1.0
- **User-based CF**: RMSE ~0.9-1.1
- **Item-based CF**: RMSE ~0.9-1.1

## Implementation Details

### Data Preparation
- Train-test split (80-20)
- User-item matrix creation
- Handling missing values (zero-filling)

### Collaborative Filtering
- Cosine similarity for user/item matching
- K-nearest neighbors approach (k=10)
- Weighted average predictions

### Matrix Factorization
- SVD with k=20 latent factors
- Low-rank approximation
- Efficient for large-scale datasets

## Getting Recommendations

The system can generate personalized recommendations:

```python
# Get top 10 recommendations for user 1 using SVD
recommendations = rec_sys.get_recommendations(user_id=1, n_recommendations=10, model_type='svd')
```

Model types:
- `'svd'` - Matrix Factorization (usually best)
- `'user_based'` - User-based Collaborative Filtering
- `'item_based'` - Item-based Collaborative Filtering

## Customization

### Change Dataset Size
```python
rec_sys.create_sample_dataset(n_users=500, n_items=200, n_ratings=10000)
```

### Adjust SVD Parameters
```python
rec_sys.matrix_factorization_svd(k=50)  # More latent factors
```

### Change Test Split
```python
rec_sys.prepare_data(test_size=0.3)  # 30% test data
```

## File Structure
```
task4_recommendation_system/
├── task4_recommendation_system.py      # Main implementation
├── README.md                            # This file
├── eda_analysis.png                     # Generated output
├── similarity_matrices.png              # Generated output
├── model_comparison.png                 # Generated output
└── recommendation_system_report.txt     # Generated output
```

## Algorithm Comparison

| Method | Pros | Cons |
|--------|------|------|
| **User-based CF** | Intuitive, captures user preferences | Doesn't scale well, sparse data issues |
| **Item-based CF** | More stable than user-based, scalable | Less personalized |
| **SVD (Matrix Factorization)** | Handles sparsity well, scalable, accurate | Less interpretable, requires tuning |

## Use Cases
- Movie recommendation systems (Netflix, IMDb)
- E-commerce product recommendations (Amazon)
- Music recommendations (Spotify)
- Content recommendations (YouTube, news)

## Author
**Rohan Varma**  
March 2026

## Task Completion
✅ Collaborative Filtering implemented (User-based & Item-based)  
✅ Matrix Factorization (SVD) implemented  
✅ Comprehensive evaluation with RMSE and MAE  
✅ Multiple visualizations generated  
✅ Personalized recommendations functional  
✅ Model comparison and analysis complete
