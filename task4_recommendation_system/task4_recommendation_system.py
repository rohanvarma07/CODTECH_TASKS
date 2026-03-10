"""
Task 4: Recommendation System
Author: Rohan Varma
Date: March 2026

This script builds a recommendation system using collaborative filtering
and matrix factorization techniques with comprehensive evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse.linalg import svds
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 8)

# Set random seed
np.random.seed(42)


class RecommendationSystem:
    """
    Comprehensive Recommendation System implementing:
    - Collaborative Filtering (User-based and Item-based)
    - Matrix Factorization (SVD)
    - Evaluation Metrics
    """
    
    def __init__(self):
        """Initialize the Recommendation System"""
        self.ratings_df = None
        self.user_item_matrix = None
        self.train_matrix = None
        self.test_data = None
        self.user_similarity = None
        self.item_similarity = None
        self.svd_predictions = None
        self.users = None
        self.items = None
    
    def create_sample_dataset(self, n_users=200, n_items=100, n_ratings=5000):
        """
        Create a sample movie ratings dataset
        
        Parameters:
        -----------
        n_users : int
            Number of users
        n_items : int
            Number of items (movies)
        n_ratings : int
            Number of ratings
        """
        print("\n" + "="*80)
        print("CREATING SAMPLE MOVIE RATINGS DATASET")
        print("="*80)
        
        # Generate movie names
        movie_genres = ['Action', 'Comedy', 'Drama', 'Horror', 'Sci-Fi', 'Romance', 'Thriller', 'Animation']
        movies = [f"{np.random.choice(movie_genres)} Movie {i}" for i in range(1, n_items + 1)]
        
        # Generate realistic ratings with some patterns
        np.random.seed(42)
        ratings_data = []
        
        for _ in range(n_ratings):
            user_id = np.random.randint(1, n_users + 1)
            movie_id = np.random.randint(1, n_items + 1)
            
            # Create rating with some user preferences (some users prefer certain genres)
            base_rating = np.random.randint(1, 6)
            
            # Add some noise and patterns
            if user_id % 3 == 0 and 'Action' in movies[movie_id - 1]:
                rating = min(5, base_rating + 1)  # Action fans
            elif user_id % 3 == 1 and 'Comedy' in movies[movie_id - 1]:
                rating = min(5, base_rating + 1)  # Comedy fans
            elif user_id % 3 == 2 and 'Drama' in movies[movie_id - 1]:
                rating = min(5, base_rating + 1)  # Drama fans
            else:
                rating = base_rating
            
            ratings_data.append({
                'user_id': user_id,
                'movie_id': movie_id,
                'movie_title': movies[movie_id - 1],
                'rating': rating
            })
        
        self.ratings_df = pd.DataFrame(ratings_data)
        
        # Remove duplicates (keep last rating)
        self.ratings_df = self.ratings_df.drop_duplicates(subset=['user_id', 'movie_id'], keep='last')
        
        print(f"\n✓ Dataset created successfully!")
        print(f"  Total ratings: {len(self.ratings_df)}")
        print(f"  Number of users: {self.ratings_df['user_id'].nunique()}")
        print(f"  Number of movies: {self.ratings_df['movie_id'].nunique()}")
        print(f"  Rating range: {self.ratings_df['rating'].min()} - {self.ratings_df['rating'].max()}")
        print(f"  Average rating: {self.ratings_df['rating'].mean():.2f}")
        print(f"  Sparsity: {(1 - len(self.ratings_df) / (n_users * n_items)) * 100:.2f}%")
        
        return self.ratings_df
    
    def load_movielens_dataset(self):
        """
        Alternative: Load MovieLens dataset if available
        For demonstration, we'll use the sample dataset
        """
        pass
    
    def exploratory_data_analysis(self):
        """Perform EDA on the ratings dataset"""
        print("\n" + "="*80)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*80)
        
        # Basic statistics
        print("\nDataset Statistics:")
        print(self.ratings_df.describe())
        
        print("\nTop 10 Most Rated Movies:")
        top_movies = self.ratings_df['movie_title'].value_counts().head(10)
        print(top_movies)
        
        print("\nRating Distribution:")
        rating_dist = self.ratings_df['rating'].value_counts().sort_index()
        print(rating_dist)
        
        # Create visualizations
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Rating Distribution
        self.ratings_df['rating'].value_counts().sort_index().plot(kind='bar', ax=axes[0, 0], color='skyblue')
        axes[0, 0].set_title('Rating Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Rating', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Count', fontsize=12, fontweight='bold')
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # 2. Number of Ratings per User
        ratings_per_user = self.ratings_df.groupby('user_id').size()
        axes[0, 1].hist(ratings_per_user, bins=30, color='lightcoral', edgecolor='black')
        axes[0, 1].set_title('Ratings per User Distribution', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Number of Ratings', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Number of Users', fontsize=12, fontweight='bold')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # 3. Number of Ratings per Movie
        ratings_per_movie = self.ratings_df.groupby('movie_id').size()
        axes[1, 0].hist(ratings_per_movie, bins=30, color='lightgreen', edgecolor='black')
        axes[1, 0].set_title('Ratings per Movie Distribution', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Number of Ratings', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel('Number of Movies', fontsize=12, fontweight='bold')
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # 4. Average Rating per Movie (Top 20)
        avg_ratings = self.ratings_df.groupby('movie_title')['rating'].agg(['mean', 'count'])
        top_avg_ratings = avg_ratings[avg_ratings['count'] >= 5].sort_values('mean', ascending=False).head(20)
        top_avg_ratings['mean'].plot(kind='barh', ax=axes[1, 1], color='mediumpurple')
        axes[1, 1].set_title('Top 20 Highest Rated Movies (min 5 ratings)', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Average Rating', fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel('Movie Title', fontsize=10)
        axes[1, 1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('eda_analysis.png', dpi=300, bbox_inches='tight')
        print("\n✓ EDA plots saved as 'eda_analysis.png'")
        plt.close()
    
    def prepare_data(self, test_size=0.2):
        """Prepare data for collaborative filtering"""
        print("\n" + "="*80)
        print("PREPARING DATA FOR COLLABORATIVE FILTERING")
        print("="*80)
        
        # Create user-item matrix
        self.user_item_matrix = self.ratings_df.pivot_table(
            index='user_id',
            columns='movie_id',
            values='rating'
        ).fillna(0)
        
        print(f"\nUser-Item Matrix Shape: {self.user_item_matrix.shape}")
        print(f"  Users: {self.user_item_matrix.shape[0]}")
        print(f"  Movies: {self.user_item_matrix.shape[1]}")
        
        # Split data into train and test
        train_data, test_data = train_test_split(
            self.ratings_df,
            test_size=test_size,
            random_state=42
        )
        
        # Create training matrix
        self.train_matrix = train_data.pivot_table(
            index='user_id',
            columns='movie_id',
            values='rating'
        ).fillna(0)
        
        # Reindex to match user_item_matrix
        self.train_matrix = self.train_matrix.reindex(
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.columns,
            fill_value=0
        )
        
        self.test_data = test_data
        
        print(f"\nTrain set size: {len(train_data)}")
        print(f"Test set size: {len(test_data)}")
        
        return train_data, test_data
    
    def user_based_collaborative_filtering(self):
        """Implement User-based Collaborative Filtering"""
        print("\n" + "="*80)
        print("USER-BASED COLLABORATIVE FILTERING")
        print("="*80)
        
        # Calculate user-user similarity using cosine similarity
        self.user_similarity = cosine_similarity(self.train_matrix)
        self.user_similarity_df = pd.DataFrame(
            self.user_similarity,
            index=self.train_matrix.index,
            columns=self.train_matrix.index
        )
        
        print(f"\n✓ User similarity matrix computed")
        print(f"  Shape: {self.user_similarity.shape}")
        print(f"  Average similarity: {self.user_similarity.mean():.4f}")
        
        return self.user_similarity
    
    def item_based_collaborative_filtering(self):
        """Implement Item-based Collaborative Filtering"""
        print("\n" + "="*80)
        print("ITEM-BASED COLLABORATIVE FILTERING")
        print("="*80)
        
        # Calculate item-item similarity
        self.item_similarity = cosine_similarity(self.train_matrix.T)
        self.item_similarity_df = pd.DataFrame(
            self.item_similarity,
            index=self.train_matrix.columns,
            columns=self.train_matrix.columns
        )
        
        print(f"\n✓ Item similarity matrix computed")
        print(f"  Shape: {self.item_similarity.shape}")
        print(f"  Average similarity: {self.item_similarity.mean():.4f}")
        
        return self.item_similarity
    
    def matrix_factorization_svd(self, k=20):
        """
        Implement Matrix Factorization using SVD
        
        Parameters:
        -----------
        k : int
            Number of latent factors
        """
        print("\n" + "="*80)
        print(f"MATRIX FACTORIZATION USING SVD (k={k})")
        print("="*80)
        
        # Perform SVD
        U, sigma, Vt = svds(self.train_matrix.values, k=k)
        
        # Convert sigma to diagonal matrix
        sigma = np.diag(sigma)
        
        # Make predictions
        self.svd_predictions = np.dot(np.dot(U, sigma), Vt)
        self.svd_predictions_df = pd.DataFrame(
            self.svd_predictions,
            index=self.train_matrix.index,
            columns=self.train_matrix.columns
        )
        
        print(f"\n✓ SVD matrix factorization completed")
        print(f"  Latent factors (k): {k}")
        print(f"  U shape: {U.shape}")
        print(f"  Sigma shape: {sigma.shape}")
        print(f"  Vt shape: {Vt.shape}")
        
        return self.svd_predictions_df
    
    def predict_user_based(self, user_id, movie_id, k=10):
        """Predict rating using user-based CF"""
        if user_id not in self.user_similarity_df.index:
            return self.ratings_df['rating'].mean()
        
        # Get similar users
        similar_users = self.user_similarity_df[user_id].sort_values(ascending=False)[1:k+1]
        
        # Get ratings from similar users for this movie
        ratings = []
        similarities = []
        
        for sim_user, similarity in similar_users.items():
            if movie_id in self.train_matrix.columns:
                rating = self.train_matrix.loc[sim_user, movie_id]
                if rating > 0:
                    ratings.append(rating)
                    similarities.append(similarity)
        
        if not ratings:
            return self.ratings_df['rating'].mean()
        
        # Weighted average
        return np.dot(ratings, similarities) / (np.sum(similarities) + 1e-10)
    
    def predict_item_based(self, user_id, movie_id, k=10):
        """Predict rating using item-based CF"""
        if user_id not in self.train_matrix.index or movie_id not in self.item_similarity_df.index:
            return self.ratings_df['rating'].mean()
        
        # Get similar items
        similar_items = self.item_similarity_df[movie_id].sort_values(ascending=False)[1:k+1]
        
        # Get ratings from user for similar items
        ratings = []
        similarities = []
        
        for sim_item, similarity in similar_items.items():
            rating = self.train_matrix.loc[user_id, sim_item]
            if rating > 0:
                ratings.append(rating)
                similarities.append(similarity)
        
        if not ratings:
            return self.ratings_df['rating'].mean()
        
        # Weighted average
        return np.dot(ratings, similarities) / (np.sum(similarities) + 1e-10)
    
    def evaluate_model(self, model_type='svd'):
        """
        Evaluate recommendation model
        
        Parameters:
        -----------
        model_type : str
            Type of model ('svd', 'user_based', 'item_based')
        """
        print("\n" + "="*80)
        print(f"EVALUATING {model_type.upper()} MODEL")
        print("="*80)
        
        predictions = []
        actuals = []
        
        for _, row in self.test_data.iterrows():
            user_id = row['user_id']
            movie_id = row['movie_id']
            actual_rating = row['rating']
            
            if model_type == 'svd':
                if user_id in self.svd_predictions_df.index and movie_id in self.svd_predictions_df.columns:
                    pred_rating = self.svd_predictions_df.loc[user_id, movie_id]
                else:
                    pred_rating = self.ratings_df['rating'].mean()
            elif model_type == 'user_based':
                pred_rating = self.predict_user_based(user_id, movie_id)
            elif model_type == 'item_based':
                pred_rating = self.predict_item_based(user_id, movie_id)
            
            # Clip predictions to valid range
            pred_rating = np.clip(pred_rating, 1, 5)
            
            predictions.append(pred_rating)
            actuals.append(actual_rating)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        mae = mean_absolute_error(actuals, predictions)
        
        print(f"\n✓ Evaluation Results:")
        print(f"  RMSE (Root Mean Squared Error): {rmse:.4f}")
        print(f"  MAE (Mean Absolute Error): {mae:.4f}")
        print(f"  Number of predictions: {len(predictions)}")
        
        return rmse, mae, predictions, actuals
    
    def get_recommendations(self, user_id, n_recommendations=10, model_type='svd'):
        """
        Get top N recommendations for a user
        
        Parameters:
        -----------
        user_id : int
            User ID
        n_recommendations : int
            Number of recommendations
        model_type : str
            Model type ('svd', 'user_based', 'item_based')
        """
        print(f"\n" + "="*80)
        print(f"GENERATING RECOMMENDATIONS FOR USER {user_id}")
        print("="*80)
        
        # Get movies the user hasn't rated
        if user_id not in self.train_matrix.index:
            print(f"User {user_id} not found in training data")
            return pd.DataFrame()
        
        user_ratings = self.train_matrix.loc[user_id]
        unrated_movies = user_ratings[user_ratings == 0].index
        
        # Get predictions for unrated movies
        recommendations = []
        
        for movie_id in unrated_movies:
            if model_type == 'svd':
                if movie_id in self.svd_predictions_df.columns:
                    pred_rating = self.svd_predictions_df.loc[user_id, movie_id]
                else:
                    pred_rating = self.ratings_df['rating'].mean()
            elif model_type == 'user_based':
                pred_rating = self.predict_user_based(user_id, movie_id)
            elif model_type == 'item_based':
                pred_rating = self.predict_item_based(user_id, movie_id)
            
            # Get movie title
            movie_title = self.ratings_df[self.ratings_df['movie_id'] == movie_id]['movie_title'].iloc[0]
            
            recommendations.append({
                'movie_id': movie_id,
                'movie_title': movie_title,
                'predicted_rating': pred_rating
            })
        
        # Sort by predicted rating
        recommendations_df = pd.DataFrame(recommendations)
        recommendations_df = recommendations_df.sort_values('predicted_rating', ascending=False).head(n_recommendations)
        
        print(f"\n✓ Top {n_recommendations} Recommendations:")
        print(recommendations_df.to_string(index=False))
        
        return recommendations_df
    
    def visualize_similarity_matrices(self):
        """Visualize similarity matrices"""
        print("\n" + "="*80)
        print("CREATING SIMILARITY MATRIX VISUALIZATIONS")
        print("="*80)
        
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        
        # Sample subset for visualization (first 50 users/items)
        n_sample = min(50, len(self.user_similarity_df))
        
        # User similarity heatmap
        sns.heatmap(
            self.user_similarity_df.iloc[:n_sample, :n_sample],
            cmap='YlOrRd',
            ax=axes[0],
            cbar_kws={'label': 'Similarity'}
        )
        axes[0].set_title('User-User Similarity Matrix', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('User ID', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('User ID', fontsize=12, fontweight='bold')
        
        # Item similarity heatmap
        n_sample_items = min(50, len(self.item_similarity_df))
        sns.heatmap(
            self.item_similarity_df.iloc[:n_sample_items, :n_sample_items],
            cmap='YlGnBu',
            ax=axes[1],
            cbar_kws={'label': 'Similarity'}
        )
        axes[1].set_title('Item-Item Similarity Matrix', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Movie ID', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Movie ID', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('similarity_matrices.png', dpi=300, bbox_inches='tight')
        print("✓ Similarity matrices saved as 'similarity_matrices.png'")
        plt.close()
    
    def visualize_model_comparison(self, results):
        """Visualize model comparison"""
        print("\n" + "="*80)
        print("CREATING MODEL COMPARISON VISUALIZATION")
        print("="*80)
        
        models = list(results.keys())
        rmse_values = [results[model]['rmse'] for model in models]
        mae_values = [results[model]['mae'] for model in models]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # RMSE comparison
        axes[0].bar(models, rmse_values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[0].set_title('Model Comparison - RMSE', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Model', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('RMSE', fontsize=12, fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(rmse_values):
            axes[0].text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # MAE comparison
        axes[1].bar(models, mae_values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[1].set_title('Model Comparison - MAE', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Model', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('MAE', fontsize=12, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(mae_values):
            axes[1].text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Model comparison saved as 'model_comparison.png'")
        plt.close()
    
    def save_report(self, results, filename='recommendation_system_report.txt'):
        """Save comprehensive report"""
        print("\n" + "="*80)
        print("SAVING RECOMMENDATION SYSTEM REPORT")
        print("="*80)
        
        with open(filename, 'w') as f:
            f.write("="*80 + "\n")
            f.write("RECOMMENDATION SYSTEM REPORT\n")
            f.write("="*80 + "\n\n")
            
            f.write("DATASET INFORMATION:\n")
            f.write("-"*80 + "\n")
            f.write(f"Total ratings: {len(self.ratings_df)}\n")
            f.write(f"Number of users: {self.ratings_df['user_id'].nunique()}\n")
            f.write(f"Number of movies: {self.ratings_df['movie_id'].nunique()}\n")
            f.write(f"Rating range: {self.ratings_df['rating'].min()} - {self.ratings_df['rating'].max()}\n")
            f.write(f"Average rating: {self.ratings_df['rating'].mean():.2f}\n\n")
            
            f.write("IMPLEMENTED METHODS:\n")
            f.write("-"*80 + "\n")
            f.write("1. User-based Collaborative Filtering\n")
            f.write("2. Item-based Collaborative Filtering\n")
            f.write("3. Matrix Factorization (SVD)\n\n")
            
            f.write("MODEL EVALUATION RESULTS:\n")
            f.write("-"*80 + "\n")
            for model_name, metrics in results.items():
                f.write(f"\n{model_name.upper()}:\n")
                f.write(f"  RMSE: {metrics['rmse']:.4f}\n")
                f.write(f"  MAE: {metrics['mae']:.4f}\n")
            
            # Best model
            best_model = min(results.items(), key=lambda x: x[1]['rmse'])
            f.write(f"\nBest Model: {best_model[0].upper()} (RMSE: {best_model[1]['rmse']:.4f})\n")
        
        print(f"✓ Report saved as '{filename}'")


def main():
    """Main execution function for Task 4"""
    print("\n" + "="*80)
    print("TASK 4: RECOMMENDATION SYSTEM")
    print("Author: Rohan Varma")
    print("="*80)
    
    # Initialize Recommendation System
    rec_sys = RecommendationSystem()
    
    # Create sample dataset
    rec_sys.create_sample_dataset(n_users=200, n_items=100, n_ratings=5000)
    
    # Exploratory Data Analysis
    rec_sys.exploratory_data_analysis()
    
    # Prepare data
    rec_sys.prepare_data(test_size=0.2)
    
    # Implement Collaborative Filtering methods
    rec_sys.user_based_collaborative_filtering()
    rec_sys.item_based_collaborative_filtering()
    
    # Implement Matrix Factorization
    rec_sys.matrix_factorization_svd(k=20)
    
    # Visualize similarity matrices
    rec_sys.visualize_similarity_matrices()
    
    # Evaluate all models
    results = {}
    
    print("\n" + "="*80)
    print("EVALUATING ALL MODELS")
    print("="*80)
    
    # SVD
    rmse, mae, _, _ = rec_sys.evaluate_model(model_type='svd')
    results['SVD'] = {'rmse': rmse, 'mae': mae}
    
    # User-based CF
    rmse, mae, _, _ = rec_sys.evaluate_model(model_type='user_based')
    results['User-based CF'] = {'rmse': rmse, 'mae': mae}
    
    # Item-based CF
    rmse, mae, _, _ = rec_sys.evaluate_model(model_type='item_based')
    results['Item-based CF'] = {'rmse': rmse, 'mae': mae}
    
    # Visualize model comparison
    rec_sys.visualize_model_comparison(results)
    
    # Generate sample recommendations
    print("\n" + "="*80)
    print("GENERATING SAMPLE RECOMMENDATIONS")
    print("="*80)
    
    # Get recommendations for a few sample users
    sample_users = [1, 5, 10]
    
    for user_id in sample_users:
        recommendations = rec_sys.get_recommendations(user_id, n_recommendations=5, model_type='svd')
    
    # Save report
    rec_sys.save_report(results)
    
    print("\n" + "="*80)
    print("✓ TASK 4 COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated Files:")
    print("  1. eda_analysis.png - Exploratory data analysis plots")
    print("  2. similarity_matrices.png - User and item similarity heatmaps")
    print("  3. model_comparison.png - Model performance comparison")
    print("  4. recommendation_system_report.txt - Comprehensive report")
    print("="*80)
    
    print("\n" + "="*80)
    print("RECOMMENDATION SYSTEM SUMMARY")
    print("="*80)
    print("\nImplemented Methods:")
    print("  ✓ User-based Collaborative Filtering")
    print("  ✓ Item-based Collaborative Filtering")
    print("  ✓ Matrix Factorization (SVD)")
    print("\nEvaluation Metrics:")
    print("  ✓ RMSE (Root Mean Squared Error)")
    print("  ✓ MAE (Mean Absolute Error)")
    print("\nBest Model:")
    best_model = min(results.items(), key=lambda x: x[1]['rmse'])
    print(f"  {best_model[0]} - RMSE: {best_model[1]['rmse']:.4f}, MAE: {best_model[1]['mae']:.4f}")
    print("="*80)


if __name__ == "__main__":
    main()
