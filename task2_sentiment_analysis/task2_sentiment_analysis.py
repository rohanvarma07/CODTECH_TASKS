"""
Task 2: Sentiment Analysis with NLP
Author: Rohan Varma
Date: March 2026

This script performs sentiment analysis on customer reviews using 
TF-IDF vectorization and Logistic Regression.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)


class SentimentAnalyzer:
    """
    Comprehensive Sentiment Analysis System
    
    Performs sentiment analysis on customer reviews using:
    - Text preprocessing
    - TF-IDF vectorization
    - Logistic Regression classification
    - Model evaluation and visualization
    """
    
    def __init__(self):
        """Initialize the Sentiment Analyzer"""
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.vectorizer = None
        self.model = None
        self.label_encoder = LabelEncoder()
    
    def create_sample_dataset(self, n_samples=1000):
        """Create a sample dataset of customer reviews"""
        print("\n" + "="*80)
        print("CREATING SAMPLE CUSTOMER REVIEWS DATASET")
        print("="*80)
        
        np.random.seed(42)
        
        # Positive reviews
        positive_reviews = [
            "This product is amazing! Highly recommend it.",
            "Excellent quality and fast shipping. Very satisfied!",
            "Love it! Best purchase I've made this year.",
            "Outstanding service and great product quality.",
            "Fantastic! Exceeded my expectations completely.",
            "Wonderful experience. Will definitely buy again.",
            "Perfect! Exactly what I was looking for.",
            "Great value for money. Very happy with this purchase.",
            "Superb quality and excellent customer service.",
            "Absolutely love this product! Five stars!",
            "Best product ever! Highly satisfied with the quality.",
            "Amazing! Works perfectly and arrived quickly.",
            "Incredible quality. Worth every penny!",
            "Excellent product. Very pleased with my purchase.",
            "Outstanding! Better than I expected.",
        ]
        
        # Negative reviews
        negative_reviews = [
            "Terrible product. Complete waste of money.",
            "Very disappointed. Poor quality and bad service.",
            "Awful experience. Would not recommend to anyone.",
            "Worst purchase ever. Total garbage.",
            "Horrible! Stopped working after one day.",
            "Poor quality. Not worth the price at all.",
            "Terrible customer service and defective product.",
            "Completely useless. Save your money.",
            "Disappointing quality. Very unhappy with this.",
            "Bad product. Returned it immediately.",
            "Waste of money. Cheap and poorly made.",
            "Awful quality. Broke within a week.",
            "Terrible! Don't buy this product.",
            "Very poor. Not as described at all.",
            "Horrible experience. Would give zero stars.",
        ]
        
        # Neutral reviews
        neutral_reviews = [
            "It's okay. Nothing special but does the job.",
            "Average product. Met basic expectations.",
            "Decent quality for the price. Nothing extraordinary.",
            "It works fine. No complaints but nothing amazing.",
            "Standard product. Neither good nor bad.",
            "Acceptable quality. Gets the job done.",
            "Fair purchase. About what I expected.",
            "Okay product. Not great but not terrible either.",
            "Mediocre quality. Could be better.",
            "It's alright. Serves its purpose.",
        ]
        
        # Generate dataset
        reviews = []
        sentiments = []
        
        # Add positive reviews
        n_positive = int(n_samples * 0.4)
        for _ in range(n_positive):
            reviews.append(np.random.choice(positive_reviews))
            sentiments.append('positive')
        
        # Add negative reviews
        n_negative = int(n_samples * 0.4)
        for _ in range(n_negative):
            reviews.append(np.random.choice(negative_reviews))
            sentiments.append('negative')
        
        # Add neutral reviews
        n_neutral = n_samples - n_positive - n_negative
        for _ in range(n_neutral):
            reviews.append(np.random.choice(neutral_reviews))
            sentiments.append('neutral')
        
        self.df = pd.DataFrame({
            'review': reviews,
            'sentiment': sentiments
        })
        
        # Shuffle the dataset
        self.df = self.df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"✓ Sample dataset created with {n_samples} reviews")
        print(f"\nDataset shape: {self.df.shape}")
        print(f"\nSentiment distribution:")
        print(self.df['sentiment'].value_counts())
        print("\nSample reviews:")
        print(self.df.head(3))
        
        return self.df
    
    def load_dataset(self, filepath):
        """Load dataset from CSV file"""
        print("\n" + "="*80)
        print("LOADING DATASET")
        print("="*80)
        
        try:
            self.df = pd.read_csv(filepath)
            print(f"✓ Dataset loaded successfully!")
            print(f"  Shape: {self.df.shape}")
            print(f"\nColumns: {list(self.df.columns)}")
            print(f"\nFirst few rows:")
            print(self.df.head())
            return self.df
        except Exception as e:
            print(f"✗ Error loading dataset: {e}")
            return None
    
    def preprocess_text(self, text):
        """
        Preprocess text data
        
        Steps:
        1. Convert to lowercase
        2. Remove URLs
        3. Remove mentions and hashtags
        4. Remove punctuation
        5. Remove extra whitespace
        """
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def preprocess_dataset(self):
        """Preprocess all reviews in the dataset"""
        print("\n" + "="*80)
        print("PREPROCESSING TEXT DATA")
        print("="*80)
        
        print("\nOriginal review example:")
        print(f"  '{self.df['review'].iloc[0]}'")
        
        # Apply preprocessing
        self.df['processed_review'] = self.df['review'].apply(self.preprocess_text)
        
        print("\nProcessed review example:")
        print(f"  '{self.df['processed_review'].iloc[0]}'")
        
        print("\n✓ Text preprocessing completed!")
        print(f"  Total reviews processed: {len(self.df)}")
        
        return self.df
    
    def perform_tfidf_vectorization(self, max_features=1000, ngram_range=(1, 2)):
        """
        Perform TF-IDF vectorization
        
        Parameters:
        -----------
        max_features : int
            Maximum number of features to extract
        ngram_range : tuple
            Range of n-grams to consider
        """
        print("\n" + "="*80)
        print("TF-IDF VECTORIZATION")
        print("="*80)
        print(f"\nParameters:")
        print(f"  Max Features: {max_features}")
        print(f"  N-gram Range: {ngram_range}")
        
        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english',
            strip_accents='unicode',
            lowercase=True
        )
        
        # Fit and transform the data
        X = self.vectorizer.fit_transform(self.df['processed_review'])
        y = self.df['sentiment']
        
        print(f"\n✓ TF-IDF vectorization completed!")
        print(f"  Feature matrix shape: {X.shape}")
        print(f"  Number of features: {len(self.vectorizer.get_feature_names_out())}")
        
        # Display top features
        feature_names = self.vectorizer.get_feature_names_out()
        print(f"\nSample features (first 20):")
        print(f"  {list(feature_names[:20])}")
        
        return X, y
    
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        print("\n" + "="*80)
        print("SPLITTING DATA")
        print("="*80)
        
        # Vectorize data
        X, y = self.perform_tfidf_vectorization()
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        
        print(f"\n✓ Data split completed!")
        print(f"  Training set size: {self.X_train.shape[0]} ({(1-test_size)*100:.0f}%)")
        print(f"  Testing set size: {self.X_test.shape[0]} ({test_size*100:.0f}%)")
        
        print(f"\n  Training set sentiment distribution:")
        train_sentiments = self.label_encoder.inverse_transform(self.y_train)
        unique, counts = np.unique(train_sentiments, return_counts=True)
        for sent, count in zip(unique, counts):
            print(f"    {sent}: {count} ({count/self.y_train.shape[0]*100:.1f}%)")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_logistic_regression(self, C=1.0, max_iter=1000):
        """
        Train Logistic Regression model
        
        Parameters:
        -----------
        C : float
            Inverse of regularization strength
        max_iter : int
            Maximum number of iterations
        """
        print("\n" + "="*80)
        print("TRAINING LOGISTIC REGRESSION MODEL")
        print("="*80)
        print(f"\nHyperparameters:")
        print(f"  C (regularization): {C}")
        print(f"  Max iterations: {max_iter}")
        
        # Train model
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=42,
            solver='lbfgs'
        )
        
        self.model.fit(self.X_train, self.y_train)
        
        # Make predictions
        y_train_pred = self.model.predict(self.X_train)
        y_test_pred = self.model.predict(self.X_test)
        
        # Calculate metrics
        train_accuracy = accuracy_score(self.y_train, y_train_pred)
        test_accuracy = accuracy_score(self.y_test, y_test_pred)
        
        print(f"\n✓ Model trained successfully!")
        print(f"\nPerformance Metrics:")
        print(f"  Training Accuracy: {train_accuracy:.4f}")
        print(f"  Testing Accuracy: {test_accuracy:.4f}")
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=5)
        print(f"\nCross-Validation Scores:")
        print(f"  CV Scores: {cv_scores}")
        print(f"  Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return self.model
    
    def evaluate_model(self):
        """Detailed model evaluation"""
        print("\n" + "="*80)
        print("DETAILED MODEL EVALUATION")
        print("="*80)
        
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)
        
        # Classification report
        target_names = self.label_encoder.classes_
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred, target_names=target_names))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        # Calculate accuracy per class
        print("\nPer-Class Accuracy:")
        for i, class_name in enumerate(target_names):
            class_mask = self.y_test == i
            if class_mask.sum() > 0:
                class_accuracy = accuracy_score(self.y_test[class_mask], y_pred[class_mask])
                print(f"  {class_name}: {class_accuracy:.4f}")
        
        return y_pred, y_pred_proba
    
    def visualize_confusion_matrix(self):
        """Visualize confusion matrix"""
        print("\n" + "="*80)
        print("CREATING CONFUSION MATRIX VISUALIZATION")
        print("="*80)
        
        y_pred = self.model.predict(self.X_test)
        cm = confusion_matrix(self.y_test, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_,
                   cbar_kws={'label': 'Count'})
        plt.title('Sentiment Analysis - Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Sentiment', fontsize=12, fontweight='bold')
        plt.xlabel('Predicted Sentiment', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrix saved as 'confusion_matrix.png'")
        plt.close()
    
    def visualize_sentiment_distribution(self):
        """Visualize sentiment distribution"""
        print("\n" + "="*80)
        print("CREATING SENTIMENT DISTRIBUTION PLOT")
        print("="*80)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Original distribution
        self.df['sentiment'].value_counts().plot(kind='bar', ax=axes[0], 
                                                  color='skyblue', edgecolor='black')
        axes[0].set_title('Original Sentiment Distribution', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Sentiment', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Predicted distribution
        y_pred = self.model.predict(self.X_test)
        pred_sentiments = self.label_encoder.inverse_transform(y_pred)
        pd.Series(pred_sentiments).value_counts().plot(kind='bar', ax=axes[1],
                                                        color='lightcoral', edgecolor='black')
        axes[1].set_title('Predicted Sentiment Distribution (Test Set)', 
                         fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Sentiment', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Count', fontsize=12, fontweight='bold')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('sentiment_distribution.png', dpi=300, bbox_inches='tight')
        print("✓ Sentiment distribution plot saved as 'sentiment_distribution.png'")
        plt.close()
    
    def visualize_top_features(self, n_features=20):
        """Visualize top TF-IDF features for each sentiment"""
        print("\n" + "="*80)
        print(f"CREATING TOP {n_features} FEATURES VISUALIZATION")
        print("="*80)
        
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Get number of classes
        n_classes = len(self.label_encoder.classes_)
        
        fig, axes = plt.subplots(1, n_classes, figsize=(18, 6))
        if n_classes == 1:
            axes = [axes]
        
        for i, class_name in enumerate(self.label_encoder.classes_):
            # Get coefficients for this class
            if n_classes == 2:
                # Binary classification
                coef = self.model.coef_[0] if i == 1 else -self.model.coef_[0]
            else:
                # Multi-class classification
                coef = self.model.coef_[i]
            
            # Get top features
            top_indices = np.argsort(coef)[-n_features:]
            top_features = feature_names[top_indices]
            top_scores = coef[top_indices]
            
            # Plot
            axes[i].barh(range(n_features), top_scores, color='steelblue', edgecolor='black')
            axes[i].set_yticks(range(n_features))
            axes[i].set_yticklabels(top_features, fontsize=9)
            axes[i].set_xlabel('Coefficient Value', fontsize=10, fontweight='bold')
            axes[i].set_title(f'Top Features for "{class_name}"', 
                            fontsize=12, fontweight='bold')
            axes[i].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig('top_features.png', dpi=300, bbox_inches='tight')
        print("✓ Top features visualization saved as 'top_features.png'")
        plt.close()
    
    def predict_sentiment(self, text):
        """
        Predict sentiment for a single text
        
        Parameters:
        -----------
        text : str
            Text to analyze
        
        Returns:
        --------
        sentiment : str
            Predicted sentiment
        confidence : float
            Prediction confidence
        """
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        # Vectorize
        text_vector = self.vectorizer.transform([processed_text])
        
        # Predict
        prediction = self.model.predict(text_vector)[0]
        probabilities = self.model.predict_proba(text_vector)[0]
        
        sentiment = self.label_encoder.inverse_transform([prediction])[0]
        confidence = probabilities[prediction]
        
        return sentiment, confidence, probabilities
    
    def interactive_demo(self):
        """Interactive sentiment prediction demo"""
        print("\n" + "="*80)
        print("INTERACTIVE SENTIMENT ANALYSIS DEMO")
        print("="*80)
        
        sample_reviews = [
            "This product is absolutely amazing! I love it so much!",
            "Terrible quality. Worst purchase ever. Very disappointed.",
            "It's okay. Nothing special but it works fine.",
            "Fantastic service and excellent quality. Highly recommend!",
            "Poor quality and bad customer service. Would not buy again."
        ]
        
        print("\nPredicting sentiment for sample reviews:\n")
        
        results = []
        for review in sample_reviews:
            sentiment, confidence, probs = self.predict_sentiment(review)
            results.append({
                'review': review,
                'sentiment': sentiment,
                'confidence': confidence
            })
            
            print(f"Review: \"{review}\"")
            print(f"  → Predicted Sentiment: {sentiment.upper()}")
            print(f"  → Confidence: {confidence:.2%}")
            print(f"  → All probabilities: {dict(zip(self.label_encoder.classes_, probs))}")
            print()
        
        return results
    
    def save_model_report(self, filename='sentiment_analysis_report.txt'):
        """Save comprehensive model report"""
        print("\n" + "="*80)
        print("SAVING MODEL REPORT")
        print("="*80)
        
        y_pred = self.model.predict(self.X_test)
        
        with open(filename, 'w') as f:
            f.write("="*80 + "\n")
            f.write("SENTIMENT ANALYSIS MODEL REPORT\n")
            f.write("="*80 + "\n\n")
            
            f.write("DATASET INFORMATION:\n")
            f.write("-"*80 + "\n")
            f.write(f"Total samples: {len(self.df)}\n")
            f.write(f"Training samples: {self.X_train.shape[0]}\n")
            f.write(f"Testing samples: {self.X_test.shape[0]}\n")
            f.write(f"Number of features: {self.X_train.shape[1]}\n\n")
            
            f.write("MODEL INFORMATION:\n")
            f.write("-"*80 + "\n")
            f.write(f"Model: Logistic Regression\n")
            f.write(f"Vectorization: TF-IDF\n")
            f.write(f"Classes: {list(self.label_encoder.classes_)}\n\n")
            
            f.write("PERFORMANCE METRICS:\n")
            f.write("-"*80 + "\n")
            test_accuracy = accuracy_score(self.y_test, y_pred)
            f.write(f"Test Accuracy: {test_accuracy:.4f}\n\n")
            
            f.write("CLASSIFICATION REPORT:\n")
            f.write("-"*80 + "\n")
            f.write(classification_report(self.y_test, y_pred, 
                                         target_names=self.label_encoder.classes_))
        
        print(f"✓ Model report saved as '{filename}'")


def main():
    """Main execution function for Task 2"""
    print("\n" + "="*80)
    print("TASK 2: SENTIMENT ANALYSIS WITH NLP")
    print("Author: Rohan Varma")
    print("="*80)
    
    # Initialize Sentiment Analyzer
    analyzer = SentimentAnalyzer()
    
    # Create sample dataset
    analyzer.create_sample_dataset(n_samples=1000)
    
    # Preprocess text
    analyzer.preprocess_dataset()
    
    # Split data and vectorize
    analyzer.split_data(test_size=0.2, random_state=42)
    
    # Train Logistic Regression model
    analyzer.train_logistic_regression(C=1.0, max_iter=1000)
    
    # Evaluate model
    analyzer.evaluate_model()
    
    # Create visualizations
    analyzer.visualize_confusion_matrix()
    analyzer.visualize_sentiment_distribution()
    analyzer.visualize_top_features(n_features=15)
    
    # Interactive demo
    analyzer.interactive_demo()
    
    # Save report
    analyzer.save_model_report()
    
    print("\n" + "="*80)
    print("✓ TASK 2 COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated Files:")
    print("  1. confusion_matrix.png - Confusion matrix heatmap")
    print("  2. sentiment_distribution.png - Sentiment distribution plots")
    print("  3. top_features.png - Top TF-IDF features per sentiment")
    print("  4. sentiment_analysis_report.txt - Comprehensive model report")
    print("="*80)


if __name__ == "__main__":
    main()
