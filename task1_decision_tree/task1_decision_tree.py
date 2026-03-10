"""
Task 1: Decision Tree Implementation
Author: Rohan Varma
Date: March 2026

This script builds and visualizes a Decision Tree model using scikit-learn
to classify or predict outcomes on a chosen dataset.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                             mean_squared_error, r2_score, mean_absolute_error)
from sklearn.datasets import load_iris, load_wine, make_classification
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 8)


class DecisionTreeAnalysis:
    """
    Comprehensive Decision Tree Implementation for Classification and Regression
    
    This class provides methods to:
    - Load and preprocess datasets
    - Train decision tree models
    - Visualize decision trees
    - Evaluate model performance
    - Perform hyperparameter tuning
    """
    
    def __init__(self):
        """Initialize the Decision Tree Analysis"""
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.feature_names = None
        self.target_names = None
        self.scaler = StandardScaler()
    
    def load_iris_dataset(self):
        """Load the Iris dataset for classification"""
        print("\n" + "="*80)
        print("LOADING IRIS DATASET")
        print("="*80)
        
        iris = load_iris()
        self.X = pd.DataFrame(iris.data, columns=iris.feature_names)
        self.y = iris.target
        self.feature_names = iris.feature_names
        self.target_names = iris.target_names
        
        print(f"✓ Iris dataset loaded successfully!")
        print(f"  Dataset shape: {self.X.shape}")
        print(f"  Number of features: {self.X.shape[1]}")
        print(f"  Number of samples: {self.X.shape[0]}")
        print(f"  Number of classes: {len(np.unique(self.y))}")
        print(f"\nFeature names: {list(self.feature_names)}")
        print(f"Target names: {list(self.target_names)}")
        print(f"\nClass distribution:")
        for i, name in enumerate(self.target_names):
            print(f"  {name}: {sum(self.y == i)} samples")
        
        return self.X, self.y
    
    def load_wine_dataset(self):
        """Load the Wine dataset for classification"""
        print("\n" + "="*80)
        print("LOADING WINE DATASET")
        print("="*80)
        
        wine = load_wine()
        self.X = pd.DataFrame(wine.data, columns=wine.feature_names)
        self.y = wine.target
        self.feature_names = wine.feature_names
        self.target_names = wine.target_names
        
        print(f"✓ Wine dataset loaded successfully!")
        print(f"  Dataset shape: {self.X.shape}")
        print(f"  Number of features: {self.X.shape[1]}")
        print(f"  Number of samples: {self.X.shape[0]}")
        print(f"  Number of classes: {len(np.unique(self.y))}")
        print(f"\nTarget names: {list(self.target_names)}")
        
        return self.X, self.y
    
    def create_custom_dataset(self, task='classification'):
        """Create a custom synthetic dataset"""
        print("\n" + "="*80)
        print(f"CREATING CUSTOM {task.upper()} DATASET")
        print("="*80)
        
        np.random.seed(42)
        
        if task == 'classification':
            # Create classification dataset
            X, y = make_classification(
                n_samples=1000,
                n_features=10,
                n_informative=7,
                n_redundant=2,
                n_classes=3,
                n_clusters_per_class=2,
                flip_y=0.05,
                random_state=42
            )
            
            self.feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]
            self.target_names = ['Class_A', 'Class_B', 'Class_C']
            
        else:  # regression
            # Create regression dataset
            n_samples = 1000
            X = np.random.randn(n_samples, 5)
            # Create target with some non-linear relationships
            y = (2 * X[:, 0] ** 2 + 
                 3 * X[:, 1] - 
                 1.5 * X[:, 2] * X[:, 3] + 
                 np.random.randn(n_samples) * 0.5)
            
            self.feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]
            self.target_names = None
        
        self.X = pd.DataFrame(X, columns=self.feature_names)
        self.y = y
        
        print(f"✓ Custom dataset created successfully!")
        print(f"  Dataset shape: {self.X.shape}")
        print(f"  Number of features: {self.X.shape[1]}")
        print(f"  Number of samples: {self.X.shape[0]}")
        
        if task == 'classification':
            print(f"  Number of classes: {len(np.unique(self.y))}")
            print(f"\nClass distribution:")
            unique, counts = np.unique(self.y, return_counts=True)
            for i, count in zip(unique, counts):
                print(f"  {self.target_names[i]}: {count} samples")
        
        return self.X, self.y
    
    def prepare_data(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        print("\n" + "="*80)
        print("PREPARING DATA FOR TRAINING")
        print("="*80)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y if len(np.unique(self.y)) < 20 else None
        )
        
        print(f"✓ Data split completed!")
        print(f"  Training set size: {len(self.X_train)} samples ({(1-test_size)*100:.0f}%)")
        print(f"  Testing set size: {len(self.X_test)} samples ({test_size*100:.0f}%)")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_decision_tree_classifier(self, max_depth=None, min_samples_split=2, 
                                      min_samples_leaf=1, criterion='gini'):
        """
        Train a Decision Tree Classifier
        
        Parameters:
        -----------
        max_depth : int, default=None
            Maximum depth of the tree
        min_samples_split : int, default=2
            Minimum samples required to split an internal node
        min_samples_leaf : int, default=1
            Minimum samples required to be at a leaf node
        criterion : str, default='gini'
            Function to measure split quality ('gini' or 'entropy')
        """
        print("\n" + "="*80)
        print("TRAINING DECISION TREE CLASSIFIER")
        print("="*80)
        print(f"\nHyperparameters:")
        print(f"  Max Depth: {max_depth}")
        print(f"  Min Samples Split: {min_samples_split}")
        print(f"  Min Samples Leaf: {min_samples_leaf}")
        print(f"  Criterion: {criterion}")
        
        # Train the model
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            criterion=criterion,
            random_state=42
        )
        
        self.model.fit(self.X_train, self.y_train)
        
        # Make predictions
        y_train_pred = self.model.predict(self.X_train)
        y_test_pred = self.model.predict(self.X_test)
        
        # Calculate metrics
        train_accuracy = accuracy_score(self.y_train, y_train_pred)
        test_accuracy = accuracy_score(self.y_test, y_test_pred)
        
        print(f"\n✓ Model trained successfully!")
        print(f"\nModel Information:")
        print(f"  Tree Depth: {self.model.get_depth()}")
        print(f"  Number of Leaves: {self.model.get_n_leaves()}")
        print(f"  Number of Features: {self.model.n_features_in_}")
        
        print(f"\nPerformance Metrics:")
        print(f"  Training Accuracy: {train_accuracy:.4f}")
        print(f"  Testing Accuracy: {test_accuracy:.4f}")
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=5)
        print(f"\nCross-Validation Scores:")
        print(f"  CV Scores: {cv_scores}")
        print(f"  Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return self.model
    
    def train_decision_tree_regressor(self, max_depth=None, min_samples_split=2, 
                                     min_samples_leaf=1):
        """Train a Decision Tree Regressor"""
        print("\n" + "="*80)
        print("TRAINING DECISION TREE REGRESSOR")
        print("="*80)
        print(f"\nHyperparameters:")
        print(f"  Max Depth: {max_depth}")
        print(f"  Min Samples Split: {min_samples_split}")
        print(f"  Min Samples Leaf: {min_samples_leaf}")
        
        # Train the model
        self.model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42
        )
        
        self.model.fit(self.X_train, self.y_train)
        
        # Make predictions
        y_train_pred = self.model.predict(self.X_train)
        y_test_pred = self.model.predict(self.X_test)
        
        # Calculate metrics
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        
        print(f"\n✓ Model trained successfully!")
        print(f"\nModel Information:")
        print(f"  Tree Depth: {self.model.get_depth()}")
        print(f"  Number of Leaves: {self.model.get_n_leaves()}")
        
        print(f"\nPerformance Metrics:")
        print(f"  Training R²: {train_r2:.4f}")
        print(f"  Testing R²: {test_r2:.4f}")
        print(f"  Training RMSE: {train_rmse:.4f}")
        print(f"  Testing RMSE: {test_rmse:.4f}")
        
        return self.model
    
    def evaluate_classifier(self):
        """Detailed evaluation of the classifier"""
        print("\n" + "="*80)
        print("DETAILED MODEL EVALUATION")
        print("="*80)
        
        y_pred = self.model.predict(self.X_test)
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred, 
                                   target_names=self.target_names if self.target_names is not None else None))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        return y_pred, cm
    
    def visualize_tree(self, max_depth_viz=3, filename='decision_tree_visualization.png'):
        """
        Visualize the Decision Tree
        
        Parameters:
        -----------
        max_depth_viz : int, default=3
            Maximum depth to visualize (for readability)
        filename : str
            Output filename
        """
        print("\n" + "="*80)
        print("CREATING DECISION TREE VISUALIZATION")
        print("="*80)
        
        plt.figure(figsize=(20, 12))
        
        # Create a copy of the model with limited depth for visualization if needed
        if self.model.get_depth() > max_depth_viz:
            print(f"  Note: Visualizing tree up to depth {max_depth_viz} for readability")
            if isinstance(self.model, DecisionTreeClassifier):
                viz_model = DecisionTreeClassifier(max_depth=max_depth_viz, random_state=42)
            else:
                viz_model = DecisionTreeRegressor(max_depth=max_depth_viz, random_state=42)
            viz_model.fit(self.X_train, self.y_train)
        else:
            viz_model = self.model
        
        plot_tree(
            viz_model,
            filled=True,
            feature_names=self.feature_names,
            class_names=self.target_names if self.target_names is not None else None,
            rounded=True,
            fontsize=10,
            proportion=True
        )
        
        plt.title('Decision Tree Visualization', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Decision tree visualization saved as '{filename}'")
        plt.close()
    
    def visualize_tree_text(self):
        """Print text representation of the decision tree"""
        print("\n" + "="*80)
        print("DECISION TREE TEXT REPRESENTATION")
        print("="*80)
        
        tree_rules = export_text(
            self.model,
            feature_names=list(self.feature_names)
        )
        print(tree_rules)
    
    def visualize_confusion_matrix(self):
        """Visualize confusion matrix as heatmap"""
        print("\n" + "="*80)
        print("CREATING CONFUSION MATRIX HEATMAP")
        print("="*80)
        
        y_pred = self.model.predict(self.X_test)
        cm = confusion_matrix(self.y_test, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.target_names if self.target_names is not None else 'auto',
                   yticklabels=self.target_names if self.target_names is not None else 'auto',
                   cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrix saved as 'confusion_matrix.png'")
        plt.close()
    
    def feature_importance_analysis(self):
        """Analyze and visualize feature importance"""
        print("\n" + "="*80)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*80)
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        print("\nFeature Importance Ranking:")
        for i, idx in enumerate(indices):
            print(f"  {i+1}. {self.feature_names[idx]}: {importances[idx]:.4f}")
        
        # Visualize feature importance
        plt.figure(figsize=(12, 8))
        plt.bar(range(len(importances)), importances[indices], color='steelblue', edgecolor='black')
        plt.xticks(range(len(importances)), [self.feature_names[i] for i in indices], rotation=45, ha='right')
        plt.xlabel('Features', fontsize=12, fontweight='bold')
        plt.ylabel('Importance', fontsize=12, fontweight='bold')
        plt.title('Feature Importance in Decision Tree', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("\n✓ Feature importance plot saved as 'feature_importance.png'")
        plt.close()
        
        return importances
    
    def hyperparameter_tuning(self, param_grid=None):
        """
        Perform hyperparameter tuning using GridSearchCV
        
        Parameters:
        -----------
        param_grid : dict, default=None
            Dictionary of parameters to search
        """
        print("\n" + "="*80)
        print("HYPERPARAMETER TUNING")
        print("="*80)
        
        if param_grid is None:
            param_grid = {
                'max_depth': [3, 5, 7, 10, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'criterion': ['gini', 'entropy']
            }
        
        print(f"\nSearching over parameter grid:")
        for param, values in param_grid.items():
            print(f"  {param}: {values}")
        
        if isinstance(self.model, DecisionTreeClassifier):
            base_model = DecisionTreeClassifier(random_state=42)
        else:
            base_model = DecisionTreeRegressor(random_state=42)
            param_grid = {k: v for k, v in param_grid.items() if k != 'criterion'}
        
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=5,
            scoring='accuracy' if isinstance(self.model, DecisionTreeClassifier) else 'r2',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        print(f"\n✓ Hyperparameter tuning completed!")
        print(f"\nBest Parameters:")
        for param, value in grid_search.best_params_.items():
            print(f"  {param}: {value}")
        
        print(f"\nBest Cross-Validation Score: {grid_search.best_score_:.4f}")
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        
        return grid_search.best_params_, grid_search.best_score_
    
    def save_model_report(self, filename='decision_tree_report.txt'):
        """Save a comprehensive report of the model"""
        print("\n" + "="*80)
        print("SAVING MODEL REPORT")
        print("="*80)
        
        y_pred = self.model.predict(self.X_test)
        
        with open(filename, 'w') as f:
            f.write("="*80 + "\n")
            f.write("DECISION TREE MODEL REPORT\n")
            f.write("="*80 + "\n\n")
            
            f.write("MODEL INFORMATION:\n")
            f.write("-"*80 + "\n")
            f.write(f"Model Type: {type(self.model).__name__}\n")
            f.write(f"Tree Depth: {self.model.get_depth()}\n")
            f.write(f"Number of Leaves: {self.model.get_n_leaves()}\n")
            f.write(f"Number of Features: {self.model.n_features_in_}\n\n")
            
            if isinstance(self.model, DecisionTreeClassifier):
                accuracy = accuracy_score(self.y_test, y_pred)
                f.write("PERFORMANCE METRICS:\n")
                f.write("-"*80 + "\n")
                f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
                
                f.write("CLASSIFICATION REPORT:\n")
                f.write("-"*80 + "\n")
                f.write(classification_report(self.y_test, y_pred, 
                                             target_names=self.target_names if self.target_names is not None else None))
            else:
                r2 = r2_score(self.y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
                f.write("PERFORMANCE METRICS:\n")
                f.write("-"*80 + "\n")
                f.write(f"Test R²: {r2:.4f}\n")
                f.write(f"Test RMSE: {rmse:.4f}\n")
            
            f.write("\nFEATURE IMPORTANCE:\n")
            f.write("-"*80 + "\n")
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[::-1]
            for i, idx in enumerate(indices):
                f.write(f"{i+1}. {self.feature_names[idx]}: {importances[idx]:.4f}\n")
        
        print(f"✓ Model report saved as '{filename}'")


def main():
    """Main execution function for Task 1"""
    print("\n" + "="*80)
    print("TASK 1: DECISION TREE IMPLEMENTATION")
    print("Author: Rohan Varma")
    print("="*80)
    
    # Initialize Decision Tree Analysis
    dt_analysis = DecisionTreeAnalysis()
    
    # Load dataset (Iris for classification demo)
    dt_analysis.load_iris_dataset()
    
    # Prepare data
    dt_analysis.prepare_data(test_size=0.2, random_state=42)
    
    # Train Decision Tree Classifier
    dt_analysis.train_decision_tree_classifier(
        max_depth=5,
        min_samples_split=5,
        min_samples_leaf=2,
        criterion='gini'
    )
    
    # Evaluate the model
    dt_analysis.evaluate_classifier()
    
    # Visualizations
    dt_analysis.visualize_tree(max_depth_viz=3)
    dt_analysis.visualize_tree_text()
    dt_analysis.visualize_confusion_matrix()
    dt_analysis.feature_importance_analysis()
    
    # Hyperparameter tuning
    print("\n" + "="*80)
    print("PERFORMING HYPERPARAMETER TUNING...")
    print("="*80)
    best_params, best_score = dt_analysis.hyperparameter_tuning()
    
    # Re-evaluate with best model
    print("\n" + "="*80)
    print("FINAL MODEL EVALUATION (AFTER TUNING)")
    print("="*80)
    dt_analysis.evaluate_classifier()
    
    # Create final visualizations with tuned model
    dt_analysis.visualize_tree(max_depth_viz=3, filename='decision_tree_optimized.png')
    dt_analysis.feature_importance_analysis()
    
    # Save comprehensive report
    dt_analysis.save_model_report()
    
    print("\n" + "="*80)
    print("✓ TASK 1 COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated Files:")
    print("  1. decision_tree_visualization.png - Initial tree visualization")
    print("  2. decision_tree_optimized.png - Optimized tree visualization")
    print("  3. confusion_matrix.png - Confusion matrix heatmap")
    print("  4. feature_importance.png - Feature importance bar chart")
    print("  5. decision_tree_report.txt - Comprehensive model report")
    print("="*80)


if __name__ == "__main__":
    main()
