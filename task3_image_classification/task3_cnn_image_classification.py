"""
Task 3: Image Classification Model using CNN
Author: Rohan Varma
Date: March 2026

This script builds a Convolutional Neural Network (CNN) for image classification
using PyTorch with comprehensive evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 8)

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)


# Define CNN Model Architecture
class CNNModel(nn.Module):
    """Convolutional Neural Network for Image Classification"""
    
    def __init__(self, num_classes=10, num_channels=3):
        super(CNNModel, self).__init__()
        
        # Convolutional Block 1
        self.conv1_1 = nn.Conv2d(num_channels, 32, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(32)
        self.conv1_2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.25)
        
        # Convolutional Block 2
        self.conv2_1 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(64)
        self.conv2_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.25)
        
        # Fully Connected Layers
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.bn3 = nn.BatchNorm1d(512)
        self.dropout3 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)
    
    def forward(self, x):
        # Block 1
        x = F.relu(self.bn1_1(self.conv1_1(x)))
        x = F.relu(self.bn1_2(self.conv1_2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Block 2
        x = F.relu(self.bn2_1(self.conv2_1(x)))
        x = F.relu(self.bn2_2(self.conv2_2(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected
        x = F.relu(self.bn3(self.fc1(x)))
        x = self.dropout3(x)
        x = self.fc2(x)
        
        return x


class CNNImageClassifier:
    """Convolutional Neural Network for Image Classification"""
    
    def __init__(self, dataset_name='cifar10'):
        self.dataset_name = dataset_name
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.class_names = None
        self.num_classes = None
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
    
    def load_dataset(self, batch_size=128, val_split=0.1):
        """Load and preprocess the dataset"""
        print("\n" + "="*80)
        print(f"LOADING {self.dataset_name.upper()} DATASET")
        print("="*80)
        
        if self.dataset_name == 'cifar10':
            transform_train = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
            
            train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
            test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
            
            self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                               'dog', 'frog', 'horse', 'ship', 'truck']
            self.num_channels = 3
            
        elif self.dataset_name == 'mnist':
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
            
            train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
            test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
            
            self.class_names = [str(i) for i in range(10)]
            self.num_channels = 1
            
        elif self.dataset_name == 'fashion_mnist':
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
            
            train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
            test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
            
            self.class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
            self.num_channels = 1
        
        self.num_classes = len(self.class_names)
        
        # Split training data
        train_size = len(train_dataset)
        val_size = int(train_size * val_split)
        train_size = train_size - val_size
        
        train_subset, val_subset = random_split(train_dataset, [train_size, val_size])
        
        # Create data loaders
        self.train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
        self.val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        print(f"\n✓ Dataset loaded successfully!")
        print(f"  Training samples: {len(train_subset)}")
        print(f"  Validation samples: {len(val_subset)}")
        print(f"  Test samples: {len(test_dataset)}")
        print(f"  Number of classes: {self.num_classes}")
        print(f"  Device: {self.device}")
    
    def visualize_samples(self, num_samples=16):
        """Visualize sample images"""
        print("\n" + "="*80)
        print("VISUALIZING SAMPLE IMAGES")
        print("="*80)
        
        dataiter = iter(self.train_loader)
        images, labels = next(dataiter)
        
        rows, cols = 4, 4
        fig, axes = plt.subplots(rows, cols, figsize=(12, 12))
        axes = axes.flatten()
        
        for i in range(min(num_samples, len(images))):
            img = images[i].cpu().numpy()
            label = labels[i].item()
            label_name = self.class_names[label]
            
            if self.num_channels == 1:
                axes[i].imshow(img.squeeze(), cmap='gray')
            else:
                img = img.transpose(1, 2, 0)
                img = img * np.array([0.2023, 0.1994, 0.2010]) + np.array([0.4914, 0.4822, 0.4465])
                img = np.clip(img, 0, 1)
                axes[i].imshow(img)
            
            axes[i].set_title(f'{label_name}', fontsize=10, fontweight='bold')
            axes[i].axis('off')
        
        plt.suptitle(f'{self.dataset_name.upper()} - Sample Images', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('sample_images.png', dpi=300, bbox_inches='tight')
        print("✓ Sample images saved as 'sample_images.png'")
        plt.close()
    
    def build_model(self):
        """Build CNN model"""
        print("\n" + "="*80)
        print("BUILDING CNN MODEL")
        print("="*80)
        
        self.model = CNNModel(num_classes=self.num_classes, num_channels=self.num_channels)
        
        # Adjust fc1 size based on dataset
        if self.dataset_name in ['mnist', 'fashion_mnist']:
            self.model.fc1 = nn.Linear(64 * 7 * 7, 512)
        
        self.model.to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"\n✓ Model created! Total Parameters: {total_params:,}")
    
    def train_model(self, epochs=20, learning_rate=0.001):
        """Train the CNN model"""
        print("\n" + "="*80)
        print("TRAINING CNN MODEL")
        print("="*80)
        print(f"  Epochs: {epochs}, Learning Rate: {learning_rate}, Device: {self.device}")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
        
        best_val_acc = 0.0
        patience_counter, patience = 0, 5
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss, train_correct, train_total = 0.0, 0, 0
            
            for inputs, targets in self.train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += targets.size(0)
                train_correct += predicted.eq(targets).sum().item()
            
            train_loss /= len(self.train_loader)
            train_acc = 100. * train_correct / train_total
            
            # Validation
            self.model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            
            with torch.no_grad():
                for inputs, targets in self.val_loader:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    outputs = self.model(inputs)
                    loss = criterion(outputs, targets)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += targets.size(0)
                    val_correct += predicted.eq(targets).sum().item()
            
            val_loss /= len(self.val_loader)
            val_acc = 100. * val_correct / val_total
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            print(f'Epoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%')
            
            scheduler.step(val_loss)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'best_model.pth')
                patience_counter = 0
                print(f'  ✓ Best model saved with validation accuracy: {val_acc:.2f}%')
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f'\nEarly stopping triggered after epoch {epoch+1}')
                break
        
        self.model.load_state_dict(torch.load('best_model.pth'))
        print(f"\n✓ Training completed! Best validation accuracy: {best_val_acc:.2f}%")
    
    def evaluate_model(self):
        """Evaluate the model"""
        print("\n" + "="*80)
        print("EVALUATING MODEL ON TEST DATA")
        print("="*80)
        
        self.model.eval()
        all_preds, all_targets = [], []
        
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        test_acc = 100. * accuracy_score(all_targets, all_preds)
        print(f"\n✓ Test Accuracy: {test_acc:.2f}%")
        print("\nClassification Report:")
        print(classification_report(all_targets, all_preds, target_names=self.class_names))
        
        return test_acc, all_preds, all_targets
    
    def visualize_training_history(self):
        """Visualize training history"""
        print("\n" + "="*80)
        print("CREATING TRAINING HISTORY PLOTS")
        print("="*80)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        epochs_range = range(1, len(self.train_losses) + 1)
        
        axes[0].plot(epochs_range, self.train_accuracies, label='Training Accuracy', linewidth=2)
        axes[0].plot(epochs_range, self.val_accuracies, label='Validation Accuracy', linewidth=2)
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(epochs_range, self.train_losses, label='Training Loss', linewidth=2)
        axes[1].plot(epochs_range, self.val_losses, label='Validation Loss', linewidth=2)
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Loss', fontsize=12, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        print("✓ Training history saved")
        plt.close()
    
    def visualize_confusion_matrix(self):
        """Visualize confusion matrix"""
        print("\n" + "="*80)
        print("CREATING CONFUSION MATRIX")
        print("="*80)
        
        self.model.eval()
        all_preds, all_targets = [], []
        
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        cm = confusion_matrix(all_targets, all_preds)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   cbar_kws={'label': 'Count'})
        plt.title(f'{self.dataset_name.upper()} - Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrix saved")
        plt.close()
    
    def visualize_predictions(self, num_samples=16):
        """Visualize predictions"""
        print("\n" + "="*80)
        print("CREATING PREDICTION VISUALIZATION")
        print("="*80)
        
        self.model.eval()
        dataiter = iter(self.test_loader)
        images, labels = next(dataiter)
        
        images_to_show = images[:num_samples].to(self.device)
        labels_to_show = labels[:num_samples]
        
        with torch.no_grad():
            outputs = self.model(images_to_show)
            probabilities = F.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
        
        rows, cols = 4, 4
        fig, axes = plt.subplots(rows, cols, figsize=(14, 14))
        axes = axes.flatten()
        
        for i in range(min(num_samples, len(images_to_show))):
            img = images[i].cpu().numpy()
            true_label = labels_to_show[i].item()
            pred_label = predicted[i].cpu().item()
            confidence = probabilities[i][pred_label].cpu().item()
            
            if self.num_channels == 1:
                axes[i].imshow(img.squeeze(), cmap='gray')
            else:
                img = img.transpose(1, 2, 0)
                img = img * np.array([0.2023, 0.1994, 0.2010]) + np.array([0.4914, 0.4822, 0.4465])
                img = np.clip(img, 0, 1)
                axes[i].imshow(img)
            
            true_name = self.class_names[true_label]
            pred_name = self.class_names[pred_label]
            color = 'green' if true_label == pred_label else 'red'
            axes[i].set_title(f'True: {true_name}\nPred: {pred_name} ({confidence:.2%})',
                            fontsize=9, fontweight='bold', color=color)
            axes[i].axis('off')
        
        plt.suptitle(f'{self.dataset_name.upper()} - Model Predictions', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('predictions_visualization.png', dpi=300, bbox_inches='tight')
        print("✓ Predictions visualization saved")
        plt.close()
    
    def save_model_report(self, filename='cnn_model_report.txt'):
        """Save model report"""
        print("\n" + "="*80)
        print("SAVING MODEL REPORT")
        print("="*80)
        
        self.model.eval()
        all_preds, all_targets = [], []
        
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        test_acc = 100. * accuracy_score(all_targets, all_preds)
        total_params = sum(p.numel() for p in self.model.parameters())
        
        with open(filename, 'w') as f:
            f.write("="*80 + "\n")
            f.write("CNN IMAGE CLASSIFICATION MODEL REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Dataset: {self.dataset_name.upper()}\n")
            f.write(f"Model: CNN (PyTorch)\n")
            f.write(f"Parameters: {total_params:,}\n")
            f.write(f"Device: {self.device}\n\n")
            f.write(f"Test Accuracy: {test_acc:.2f}%\n\n")
            f.write("CLASSIFICATION REPORT:\n")
            f.write("-"*80 + "\n")
            f.write(classification_report(all_targets, all_preds, target_names=self.class_names))
        
        print(f"✓ Model report saved")


def main():
    """Main execution function"""
    print("\n" + "="*80)
    print("TASK 3: IMAGE CLASSIFICATION MODEL USING CNN")
    print("Author: Rohan Varma")
    print("="*80)
    
    cnn = CNNImageClassifier(dataset_name='cifar10')
    cnn.load_dataset(batch_size=128, val_split=0.1)
    cnn.visualize_samples(num_samples=16)
    cnn.build_model()
    cnn.train_model(epochs=20, learning_rate=0.001)
    cnn.evaluate_model()
    cnn.visualize_training_history()
    cnn.visualize_confusion_matrix()
    cnn.visualize_predictions(num_samples=16)
    cnn.save_model_report()
    
    torch.save(cnn.model.state_dict(), 'cnn_image_classifier.pth')
    print("\n✓ Model saved as 'cnn_image_classifier.pth'")
    
    print("\n" + "="*80)
    print("✓ TASK 3 COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated Files:")
    print("  1. sample_images.png")
    print("  2. training_history.png")
    print("  3. confusion_matrix.png")
    print("  4. predictions_visualization.png")
    print("  5. cnn_model_report.txt")
    print("  6. cnn_image_classifier.pth")
    print("  7. best_model.pth")
    print("="*80)


if __name__ == "__main__":
    main()
