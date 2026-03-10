# Task 3: Image Classification Model using CNN

## Overview
This task implements a **Convolutional Neural Network (CNN)** for image classification using TensorFlow/Keras. The model is trained on popular image datasets with comprehensive evaluation and visualization.

## Dataset
The implementation supports three datasets:
- **CIFAR-10**: 60,000 32x32 color images in 10 classes (airplanes, automobiles, birds, cats, deer, dogs, frogs, horses, ships, trucks)
- **MNIST**: 70,000 28x28 grayscale images of handwritten digits (0-9)
- **Fashion-MNIST**: 70,000 28x28 grayscale images of fashion items

Default dataset: **CIFAR-10**

## CNN Architecture
The model implements a standard CNN architecture with:
- **Convolutional Layers**: Multiple Conv2D layers with ReLU activation
- **Batch Normalization**: For stable training
- **Max Pooling**: For dimensionality reduction
- **Dropout**: For regularization (25%-50%)
- **Dense Layers**: Fully connected layers with 512 neurons
- **Output Layer**: Softmax activation for multi-class classification

### Model Features
- Data augmentation (rotation, shift, flip, zoom)
- Early stopping with patience
- Learning rate reduction on plateau
- Model checkpointing (saves best model)

## Requirements
- Python 3.8+
- TensorFlow 2.x
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn

## Installation
```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn
```

## Usage
Run the main script:
```bash
python task3_cnn_image_classification.py
```

## Deliverables
The script generates the following outputs:

1. **sample_images.png** - Visual samples from the dataset
2. **training_history.png** - Training/validation accuracy and loss curves
3. **confusion_matrix.png** - Confusion matrix heatmap
4. **predictions_visualization.png** - Model predictions on test samples
5. **cnn_model_report.txt** - Comprehensive performance report
6. **cnn_image_classifier.h5** - Trained model (Keras format)
7. **best_model.h5** - Best model checkpoint

## Model Performance
Expected performance on CIFAR-10:
- **Test Accuracy**: ~75-85% (depends on training epochs and architecture)
- **Training Time**: 5-15 minutes (varies by hardware)

## Implementation Details

### Data Preprocessing
- Pixel normalization to [0, 1]
- One-hot encoding of labels
- Train/validation/test split

### Training Configuration
- **Optimizer**: Adam (learning_rate=0.001)
- **Loss Function**: Categorical Crossentropy
- **Batch Size**: 128
- **Epochs**: 20 (with early stopping)
- **Validation Split**: 10%

### Data Augmentation
- Rotation: ±15°
- Width/Height shift: ±10%
- Horizontal flip: Yes
- Zoom: ±10%

## Customization

### Change Dataset
```python
cnn = CNNImageClassifier(dataset_name='mnist')  # or 'fashion_mnist'
```

### Change Architecture
```python
cnn.build_cnn_model(architecture='deep')  # 'simple', 'standard', or 'deep'
```

### Adjust Training Parameters
```python
cnn.train_model(
    epochs=30,
    batch_size=64,
    use_augmentation=True,
    validation_split=0.2
)
```

## File Structure
```
task3_image_classification/
├── task3_cnn_image_classification.py  # Main implementation
├── README.md                           # This file
├── sample_images.png                   # Generated output
├── training_history.png                # Generated output
├── confusion_matrix.png                # Generated output
├── predictions_visualization.png       # Generated output
├── cnn_model_report.txt               # Generated output
├── cnn_image_classifier.h5            # Generated output
└── best_model.h5                      # Generated output
```

## Author
**Rohan Varma**  
March 2026

## Task Completion
✅ Convolutional Neural Network implemented  
✅ Image classification on standard datasets  
✅ Data augmentation for better generalization  
✅ Comprehensive model evaluation  
✅ Multiple visualization outputs  
✅ Performance metrics and reports
