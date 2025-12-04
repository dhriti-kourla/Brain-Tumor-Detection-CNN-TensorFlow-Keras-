# BrainTumorDetection

A deep learning project for detecting brain tumors in MRI images using Convolutional Neural Networks (CNN). This project implements a binary classification model to distinguish between brain MRI scans with tumors and those without.

## Project Overview

This project uses TensorFlow/Keras to build and train a CNN model for brain tumor detection. The model is trained on grayscale MRI images and achieves classification through a multi-layer convolutional architecture.

## Dataset Structure

The project contains a total of 3,060 brain MRI images organized in the following structure:

```
brain-tumor-detection/
├── yes/           # 1,500 images with brain tumors
├── no/            # 1,500 images without brain tumors
├── pred/          # 60 images for prediction/testing
└── Br35H-Mask-RCNN/
    ├── annotations_all.json
    ├── TRAIN/
    │   └── annotations_train.json
    ├── TEST/
    │   └── annotations_test.json
    └── VAL/
        └── annotations_val.json
```

### Data Distribution
- **Training images with tumor (yes/)**: 1,500 images (y0.jpg to y1499.jpg)
- **Training images without tumor (no/)**: 1,500 images (no0.jpg to no1499.jpg)
- **Prediction images (pred/)**: 60 images (pred0.jpg to pred59.jpg)

## Model Architecture

The CNN model consists of the following layers:

### Convolutional Layers
1. **Conv2D Layer 1**: 32 filters, 5×5 kernel, ReLU activation
   - MaxPooling2D: 2×2 pool size
   - Dropout: 0.2

2. **Conv2D Layer 2**: 64 filters, 3×3 kernel, ReLU activation
   - MaxPooling2D: 2×2 pool size
   - Dropout: 0.2

3. **Conv2D Layer 3**: 128 filters, 3×3 kernel, ReLU activation
   - MaxPooling2D: 2×2 pool size
   - Dropout: 0.2

4. **Conv2D Layer 4**: 256 filters, 3×3 kernel, ReLU activation
   - MaxPooling2D: 2×2 pool size
   - Dropout: 0.2

### Dense Layers
- Flatten layer
- Dropout: 0.5
- Dense: 512 neurons, ReLU activation
- Output Dense: 2 neurons, Softmax activation (binary classification)

## Training Configuration

- **Optimizer**: RMSprop (learning rate: 0.001)
- **Loss Function**: Categorical Crossentropy
- **Metrics**: Accuracy
- **Epochs**: 30
- **Steps per Epoch**: 120
- **Batch Size**: 20
- **Image Size**: 200×200 pixels
- **Color Mode**: Grayscale
- **Data Split**: 90% training, 10% validation
- **Validation Split**: Additional 10% of training data for validation

## Dependencies

The project requires the following Python libraries:

```python
- pandas
- numpy
- seaborn
- matplotlib
- scikit-learn
- tensorflow
- keras
- opencv-python (cv2)
- Pillow (PIL)
```

## Implementation Details

### Data Preprocessing
- Images are rescaled to 1./255 for normalization
- Train-test split: 90%-10%
- ImageDataGenerator is used for data loading with validation split

### Model Training
- Training set: 90% of combined 'yes' and 'no' images
- Validation set: 10% of training data
- Test set: 10% of combined data
- Data is shuffled before training

### Prediction Process
- Model predicts on 60 test images from the `pred/` folder
- Predictions are converted to binary labels: 'Tumor' or 'No'
- Results are visualized in a 5×5 grid with prediction labels

## Visualization Features

The notebook includes:
1. Sample image visualization with category labels
2. 5×5 grid display of training images
3. Training history plots:
   - Accuracy vs. Validation Accuracy
   - Loss vs. Validation Loss
4. Combined metrics summary plot
5. Prediction results visualization (5×5 grid)

## Files

- `main.ipynb`: Main Jupyter notebook containing the complete implementation
- `README.md`: This file
- `brain-tumor-detection/`: Directory containing all image datasets

## Credit

Credit for Code: https://www.kaggle.com/code/brsdincer/brain-tumor-prediction-new-data-full-explanation