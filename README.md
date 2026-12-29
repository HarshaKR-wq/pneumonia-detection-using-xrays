# Pneumonia Detection Using Chest X-rays

A deep learning project that uses a custom Convolutional Neural Network (CNN) built with PyTorch to classify chest X-ray images into two categories: **NORMAL** and **PNEUMONIA**.

This project covers the complete deep learning workflow, including data exploration, preprocessing, CNN development, model training, evaluation, and an interactive Streamlit application for image-based predictions.

---

## 1. Project Overview

Pneumonia is a respiratory infection that causes inflammation in the lungs. Chest X-rays are commonly used by medical professionals to examine the lungs and identify abnormalities.

The objective of this project is to develop a deep learning model that can learn visual patterns from chest X-ray images and classify them into two categories:

- **NORMAL** – The model classifies the X-ray as normal.
- **PNEUMONIA** – The model identifies patterns associated with pneumonia.

A custom CNN was developed using PyTorch to automatically extract image features and perform binary classification.

---

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning model development and training |
| Torchvision | Image transformations and preprocessing |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Model evaluation and classification metrics |
| Streamlit | Interactive prediction application |
| PIL | Image loading and processing |

---

## 3. Dataset Source & Information

This project uses the publicly available **Chest X-Ray Images (Pneumonia)** dataset.

**Dataset Source:** Kaggle – Paul Mooney

**Dataset Link:**  
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

**Original Research Dataset:**  
https://data.mendeley.com/datasets/rscbjbr9sj/2

### Dataset Distribution

The original dataset contains 5,863 images. The training and testing splits used in this project contain 5,840 images.

| Dataset | Number of Images |
|---|---:|
| Training | 5,216 |
| Testing | 624 |
| Total Used | 5,840 |

### Training Data Distribution

| Class | Images |
|---|---:|
| NORMAL | 1,341 |
| PNEUMONIA | 3,875 |

### Testing Data Distribution

| Class | Images |
|---|---:|
| NORMAL | 234 |
| PNEUMONIA | 390 |

The dataset is not included in this GitHub repository because of its large storage size.

### Research Reference

Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018).

*Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.*

Cell, 172(5), 1122–1131.e9.

---

## 4. Project Workflow

The project follows these development stages:

1. **Data Exploration:** Inspected the dataset, image distribution, and sample chest X-ray images.
2. **Data Preparation:** Loaded images, assigned labels, and organized the dataset.
3. **Image Preprocessing:** Resized images, converted them into RGB format, transformed them into tensors, and normalized pixel values.
4. **Model Development:** Implemented a custom CNN architecture using PyTorch.
5. **Model Training:** Trained the CNN to learn visual features associated with normal and pneumonia X-rays.
6. **Model Evaluation:** Evaluated the model using accuracy, precision, recall, F1-score, and a confusion matrix.
7. **Application Development:** Built an interactive Streamlit application to upload X-ray images and view model predictions.

---

## 5. CNN Model Architecture

The primary model used in this project is a **Custom Convolutional Neural Network (CNN)** developed using PyTorch.

The architecture consists of four convolutional layers followed by fully connected layers.

### Architecture Details

| Layer | Configuration |
|---|---|
| Input | RGB image (3 × 224 × 224) |
| Convolution 1 | 3 → 32 filters, 3 × 3 kernel |
| Activation | ReLU |
| Max Pooling | 2 × 2 |
| Convolution 2 | 32 → 64 filters, 3 × 3 kernel |
| Activation | ReLU |
| Max Pooling | 2 × 2 |
| Convolution 3 | 64 → 128 filters, 3 × 3 kernel |
| Activation | ReLU |
| Max Pooling | 2 × 2 |
| Convolution 4 | 128 → 256 filters, 3 × 3 kernel |
| Activation | ReLU |
| Max Pooling | 2 × 2 |
| Flatten | Converts feature maps into a vector |
| Fully Connected 1 | 50,176 → 128 |
| Dropout | 0.5 |
| Fully Connected 2 | 128 → 1 |
| Output | Binary classification logit |

### How the Model Works

- **Convolutional layers:** Extract visual features from X-ray images.
- **ReLU:** Introduces non-linearity into the network.
- **Max Pooling:** Reduces the spatial dimensions of feature maps.
- **Flatten:** Converts extracted feature maps into a one-dimensional vector.
- **Fully Connected Layers:** Perform the final classification.
- **Dropout:** Helps reduce overfitting during training.
- **Sigmoid:** Converts the final output logit into a probability score.

A classification threshold of 0.5 is used to determine the predicted class.

---

## 6. Model Evaluation

The custom CNN was evaluated using the test dataset containing 624 images.

### Overall Performance

| Metric | Result |
|---|---:|
| Accuracy | 71.95% |

### Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| NORMAL | 0.97 | 0.26 | 0.41 |
| PNEUMONIA | 0.69 | 0.99 | 0.82 |

### Confusion Matrix

| Actual / Predicted | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 61 | 173 |
| PNEUMONIA | 2 | 388 |

### Performance Analysis

- The model correctly classified 388 pneumonia images.
- It correctly classified 61 normal images.
- Only 2 pneumonia images were incorrectly classified as normal.
- However, 173 normal images were incorrectly classified as pneumonia.

The model achieved very high recall for the pneumonia class but struggled to correctly identify normal images.

This indicates that the model tends to predict pneumonia more frequently and requires further improvement to achieve better balance between the two classes.

---

## 7. Model Experimentation

ResNet18 was also explored as an alternative architecture using transfer learning with pretrained ImageNet weights.

### Model Comparison

| Model | Approach | Test Accuracy |
|---|---|---:|
| Custom CNN | Trained from scratch | 71.95% |
| ResNet18 | ImageNet pretrained model with fine-tuning | 43.91% |

Based on the experiments conducted, the custom CNN was retained as the primary model for this project.

---

## 8. Application Screenshots

### Dashboard

The Streamlit application provides an interface to upload chest X-ray images and initiate model analysis.

![Pneumonia Detection Dashboard](images/dashboard.png)

### Prediction Result

After uploading an image and clicking the Analyse button, the application displays the model's predicted class and probability score.

![Pneumonia Detection Prediction Result](images/prediction_result.png)

---

## 9. Project Structure

```text
pneumonia-detection-using-xrays/
│
│
├── data/
│
├── models/
│   └── pneumonia_cnn.pth
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preparation.ipynb
│   └── 03_model_training.ipynb
│
├── images/
│   ├── dashboard.png
│   └── prediction_result.png
│
│
├── src/
│   ├── dataloader.py
│   ├── dataset.py
│   ├── model.py
│   └── preprocessing.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```


## 10. How to Navigate the Project

The notebooks are arranged in the order of the development workflow.

| Notebook | Description |
|---|---|
| `01_data_exploration.ipynb` | Dataset inspection, class distribution, and sample image visualization |
| `02_data_preparation.ipynb` | Image loading, preprocessing, transformations, and data preparation |
| `03_model_training.ipynb` | CNN implementation, model training, and evaluation |

To understand the complete development process, start with Notebook 01 and follow the notebooks in sequence.

---

## 11. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/HarshaKR-wq/pneumonia-detection-using-xrays.git

cd pneumonia-detection-using-xrays
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the Dataset

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Extract it into the appropriate location under the `data/` directory.

Make sure the directory structure matches the paths expected by the dataset-loading code in `src/dataset.py` and the notebooks.

### Step 5: Run the Application

Ensure the trained model file is available at:

```text
models/pneumonia_cnn.pth
```

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

Upload a chest X-ray image and click the Analyse button to view the model's prediction and probability score.

---

## 12. Future Improvements

- Improve normal-class recall and overall classification performance.
- Experiment with data augmentation and class balancing.
- Explore transfer learning with additional pretrained architectures.
- Tune the classification threshold using validation data.
- Improve model generalization using more diverse datasets.
- Evaluate the model on independent datasets.

---

## 13. Disclaimer

This project is developed strictly for educational and research purposes.

The model has not been clinically validated and must not be used to diagnose pneumonia or make medical treatment decisions. Its predictions may be incorrect and should not replace professional medical evaluation.