# Pneumonia Detection Using Convolutional Neural Network (CNN)

**A Deep Learning Project for Chest X-ray Image Classification**

[![CI](https://github.com/DucToan1625/Pneumonia-by-CNN/actions/workflows/ci.yml/badge.svg)](https://github.com/DucToan1625/Pneumonia-by-CNN/actions)

**Live Demo:** https://pneumonia-by-cnn.onrender.com/

**GitHub Repository:** https://github.com/DucToan1625/Pneumonia-by-CNN

---

## 1. Project Overview

Pneumonia is a respiratory infection that can cause inflammation in the lungs. Chest X-ray imaging is commonly used as part of the clinical assessment process.

This project develops a Convolutional Neural Network (CNN) from scratch to classify chest X-ray images into two categories:

- **NORMAL:** Chest X-ray images classified as normal.
- **PNEUMONIA:** Chest X-ray images classified as showing pneumonia-related patterns.

The project covers dataset preparation, image preprocessing, CNN architecture design, model training, performance evaluation, error analysis, and web application deployment.

This is an academic machine learning project intended for research and educational purposes. It is not a medical diagnostic system.

## 2. Main Features

- Binary chest X-ray image classification.
- Custom CNN architecture implemented using PyTorch.
- Grayscale image preprocessing and resizing to 224 × 224.
- Group-based dataset splitting to reduce overlap between filename-derived groups.
- Model evaluation using Accuracy, Precision, Recall, Specificity, F1-score and ROC-AUC.
- Confusion matrix, ROC curve and training history visualization.
- Grad-CAM visualization for model interpretability.
- Flask web application for image upload and prediction.
- GitHub Actions continuous integration.
- Deployment on Render.

## 3. Dataset

The project uses the Chest X-Ray Images (Pneumonia) dataset.

**Dataset source:** [Kaggle – Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

The dataset contains two image classes:

| Class | Description |
|---|---|
| NORMAL | Normal chest X-ray |
| PNEUMONIA | Chest X-ray labeled as pneumonia |

The dataset is not included in this Git repository because of its size.

### Dataset preparation

The project includes:

- Duplicate detection using SHA-256 hashes.
- Image organization by class.
- Filename-derived group identification.
- Group-based train, validation and test splitting.
- Dataset leakage checks.

**Important:** The group identifiers are derived from filenames. They should not be interpreted as independently verified patient identities.

## 4. CNN Architecture

The model is built from scratch using PyTorch.

| Layer | Configuration |
|---|---|
| Input | 1 × 224 × 224 |
| Convolution Block 1 | 1 → 32 channels |
| Convolution Block 2 | 32 → 64 channels |
| Convolution Block 3 | 64 → 128 channels |
| Convolution Block 4 | 128 → 256 channels |
| Pooling | MaxPool and Adaptive Average Pooling |
| Fully Connected 1 | 256 → 128 |
| Dropout | 0.4 |
| Output | 2 classes |

The model has approximately **421,954 trainable parameters**.

### Image preprocessing

1. Convert image to grayscale.
2. Resize to 224 × 224 pixels.
3. Convert image to tensor.
4. Normalize using mean 0.5 and standard deviation 0.5.

### Classification

The model produces two output logits, corresponding to NORMAL and PNEUMONIA.

Softmax is applied to obtain class probabilities.

The default classification threshold for PNEUMONIA is 0.5.

## 5. Model Evaluation

The final group-based test evaluation at threshold 0.5 produced the following results:

| Metric | Result |
|---|---:|
| Accuracy | 95.80% |
| Precision | 95.38% |
| Recall | 99.04% |
| Specificity | 87.12% |
| F1-score | 97.17% |
| ROC-AUC | 99.31% |

Confusion matrix:

| | Predicted NORMAL | Predicted PNEUMONIA |
|---|---:|---:|
| Actual NORMAL | 203 | 30 |
| Actual PNEUMONIA | 6 | 619 |

The test set contains 858 images.

These results describe the evaluated dataset and do not establish clinical performance.

### Evaluation visualizations

The `results/` directory contains available experimental outputs, including:

- Training loss curve.
- Training accuracy curve.
- Confusion matrix.
- ROC curve.
- Classification report.
- Prediction and error-analysis results.
- Grad-CAM visualizations.

## 6. Project Structure

```text
Pneumonia_CNN/
│
├── app/
│   ├── __init__.py
│   ├── routes.py
│   ├── app.py
│   └── templates/
│       └── index.html
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   └── model.py
│
├── tests/
│
├── static/
│   ├── css/
│   └── js/
│
├── models/
│   ├── best_model.pth
│   └── group_split/
│       └── best_model.pth
│
├── results/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── error_analysis/
│
├── notebooks/
├── dataset/                 # Not tracked by Git
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── requirements.txt
├── requirements-ci.txt
├── requirements-render.txt
├── run.py
├── .gitignore
└── README.md
```

## 7. Installation

### Requirements

- Python 3.13
- pip
- Git
- PyTorch
- Flask

### Clone repository

```bash
git clone https://github.com/DucToan1625/Pneumonia-by-CNN.git
cd Pneumonia-by-CNN
```

### Create virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The training and research requirements are separated from the CPU-only production dependencies used by Render.

## 8. Run the Web Application

Start the Flask application:

```powershell
python run.py
```

Open the application:

```text
http://127.0.0.1:5000
```

### Prediction workflow

1. Open the web application.
2. Upload a chest X-ray image.
3. Preview the selected image.
4. Click the Predict button.
5. View the predicted class and class probabilities.

## 9. API Endpoints

### GET /

Returns the Flask web application.

### GET /health

Checks application and model availability.

Example response:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "checkpoint_exists": true,
  "device": "cpu"
}
```

### POST /predict

Accepts an uploaded image using the `image` form-data field.

Example successful response:

```json
{
  "success": true,
  "predicted_class": "PNEUMONIA",
  "p_normal": 0.02,
  "p_pneumonia": 0.98,
  "threshold": 0.5,
  "device": "cpu"
}
```

The probability values above are illustrative response examples, not measured results for a particular image.

## 10. Continuous Integration and Deployment

### Continuous Integration – GitHub Actions

The CI workflow automatically performs:

1. Repository checkout.
2. Python environment setup.
3. Dependency installation.
4. CNN unit tests.
5. Model architecture smoke test.

Workflow file:

```text
.github/workflows/ci.yml
```

### Deployment – Render

The Flask application is deployed on Render.

Production dependencies are defined separately in:

```text
requirements-render.txt
```

The production application uses Gunicorn to serve Flask.

Live application:

https://pneumonia-by-cnn.onrender.com/

Deployment is configured to follow the repository's CI checks.

## 11. Limitations

- The model is trained and evaluated on a specific public dataset.
- Dataset characteristics may differ from real-world clinical data.
- Filename-derived grouping does not guarantee verified patient-level independence.
- Model predictions may be affected by image quality, acquisition conditions and dataset bias.
- CPU inference on a free hosting instance may be slow.
- Classification probabilities should not be interpreted as calibrated clinical risk estimates.
- The application is not intended to replace professional medical assessment.

## 12. Future Improvements

Potential future work includes:

- More comprehensive external validation.
- Additional data quality checks.
- Improved inference efficiency.
- Expanded automated API tests.
- Further model interpretability analysis.
- Robust monitoring and deployment checks.

## 13. References and Acknowledgements

1. Kermany, D. S., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*.
2. PyTorch Documentation: https://pytorch.org/docs/
3. Flask Documentation: https://flask.palletsprojects.com/
4. GitHub Actions Documentation: https://docs.github.com/actions
5. Render Documentation: https://render.com/docs
6. Kaggle Chest X-Ray Images (Pneumonia): https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

---

## Disclaimer

This project is developed for academic research and educational purposes only. It is not a certified medical device and must not be used as a substitute for professional medical diagnosis or treatment.
