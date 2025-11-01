# Mental Health Severity Prediction using GAM, Decision Trees, and SVR

This repository contains a machine learning pipeline that predicts future depression severity (`dep_sev_fu`) based on mental-health related features. The project evaluates and compares three regression models:

- **Generalized Additive Model (GAM)**
- **Decision Tree Regressor**
- **Support Vector Regression (SVR)**

The workflow includes:
1. Loading mental-health survey data
2. Encoding categorical variables
3. Splitting data into train/test sets
4. Training models with default parameters
5. Hyperparameter tuning using Grid Search CV
6. Model interpretation via partial dependence and feature importance plots
7. Final performance evaluation (MSE & R²)
8. Predicting severity for a new patient dataset

---

## 📂 Project Structure

.
├── mental_health_model.py # Main training & evaluation script
├── README.md # Project documentation
└── data/
├── MHpredict.csv # Training dataset (not included here)
└── Patient.csv # Patient prediction dataset (not included here)


> **Note:** You must provide your own datasets (`MHpredict.csv` & `Patient.csv`). Update the file paths in the script as needed.

---

## 🚀 Getting Started

### Prerequisites

Install required Python libraries:

```bash
pip install pandas numpy matplotlib scikit-learn pygam
