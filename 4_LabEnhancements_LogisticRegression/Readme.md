# Logistic Regression for Diabetes Prediction

This Jupyter Notebook demonstrates how to use Logistic Regression for predicting whether a patient has diabetes based on medical data. The dataset used is the **Pima Indians Diabetes dataset**, which contains medical information about patients and the target variable (`Outcome`) indicating whether the person has diabetes.

## Table of Contents

1. [Overview](#overview)
2. [Dependencies](#dependencies)
3. [Dataset](#dataset)
4. [Steps](#steps)
    - Data Preprocessing
    - Model Building
    - Model Evaluation
    - ROC Curve and AUC
    - Feature Importance
5. [Results](#results)

## Overview

The notebook uses **Logistic Regression**, a binary classification model, to predict whether a person has diabetes based on a set of medical features like glucose levels, BMI, age, etc. The model is trained on a portion of the dataset and then evaluated on the test set.

## Dependencies

This notebook requires the following Python libraries:
- `pandas`: For data manipulation and loading the dataset.
- `scikit-learn`: For creating the logistic regression model, splitting the data, and evaluating the model.
- `matplotlib` and `seaborn`: For data visualization.
- `numpy`: For numerical operations.

## Dataset

The dataset used in this project is the **Pima Indians Diabetes Dataset**. It contains the following columns:

- **Pregnancies**: Number of pregnancies.
- **Glucose**: Plasma glucose concentration in the blood.
- **BloodPressure**: Blood pressure.
- **SkinThickness**: Skinfold thickness (triceps).
- **Insulin**: Insulin levels.
- **BMI**: Body mass index.
- **DiabetesPedigreeFunction**: A function representing diabetes family history.
- **Age**: Age of the patient.
- **Outcome**: The target variable indicating whether the patient has diabetes (1) or not (0).

The target variable is **Outcome**, and the rest of the columns are the **features** used to train the model.

## Steps

### 1. Data Preprocessing
- The dataset is loaded, and missing values (if any) are checked.
- The features (independent variables) are separated from the target (dependent variable).

### 2. Model Building
- The dataset is split into **training** (80%) and **testing** (20%) sets.
- A **Logistic Regression** model is created and trained using the training data.

### 3. Model Evaluation
After training, the model's performance is evaluated on the test data using:
- **Accuracy**: The proportion of correct predictions.
- **Confusion Matrix**: Shows the true positives, false positives, true negatives, and false negatives.
- **Classification Report**: Includes precision, recall, and F1-score to evaluate the performance of the model.

### 4. ROC Curve and AUC
- The **ROC Curve** is plotted to visualize the model's performance at different classification thresholds.
- The **AUC (Area Under the Curve)** is calculated to evaluate the model's ability to distinguish between classes.

### 5. Feature Importance
- The **coefficients** of the Logistic Regression model are displayed to interpret which features have the most impact on the prediction of diabetes.
- The coefficients are visualized to better understand their influence on the model's decision.

## Results

### Model Performance
- The Logistic Regression model's **accuracy** is computed, and the **classification report** provides a detailed breakdown of its precision, recall, and F1-score.

### ROC Curve
- The **ROC curve** helps visualize the model's performance at different classification thresholds and provides insight into the trade-off between sensitivity and specificity.

### Feature Importance
- The **model coefficients** are analyzed to show how each feature contributes to the prediction of diabetes. Visualizing the coefficients provides a deeper understanding of the most influential features in predicting the outcome.
