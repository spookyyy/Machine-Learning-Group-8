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
6. [Usage](#usage)

## Overview

The notebook uses **Logistic Regression**, a binary classification model, to predict whether a person has diabetes based on a set of medical features like glucose levels, BMI, age, etc. The model is trained on a portion of the dataset and then evaluated on the test set.

## Dependencies

This notebook requires the following Python libraries:
- `pandas`: For data manipulation and loading the dataset.
- `scikit-learn`: For creating the logistic regression model, splitting the data, and evaluating the model.
- `matplotlib` and `seaborn`: For data visualization.
- `numpy`: For numerical operations.

