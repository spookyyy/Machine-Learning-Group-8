# Lab Enhancement: Linear Regression
## Advanced Linear Regression: Handling Overfitting & Multicollinearity

We will enhance basic linear regression by introducing Ridge, Lasso, and ElasticNet regression to:

* Prevent overfitting by adding regularization.
* Handle multicollinearity (when features are highly correlated).
* Improve interpretability by reducing unnecessary features


## Prerequisites
Ensure the following dependencies are installed:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

## Usage 
Run the jupyter notebook to train and evaluate models with different regularization techniques:

```bash
jupyter notebook LabEnhancements_LinearRegression.ipynb
```

## Steps contained in the notebook 

1. Import Libraries - Load necessary libraries for data processing, modeling, and visualization.

2. Generate Synthetic Data - Create a dataset with multicollinearity.

3. Train-Test Split - Split the data into 80% training and 20% testing sets.

4. Train Regression Models - Train and compare four models:

* Linear Regression

* Ridge Regression (L2 Regularization)

* Lasso Regression (L1 Regularization)

* ElasticNet Regression (Combination of L1 & L2)

5. Evaluate Models - Use metrics such as:

* Mean Squared Error (MSE)

* R² Score

6. Visualize Regularization Effects - Analyze how coefficients are affected by different regression techniques.

## Findings:
* Linear Regression tends to overfit when multicollinearity is present.

* Ridge Regression stabilizes coefficients, reducing overfitting.

* Lasso Regression performs feature selection by shrinking some coefficients to zero.

* ElasticNet Regression balances Ridge and Lasso, improving generalization and feature selection.
