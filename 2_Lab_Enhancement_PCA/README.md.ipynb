{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "6bedab3f-17c2-4043-ad13-07b4d43b0d27",
   "metadata": {},
   "source": [
    "# Lab Enchancement PCA \n",
    "## Analysis of Breast Cancer Through Machine Learning\n",
    "- MUHAMMAD DANIYAL BIN MOHD RAZMAN (1221304153)\n"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "e7b04b5e-eb18-4eea-b41a-11cb75a69de3",
   "metadata": {},
   "source": [
    "### 1. Preprocessing"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "cdc6cd8f-2435-4dc2-a558-ef5c5509d18e",
   "metadata": {},
   "source": [
    " i . Load the the libraries and dataset from CSV file using pd.read_csv()\n",
    "\n",
    "<table>\n",
    "  <thead>\n",
    "    <tr>\n",
    "      <th>Task</th>\n",
    "      <th>Library </th>\n",
    "    </tr>\n",
    "  </thead>\n",
    "  <tbody>\n",
    "    <tr>\n",
    "      <td>Data Manipulation</td>\n",
    "      <td>numpy, pandas</td>\n",
    "    </tr>\n",
    "    <tr>\n",
    "      <td>Visualization</td>\n",
    "      <td>seaborn, matplotlib.pyplot</td>\n",
    "    </tr>   \n",
    "    <tr>\n",
    "      <td>Tools from Scikit-Learn</td>\n",
    "      <td>train_test_split, GridSearchCV, confusion_matrix, roc_curve, StandardScaler, precision_recall_curve, precision_recall_curve, PCA, auc</td>\n",
    "    </tr>\n",
    "    <tr>\n",
    "      <td>Machine Learning Models</td>\n",
    "      <td>LogisticRegression </td>\n",
    "    </tr>\n",
    "  </tbody>\n",
    "</table>"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "c82fd869-73aa-4a56-a0ce-81efb585c44f",
   "metadata": {},
   "source": [
    "<br> ii. Data cleaning were handled using process below :-\n",
    "- Column 'id' and 'Unnamed: 32' were removed, because they are less meaningful\n",
    "- Input data in column 'diagnosis' were replaced, 'B': 0 and 'M': 1"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "62b6360b-f247-4ba5-894d-c3bf6292ef44",
   "metadata": {},
   "source": [
    "### 2. Data Preparation"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "ad35480d-c198-45f1-95e2-22e5551e5caa",
   "metadata": {},
   "source": [
    "i. Data spliting\n",
    "- the dataset were split to train and test set, with ratio (80 : 20)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "75390f42-65c8-4bb4-ae1b-5f912d771072",
   "metadata": {},
   "source": [
    "ii. Feature normalization\n",
    "- StandardScaler were used to standardized the features, because logistic regression are sensitive with input feautures scale"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "44f358c0-aa6a-4d82-ae63-6ac32d61b3d9",
   "metadata": {},
   "source": [
    "### 3. Dimensionality Reduction (PCA)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "2552a702-a44e-43fb-9ec9-fae714c1ecb1",
   "metadata": {},
   "source": [
    "i. PCA applied to 'X_train'\n",
    "-identify the principal components that capture the most variance <br>\n",
    "<br>"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "6646ad3b-30c8-4f6b-bb84-eff940072af3",
   "metadata": {},
   "source": [
    "ii. Cumulative Explained Variance\n",
    "- adds the variance ratios for each principal component to determine the overall percentage of variation explained."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "e25990a9-a89e-4019-89f7-e0fc6164fa12",
   "metadata": {},
   "source": [
    "ii. Visualizing Variance Retention\n",
    "- The cumulative variation explained by each additional principal component were examined in line graphs\n",
    "- To assisting in determining how many components should be kept for the best dimensionality reduction.\n",
    "-  From 30 component, 10 components explain 95% of the variance."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "c80e40e0-2fe0-47d4-a996-eb57b3010a4c",
   "metadata": {},
   "source": [
    "### 4. Model Training and Optimization"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "1d42dd50-d2bd-42d3-8e1b-a301f6673f07",
   "metadata": {},
   "source": [
    "i. Hyperparameter \n",
    "- optimize_model_parameters uses GridSearchCV to perform a grid search over specified hyperparameters for a logistic regression model, aiming to find the best combination that maximise accuracy through 5 fold cross validation\n",
    "- optimize_model_parameters returns the optimal parameters, the best score achieved during cross-validation, and the tuning results"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "8adc59a0-71b3-4fe4-b16f-dd7fd5b90786",
   "metadata": {},
   "source": [
    "ii. Based Model initialization\n",
    "- Logistic Regression were train as based model, using optimal parameters (C=10, penalty='l2')"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "4d8e2808-45f4-4b01-aafb-965219c453ff",
   "metadata": {},
   "source": [
    "iii. Performance metric \n",
    "- assess_model_performance calculates performance metrics like accuracy, sensitivity, specificity, precision, and F1-score from the model's predictions on the test set"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "5425d350-9d2c-4085-abd1-8e3a1f76697f",
   "metadata": {},
   "source": [
    "iv. Enhancement model with PCA\n",
    "- evaluate_pca_components tests different numbers of principal components, applying PCA to both training and test sets\n",
    "- analysis shows that using only 2 principal components leads to the highest test set accuracy of 0.991"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "0111507d-1509-4b9d-a141-a014faecc37f",
   "metadata": {},
   "source": [
    "### 5. Model Evaluation"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "17f3f56f-a3ff-4cb4-aab5-7970d199c7c4",
   "metadata": {},
   "source": [
    "i. Threshold\n",
    "- Performanced of Enhancement model with PCA were evaluated across ( 0.9 to 0.1, decreasing by 0.1) thresholds to understand how changing the threshold affects the model's classification metrics\n",
    "- For each threshold, the model's probability predictions are converted into binary class predictions by comparing them against the threshold"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "1049ef5a-bdd1-4167-ada3-d0e59b01bd71",
   "metadata": {},
   "source": [
    "ii. Confusion Matrix\n",
    "- confusion_matrix(y_test, class_predictions) helps in calculating key performance metrics like accuracy, sensitivity, specificity, and precision"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "726123ab-20d6-40b7-8621-6f27325aa731",
   "metadata": {},
   "source": [
    "### 6. Results"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "6edb2739-bcdd-4fb6-a3f5-f2e9d1997425",
   "metadata": {},
   "source": [
    "i. Bar Chart\n",
    "- A bar chart that compares the performance of the baseline and PCA-optimized models shows that the PCA-optimized model performs better than the baseline model in terms of F1-score, accuracy, sensitivity, specificity, and precision. "
   ]
  },
  {
   "cell_type": "markdown",
   "id": "1472defa-8c79-4ac9-b7f1-54253f157463",
   "metadata": {},
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
