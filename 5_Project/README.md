# Property Rental Price Prediction With Machine Learning  
## Group 8
- MUHAMMAD DANIYAL BIN MOHD RAZMAN (1221304153)
- MUHAMMAD AJWAD BIN MOHAMAD A'SIM (1211103128)
- NUR ALIA AMELISA SYAZREEN BINTI MOHD SULEI  (1211103602)
- ADRIANA IMAN BINTI NOOR AZRAI (1211103196)

## Executive Summary
Klang Valley's real estate rental prices were investigated and predicted using supervised machine learning techniques in this project. Property rental listings contain parameters such as location, year of construction, monthly rent, type of property, number of rooms, bathrooms, availability of parking, type of furnishing, facilities, and other aspects. The data was originally collected from Mudah.my and later obtained from Kaggle. 

The data preprocessing phase involved handling missing values, encoding categorical variables, and standardizing numerical features to ensure consistency and accuracy Important rental trends were identified via exploratory data analysis (EDA), which highlighted how location, property size, and furnishing condition affect rental prices. To identify the most significant factors influencing rent changes, feature selection approaches such as Principal Component Analysis (PCA) and mutual information regression were used. 

Several machine learning regression techniques, such as Random Forest, Gradient Boosting, XGBoost, AdaBoost, and CatBoost, were used to build predictive models. These models were assessed using performance metrics like Mean Squared Error (MSE) and R-squared (R²). The results showed that Random Forest performed better than the other models, achieving the highest predictive accuracy with the best R² score and the lowest Mean Absolute Error (MAE). This emphasizes the significance of using machine learning for real estate pricing insights, enabling property owners, investors, and tenants to make well-informed rental decisions. 

The findings reveal that location, apartment size, and furnishing status are the key predictors of rental prices. Future modifications to the model could involve including external elements such as economic indicators, infrastructural changes, and public transportation accessibility to boost its prediction robustness. This study shows how machine learning may be used to improve rental market transparency and optimize pricing methods. 


## Project Overview

The main objective of this projects is to use supervised machine learning framework to create reliable model for predicting property rental prices. In order to achieve that, patterns were examined using traditional machine learning models (AdaBoost, XGBoost, GradientBoostingRegressor, CatBoost and Random Forest Regressor) through pipeline including, Preprocessing, Feature engineering, Model Selection and Training, and Model evaluation. The goal is to increase tenant trust in choosing property by aiding them with precise price prediction model.

## How to Run
* Open Project.ipynb in Jupyter Notebook or Google Colab.
* Run the notebook cells step by step to load data, preprocess, train, and evaluate models.
* Adjust hyperparameters or test different models as needed.

## Dataset 
The dataset for this project, sourced from Kaggle, includes 19,991 historical property list in “Mudah.com” website. The dataset comprises 14 features, including property type, location, size, number of rooms, and facilities. There are quite number of Nan data in the dataset such as (completion_year: 9,185 missing) and  The data spans regions in Kuala Lumpur and Selangor, covering condominiums, apartments, Townhouse Condo,  Flat, and service residences.

## 1. Preprocessing (By Muhammad Daniyal Bin Mohd Razman)

 i . Load the the libraries and dataset from CSV file using pd.read_csv()

<table>
  <thead>
    <tr>
      <th>Task</th>
      <th>Library </th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Data Manipulation</td>
      <td>numpy, pandas, re, os</td>
    </tr>
    <tr>
      <td>Visualization</td>
      <td>seaborn, matplotlib.pyplot</td>
    </tr>   
    <tr>
      <td>Tools from Scikit-Learn</td>
      <td>train_test_split, GridSearchCV, mean_squared_error, mean_absolute_error, StandardScaler, cross_val_score, OneHotEncoder, PCA, mutual_info_regression</td>
    </tr>
    <tr>
      <td>Machine Learning Models</td>
      <td>GradientBoostingRegressor, CatBoostRegressor, RandomForestRegressor, AdaBoostRegressor, XGBRegressor </td>
    </tr>
    <tr>
      <td>Model Tuning and Evaluation</td>
      <td>RandomizedSearchCV, r2_score </td>
    </tr>
    <tr>
      <td>Data Manipulation</td>
      <td>numpy, pandas, seaborn, matplotlib.pyplot</td>
    </tr>  
  </tbody>
</table>

<br> ii. Data cleaning were handled using process below :-
- Nan values in 'completion_year' were filled with its mean
- Rows that have Nan data in column 'rooms', 'bathroom', 'prop_name ', 'monthly_rent' were removed
- Input data in column 'rooms' were inspected, removed string data

iii. Data transformation
- Rename the data input in column 'location', by splitting the data and only extract the input after "-" to get a more specific area
-  The number of items listed in column 'facilities 'and 'additional_facilities' were calculated and transform them from string to integer
- Change the data type for column 'monthly_rent', 'size' and 'rooms' from integer to float

iv. Detecting Outliers
- Inspect the input data range for column 'monthly_rent' and 'size' using 'sns.boxplot'
- Each data value in column 'monthly_rent' and 'size' were calculated by Z-score, then converts the Z-scores into a pandas DataFrame, 'z_df'
-  Sorts the z_df in descending order based on the Z-scores of 'monthly_rent' and 'size'
-  Extreme outliers are removedby applying threshold, such as 'monthly_rent' above 30,000 and 'size' more than 20,000

## 2. Feature engineering (By Muhammad Ajwad Bin Mohamad A'sim)

i. Split Dataset
- Train set (70%)
- Test set (20%)
- Validation set (10%)

ii. Feature Importance with Mutual Information
- Mutual information scores were calculated using function make_mi_score, to measure the dependency between features and the target variable.

<table>
  <thead>
    <tr>
      <th>Column name</th>
      <th>mi score </th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>prop_name</td>
      <td>0.798929</td>
    </tr>
    <tr>
      <td>size</td>
      <td>0.528017</td>
    </tr>   
    <tr>
      <td>location</td>
      <td>0.322467</td>
    </tr>
    <tr>
      <td>furnished</td>
      <td>0.191422 </td>
    </tr>
    <tr>
      <td>property_type</td>
      <td>0.187547 </td>
    </tr>
    <tr>
      <td>completion_year</td>
      <td>0.148249</td>
    </tr>
    <tr>
      <td>facilities</td>
      <td>0.133105</td>
    </tr>
    <tr>
      <td>additional_facilities</td>
      <td>0.106129</td>
    </tr>   
    <tr>
      <td>bathroom</td>
      <td>0.078845</td>
    </tr>
    <tr>
      <td>region</td>
      <td>0.074916 </td>
    </tr>
    <tr>
      <td>rooms</td>
      <td>0.069011 </td>
    </tr>
    <tr>
      <td>parking</td>
      <td>0.067365</td>
    </tr>    
  </tbody>
</table>

iii. PCA
- Column 'size', 'rooms', 'completion_year', 'facilities' and 'additional_facilities' were selected to be features for PCA
- Selected features were normalized using  z-score normalization
- PCA were applied to the selected feature, named them PCA_1 to PCA__5
- New DataFrame were created from the PCA transformed data (y_hat), with the PCA component number as columns
- Mutual information were use to calculate between the PCA components and the target variable y_train.

  <table>
  <thead>
    <tr>
      <th>Column name</th>
      <th>PCA_1 </th>
      <th>PCA_2</th>
      <th>PCA_3 </th>  
      <th>PCA_4	</th>
      <th>PCA_5 </th>  
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>size</td>
      <td>0.671571</td>
      <td>0.211640</td>
      <td>-0.063998</td>
      <td>-0.037762</td>
      <td>0.706172</td>  
    </tr>
    <tr>
      <td>rooms</td>
      <td>0.677836</td>
      <td>0.037150</td>
      <td>-0.253536	</td>
      <td>0.160556</td>
      <td>-0.670149</td> 
    </tr>   
    <tr>
      <td>completion_year</td>
      <td>-0.246050</td>
      <td>0.079518</td>
      <td>-0.957382	</td>
      <td>0.030405</td>
      <td>0.125024</td> 
    </tr>
    <tr>
      <td>facilities</td>
      <td>-0.055899	 </td>
      <td>0.701473</td>
      <td>0.025933</td>
      <td>-0.683774	</td>
      <td>-0.191286</td> 
    </tr>
    <tr>
      <td>additional_facilities</td>
      <td>-0.160827 </td>
      <td>0.674863</td>
      <td>0.119878</td>
      <td>0.710158</td>
      <td>-0.000471</td> 
    </tr>
  </tbody>
</table>





<table>
  <thead>
    <tr>
      <th>PCA</th>
      <th>mi score </th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>PCA_5</td>
      <td>0.461276</td>
    </tr>
    <tr>
      <td>PCA_2</td>
      <td>0.451470</td>
    </tr>
    <tr>
      <td>PCA_3</td>
      <td>0.448494</td>
    </tr> 
    <tr>
      <td>PCA_1</td>
      <td>0.442985</td>
    </tr> 
    <tr>
      <td>PCA_4</td>
      <td>0.383116</td>
    </tr> 

  </tbody>
</table>

iv. One Hot Encoder
- Data input in 'X_train', 'X_val', 'X_test' that have column with data type 'object' were replace by one-hot encoded versions of themselves in the new DataFrames 'X_train_encoded', 'X_val_encoded', 'X_test_encoded'.

## 3. Model Selection and Training (By Nur Alia Amelisa Syazreen Binti Mohd Sulei)

i. Model Trainig
- 5 regression models were trained on the encoded training data, Adaboost, Catboost, Random Forest, Gradient Boosting and XGBoost
- models performance were evaluated using MAE and R². Random Forest have the best performace and eventually choosen for this task

  <table>
  <thead>
    <tr>
      <th>Model</th>
      <th>MAE </th>
      <th>R²</th> 
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>AdaBoost</td>
      <td>988.8068132247445</td>
      <td>-0.4965420124435349</td>
    </tr>
    <tr>
      <td>catboost</td>
      <td>235.86508712003868</td>
      <td>0.7220749577816951</td>
    </tr>   
    <tr>
      <td>Gradient Boosting</td>
      <td>302.236852913403</td>
      <td>0.6248153960678364</td>
    </tr>
    <tr>
      <td>XGBoost</td>
      <td>233.98942930082362</td>
      <td>0.6965874455638402</td>
    </tr>
    <tr>
      <td>Random Forest</td>
      <td>193.87639585826048</td>
      <td>0.6846272036886095</td>
    </tr>
  </tbody>
</table>

ii. Hyperparameter Tuning 
- Each key parameter in Random Forest Regressor were defined range of hyperparameters for RandomizedSearchCV 
- RandomizedSearchCV randomly samples from range of hyperparameters to find the best parameters by training set
- To reduce overfit, Cross validation were applied ( cv = 3 )
- the performance results were measured using negative MSE

## 4. Model Evaluation and Result (By Adriana Iman binti Noor Azrai)

i. Model Initialization and Training
- RandomForestRegressor are set with specific parameters, prepares it for training on  dataset.
- max_features='sqrt', to reduce overfitting by not considering all features for each split.
- n_estimators=500, model use 500 decision trees
- random_state=123, for the random number generator

ii. Training, Test, and Validatin set Prediction
- MAE were calculated between 'y_train', 'y_val', 'y_test' values and 'y_pca' values, to measure the average of errors in prediction set.
- R² score were calculated as well to indicate how well the model precision.

   <table>
  <thead>
    <tr>
      <th>Sets</th>
      <th>MAE </th>
      <th>R²</th> 
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Train</td>
      <td>73.57174974418132</td>
      <td>0.9636176722081939</td>
    </tr>
    <tr>
      <td>Test</td>
      <td>72.16642970861533</td>
      <td>0.9716293139411174</td>
    </tr>   
    <tr>
      <td>Validation</td>
      <td>194.67280198476507</td>
      <td>0.6901668479024551</td>
    </tr>
  </tbody>
</table>

## References 
Walord200. (2024). Property rental price prediction [Notebook]. Kaggle. Retrieved February 16, 2025, from https://www.kaggle.com/code/walord200/property-rental-price-prediction
