# Spotify User Churn Prediction and Analysis

## Overview

This project analyzes a Spotify user dataset to predict customer churn. It employs various machine learning techniques to identify users likely to stop using the service. The analysis includes data preprocessing, handling class imbalance, training multiple classification models, evaluating their performance, interpreting model predictions using SHAP, and segmenting users based on churn risk to provide actionable recommendations.

## Dataset

The analysis uses the `spotify_churn_dataset.csv` file. The dataset contains information about Spotify users, including:

* **User Demographics:** `user_id`, `gender`, `age`, `country`
* **Subscription Details:** `subscription_type`
* **Usage Patterns:** `listening_time`, `songs_played_per_day`, `skip_rate`, `device_type`, `ads_listened_per_week`, `offline_listening`
* **Target Variable:** `is_churned` (1 if the user churned, 0 otherwise)

## Workflow

The Jupyter Notebook (`Spotify_Analysis_Dataset.ipynb`) follows these steps:

1.  **Data Loading & Initial Exploration:** Loads the dataset, displays basic information (shape, head), checks for missing values, and examines the distribution of the target variable (`is_churned`).
2.  **Feature Definition:** Identifies numerical and categorical features. The `user_id` is dropped before modeling.
3.  **Preprocessing Pipeline:**
    * Creates separate pipelines for numerical features (median imputation, StandardScaler) and categorical features (constant imputation for missing values, OneHotEncoder).
    * Combines these using `ColumnTransformer`.
4.  **Data Splitting:** Splits the data into training (80%) and testing (20%) sets, stratified by the target variable to maintain class proportions.
5.  **Handling Class Imbalance:** Applies the Synthetic Minority Over-sampling Technique (SMOTE) to the *preprocessed training data* to address the imbalance between churned and non-churned users.
6.  **Model Training:**
    * **Logistic Regression:** Trained using a pipeline that includes preprocessing. Uses `class_weight='balanced'` on the original training data.
    * **Random Forest Classifier:** Trained on the SMOTE-resampled preprocessed training data.
    * **XGBoost Classifier:** Trained on the SMOTE-resampled preprocessed training data.
7.  **Model Evaluation:**
    * Predicts on the preprocessed test set.
    * Evaluates models using Accuracy, Precision, Recall, F1-Score, ROC AUC Score, Confusion Matrix, and Classification Report.
    * Compares model performance using ROC curves.
8.  **Feature Importance & Interpretation:**
    * Calculates and displays feature importances from the Random Forest and XGBoost models.
    * Uses the SHAP (SHapley Additive exPlanations) library to interpret the predictions of the XGBoost model and visualize feature contributions.
9.  **User Segmentation:** Segments users in the test set into 'low', 'medium', and 'high' churn risk categories based on the predicted probabilities from the XGBoost model using quantiles (`pd.qcut`).
10. **Recommendations:** Provides example actionable strategies based on the risk segments and feature insights (e.g., targeted promotions, personalized content).

## Models Used

* Logistic Regression
* Random Forest Classifier
* XGBoost Classifier

## Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-Score
* ROC AUC Score
* Confusion Matrix
* Classification Report
* ROC Curve

## Key Findings (Example - based on notebook output)

* Feature importance analysis (RF, XGB) highlights factors like listening time, songs played per day, skip rate, age, country, and device type as influential in predicting churn.
* SHAP analysis provides deeper insights into how individual features contribute positively or negatively to the churn prediction for specific users.
* User segmentation successfully categorizes users into distinct risk groups, allowing for targeted retention efforts.

## Recommendations (Example - based on notebook output)

* Target 'high' risk users with specific retention offers or promotions (e.g., discounts, exclusive content). A/B test effectiveness.
* For users with high skip rates, potentially driven by recommendation quality, improve playlist suggestions and music discovery features.
* Send personalized playlist recommendations during users' typical active listening times.
* Offer premium trials or discounts strategically, especially before trial periods end.

## Requirements

* Python 3.x
* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn
* xgboost
* shap
* imblearn (imbalanced-learn)
* collections (built-in)

## How to Run

1.  Ensure you have Python and the listed libraries installed (`pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap imbalanced-learn`).
2.  Make sure the `spotify_churn_dataset.csv` file is in the same directory as the notebook, or update the file path in the first code cell.
3.  Run the cells in the `Spotify_Analysis_Dataset.ipynb` Jupyter Notebook sequentially.

