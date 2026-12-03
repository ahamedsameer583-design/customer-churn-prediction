# Customer Churn Prediction with Explainable ML

Predicts which telecom customers are likely to leave, explains why, and
lets a business user test individual customers in a web app.

**Live demo:** <your Streamlit link>

![App screenshot](images/app_screenshot.png)

## Problem
Retaining a customer costs far less than acquiring one. The goal is to flag
customers at risk of churning, so a retention team can contact them first.

## Data
IBM Telco Customer Churn dataset (Kaggle), 7,043 customers, ~26% churn.
Link: <Kaggle URL>

## Approach
1. Cleaning: fixed blank `TotalCharges` values (new customers with 0 tenure),
   one-hot encoded categorical features.
2. Stratified 80/20 train/test split.
3. Compared Logistic Regression, Random Forest and XGBoost.
4. Tuned XGBoost with randomized search and 5-fold cross-validation.
5. Chose the decision threshold using an assumed cost for missed churners vs.
   false alarms, on cross-validated training predictions (test set untouched).
6. Explained predictions with SHAP; tracked experiments with MLflow.

## Results
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| (paste your table here) | | | | |

Final model at threshold <your value>: recall <x>, precision <y>.

## What drives churn (SHAP)
![SHAP summary](images/shap_beeswarm.png)
<3 to 4 sentences in your own words, based on your plots>

## Limitations
- SHAP shows what the model relies on, not what causes churn.
- The cost ratio (missed churner = 5x a false alarm) is an assumption.
- Single dataset; no time dimension, so it was not tested on future customers.

## Run locally
    pip install -r requirements.txt
    streamlit run src/app.py

## Tech stack
Python, pandas, scikit-learn, XGBoost, SHAP, MLflow, Streamlit