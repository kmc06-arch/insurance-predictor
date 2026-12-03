# Insurance Cost Helper (미국 의료보험료 예측 CLI)

Predicts yearly US medical insurance charges (in US dollars) with a machine learning regression model, and offers 3 features in a command-line app.

## Dataset
Medical Cost Personal Dataset (insurance.csv), 1,338 US records: age, sex, bmi, children, smoker, region, charges (USD/year).

## Model
- Compared Linear Regression, Decision Tree, Random Forest and Gradient Boosting
- Tuned Gradient Boosting with GridSearchCV (5-fold)
- Final test R² = 0.899, MAE = $2,523
- Saved with joblib as `insurance_model.joblib`

## Features
1. Predict yearly insurance cost and compare it with the average
2. What-if savings from quitting smoking or reaching a healthy BMI
3. Monthly insurance budget plan as a share of income

## How to run
```
pip install pandas scikit-learn joblib
python train_model.py   # trains and saves the model (optional, model is included)
python app.py           # runs the app
```
