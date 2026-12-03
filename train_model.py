# train_model.py - trains and saves the insurance charge prediction model
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load data
df = pd.read_csv("insurance.csv")
print(df.info())
print(df.describe())
print("Missing values:\n", df.isnull().sum())
df = df.drop_duplicates()

X = df.drop(columns="charges")
y = df["charges"]

# 2. Preprocessing: scale numbers, one-hot encode categories
numeric = ["age", "bmi", "children"]
categorical = ["sex", "smoker", "region"]
preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(drop="first"), categorical),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 3. Compare several algorithms
models = {
    "LinearRegression": LinearRegression(),
    "DecisionTree": DecisionTreeRegressor(random_state=42),
    "RandomForest": RandomForestRegressor(random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
}
print("\n=== Model comparison (test set) ===")
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(f"{name:18s} R2={r2_score(y_test, pred):.3f}  MAE={mean_absolute_error(y_test, pred):,.0f}")

# 4. Hyperparameter tuning on the best candidate
pipe = Pipeline([("prep", preprocess),
                 ("model", GradientBoostingRegressor(random_state=42))])
param_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [2, 3, 4],
    "model__learning_rate": [0.05, 0.1],
}
search = GridSearchCV(pipe, param_grid, cv=5, scoring="r2", n_jobs=-1)
search.fit(X_train, y_train)
print("\nBest params:", search.best_params_)
print(f"Best CV R2: {search.best_score_:.3f}")

# 5. Final evaluation
best = search.best_estimator_
pred = best.predict(X_test)
print(f"Final test R2: {r2_score(y_test, pred):.3f}")
print(f"Final test MAE: ${mean_absolute_error(y_test, pred):,.0f}")

# 6. Save model
joblib.dump(best, "insurance_model.joblib")
print("Model saved to insurance_model.joblib")
