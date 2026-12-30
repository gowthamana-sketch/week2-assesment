
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("data/loan_data.csv")

print("Dataset loaded:", df.shape)

# 2. Prepare target
df["Dependents"] = df["Dependents"].replace("3+", "3")
df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce")

df = df.dropna(subset=["LoanAmount"])

# 3. Select features
X = df.drop(columns=["Loan_ID", "LoanAmount", "Loan_Status"])
y = df["LoanAmount"]

# 4. Identify columns
numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

# 5. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# 6. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 7. Transform data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

# 8. Create models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000)
}

results = []
coefficient_data = {}

# 9. Train and evaluate
for name, model in models.items():

    model.fit(X_train_processed, y_train)

    predictions = model.predict(X_test_processed)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    coefficient_data[name] = model.coef_

# 10. Results table
results_df = pd.DataFrame(results)

print("\n===== REGRESSION RESULTS =====")
print(results_df.to_string(index=False))

# 11. Compare coefficients
coefficients_df = pd.DataFrame({
    "Feature": feature_names,
    "Linear Regression": coefficient_data["Linear Regression"],
    "Ridge": coefficient_data["Ridge"],
    "Lasso": coefficient_data["Lasso"]
})

print("\n===== COEFFICIENT COMPARISON =====")
print(coefficients_df.to_string(index=False))

# 12. Count Lasso zero coefficients
lasso_zero_count = np.sum(
    np.isclose(coefficient_data["Lasso"], 0)
)

print("\nLasso zero coefficients:", lasso_zero_count)

# 13. Save results
results_df.to_csv(
    "reports/task3_regression_results.csv", index=False
)

coefficients_df.to_csv(
    "reports/task3_regression_coefficients.csv", index=False
)

print("\nPART 2 COMPLETED SUCCESSFULLY!")
