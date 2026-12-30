
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------
# 1. Load Dataset
# --------------------------------

df = pd.read_csv("data/loan_data.csv")

print("Dataset loaded successfully")
print("Dataset shape:", df.shape)

# --------------------------------
# 2. Feature Engineering
# --------------------------------

df["TotalIncome"] = (
    df["ApplicantIncome"] + df["CoapplicantIncome"]
)

# This feature is useful for other tasks,
# but NOT for predicting LoanAmount because it uses the target.
df["Income_Loan_Ratio"] = (
    df["TotalIncome"] / df["LoanAmount"].replace(0, np.nan)
)

df["Log_ApplicantIncome"] = np.log1p(
    df["ApplicantIncome"]
)

print("\nNew features created:")
print(
    df[
        [
            "TotalIncome",
            "Income_Loan_Ratio",
            "Log_ApplicantIncome"
        ]
    ].head()
)

# --------------------------------
# 3. Prepare Regression Dataset
# --------------------------------

# Remove rows where target LoanAmount is missing
df = df.dropna(subset=["LoanAmount"]).copy()

# Remove target, classification label and ID
# Do not use Income_Loan_Ratio because it contains LoanAmount
X = df.drop(
    columns=[
        "LoanAmount",
        "Loan_Status",
        "Loan_ID",
        "Income_Loan_Ratio"
    ],
    errors="ignore"
)

# Target variable
y = df["LoanAmount"]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget: LoanAmount")
print("Missing target values:", y.isnull().sum())

# --------------------------------
# 4. Identify Numeric and Categorical Columns
# --------------------------------

numeric_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumeric columns:", numeric_columns)
print("Categorical columns:", categorical_columns)

# --------------------------------
# 5. Create Preprocessing Pipeline
# --------------------------------

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ]
)

# --------------------------------
# 6. Split Dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])

# --------------------------------
# 7. Train Three Regression Models
# --------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Lasso Regression": Lasso(alpha=0.1, max_iter=10000)
}

results = []

for name, model in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    # Compare model coefficients
    fitted_model = pipeline.named_steps["model"]

    if hasattr(fitted_model, "coef_"):
        print("Number of coefficients:", len(fitted_model.coef_))

        if name == "Lasso Regression":
            zero_coefficients = np.sum(
                np.isclose(fitted_model.coef_, 0)
            )
            print("Lasso zero coefficients:", zero_coefficients)

# --------------------------------
# 8. Compare Model Results
# --------------------------------

results_df = pd.DataFrame(results)

print("\nREGRESSION MODEL COMPARISON")
print(results_df)

# Save results
results_df.to_csv(
    "reports/regression_comparison.csv",
    index=False
)

print("\nResults saved to reports/regression_comparison.csv")

# --------------------------------
# 9. Mean Baseline Model
# --------------------------------

baseline_predictions = np.full(
    len(y_test),
    y_train.mean()
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

baseline_r2 = r2_score(
    y_test,
    baseline_predictions
)

print("\nMEAN BASELINE MODEL")
print("MAE:", round(baseline_mae, 2))
print("RMSE:", round(baseline_rmse, 2))
print("R2 Score:", round(baseline_r2, 4))

# --------------------------------
# 10. Finish
# --------------------------------

print("\nRegression task completed successfully!")
