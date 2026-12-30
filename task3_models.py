
# WEEK 2 - WEEKLY ASSESSMENT
# TASK 3 - PART 1: CLASSIFICATION MODELS

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from xgboost import XGBClassifier

# 1. Load dataset
df = pd.read_csv("data/loan_data.csv")

print("Dataset loaded:", df.shape)

# 2. Clean data
df = df.drop(columns=["Loan_ID"])

df["Dependents"] = df["Dependents"].replace("3+", "3")
df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce")

# 3. Separate features and target
X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"].map({"N": 0, "Y": 1})

# 4. Identify column types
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

# 6. Split into training, validation and testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    random_state=42, stratify=y_temp
)

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

# 7. Fit preprocessing using training data only
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# 8. Logistic Regression pipeline
logistic_pipeline = Pipeline([
    ("preprocessor", "passthrough"),
    ("model", LogisticRegression(max_iter=2000))
])

logistic_pipeline.fit(X_train_processed, y_train)

logistic_predictions = logistic_pipeline.predict(X_val_processed)
logistic_accuracy = accuracy_score(y_val, logistic_predictions)

# 9. Decision Tree pipeline
tree_pipeline = Pipeline([
    ("preprocessor", "passthrough"),
    ("model", DecisionTreeClassifier(
        max_depth=5, random_state=42
    ))
])

tree_pipeline.fit(X_train_processed, y_train)

tree_predictions = tree_pipeline.predict(X_val_processed)
tree_accuracy = accuracy_score(y_val, tree_predictions)

# 10. Random Forest pipeline with OOB score
forest_pipeline = Pipeline([
    ("preprocessor", "passthrough"),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        oob_score=True,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    ))
])

forest_pipeline.fit(X_train_processed, y_train)

forest_predictions = forest_pipeline.predict(X_val_processed)
forest_accuracy = accuracy_score(y_val, forest_predictions)

print("\nRandom Forest OOB Score:",
      forest_pipeline.named_steps["model"].oob_score_)

# 11. XGBoost with validation early stopping
xgb_model = XGBClassifier(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.05,
    eval_metric="logloss",
    early_stopping_rounds=20,
    random_state=42
)

xgb_pipeline = Pipeline([
    ("preprocessor", "passthrough"),
    ("model", xgb_model)
])

xgb_pipeline.fit(
    X_train_processed,
    y_train,
    model__eval_set=[(X_val_processed, y_val)],
    model__verbose=False
)

xgb_predictions = xgb_pipeline.predict(X_val_processed)
xgb_accuracy = accuracy_score(y_val, xgb_predictions)

# 12. Results table
results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],
    "Validation Score": [
        logistic_accuracy,
        tree_accuracy,
        forest_accuracy,
        xgb_accuracy
    ]
})

print("\n===== CLASSIFICATION RESULTS =====")
print(results.to_string(index=False))

# 13. Logistic Regression probabilities
print("\n===== LOGISTIC REGRESSION PROBABILITIES =====")

probabilities = logistic_pipeline.predict_proba(X_test_processed[:5])
predictions = logistic_pipeline.predict(X_test_processed[:5])

for i in range(5):
    print(f"\nApplication {i+1}")
    print("Probability [Not Approved, Approved]:",
          probabilities[i])
    print("Predicted class:", predictions[i])
    print("Actual class:", y_test.iloc[i])

# 14. Random Forest feature importance
forest_importance = forest_pipeline.named_steps["model"].feature_importances_

forest_features = pd.DataFrame({
    "Feature": feature_names,
    "Importance": forest_importance
}).sort_values(by="Importance", ascending=False)

print("\n===== TOP 5 RANDOM FOREST FEATURES =====")
print(forest_features.head(5).to_string(index=False))

# 15. XGBoost feature importance
xgb_importance = xgb_pipeline.named_steps["model"].feature_importances_

xgb_features = pd.DataFrame({
    "Feature": feature_names,
    "Importance": xgb_importance
}).sort_values(by="Importance", ascending=False)

print("\n===== TOP 5 XGBOOST FEATURES =====")
print(xgb_features.head(5).to_string(index=False))

# 16. Classification report
print("\n===== LOGISTIC REGRESSION REPORT =====")
print(classification_report(y_val, logistic_predictions))

# 17. Save results
results.to_csv("reports/task3_classification_results.csv", index=False)

forest_features.to_csv(
    "reports/task3_forest_importance.csv", index=False
)

xgb_features.to_csv(
    "reports/task3_xgboost_importance.csv", index=False
)

print("\nPART 1 COMPLETED SUCCESSFULLY!")
