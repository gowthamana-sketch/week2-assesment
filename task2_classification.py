import pandas as pd

# Load dataset
df = pd.read_csv("data/loan_data.csv")

# Display dataset information
print("Dataset Shape:", df.shape)

# Separate features and target
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"].map({"Y": 1, "N": 0})

print("\nFeatures:")
print(X.head())

print("\nTarget Distribution:")
print(y.value_counts())


from sklearn.model_selection import train_test_split

# First split: 60% training, 40% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# Second split: 20% validation, 20% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Display dataset sizes
print("\nTraining Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)


# Identify numerical columns
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Identify categorical columns
categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical Features:")
print(numeric_features)

print("\nCategorical Features:")
print(categorical_features)


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

print("\nPreprocessing Pipeline Created Successfully!")


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Create Logistic Regression pipeline
logistic_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the model
logistic_model.fit(X_train, y_train)

# Validation predictions
y_pred = logistic_model.predict(X_val)

# Calculate accuracy
accuracy = accuracy_score(y_val, y_pred)

print("\nLogistic Regression Results")
print("Validation Accuracy:", accuracy)

# Classification report
print("\nClassification Report:")
print(classification_report(y_val, y_pred))


from sklearn.tree import DecisionTreeClassifier

# Create Decision Tree pipeline
decision_tree_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

# Train model
decision_tree_model.fit(X_train, y_train)

# Validation predictions
dt_predictions = decision_tree_model.predict(X_val)

# Calculate accuracy
dt_accuracy = accuracy_score(y_val, dt_predictions)

print("\nDecision Tree Results")
print("Validation Accuracy:", dt_accuracy)

print("\nClassification Report:")
print(classification_report(y_val, dt_predictions))


from sklearn.ensemble import RandomForestClassifier

# Create Random Forest pipeline
random_forest_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42
    ))
])

# Train model
random_forest_model.fit(X_train, y_train)

# Validation predictions
rf_predictions = random_forest_model.predict(X_val)

# Calculate accuracy
rf_accuracy = accuracy_score(y_val, rf_predictions)

print("\nRandom Forest Results")
print("Validation Accuracy:", rf_accuracy)

print("\nClassification Report:")
print(classification_report(y_val, rf_predictions))


from xgboost import XGBClassifier

# Create XGBoost pipeline
xgboost_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42
    ))
])

# Train model
xgboost_model.fit(X_train, y_train)

# Validation predictions
xgb_predictions = xgboost_model.predict(X_val)

# Calculate accuracy
xgb_accuracy = accuracy_score(y_val, xgb_predictions)

print("\nXGBoost Results")
print("Validation Accuracy:", xgb_accuracy)

print("\nClassification Report:")
print(classification_report(y_val, xgb_predictions))


# Compare model accuracy

model_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],
    "Accuracy": [
        accuracy,
        dt_accuracy,
        rf_accuracy,
        xgb_accuracy
    ]
})

print("\nModel Comparison:")
print(model_results.sort_values(
    by="Accuracy",
    ascending=False
))

# Save comparison
model_results.to_csv(
    "reports/classification_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")


from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

# Store models
models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": decision_tree_model,
    "Random Forest": random_forest_model,
    "XGBoost": xgboost_model
}

plt.figure(figsize=(9, 6))

for name, model in models.items():

    # Get prediction probabilities
    probabilities = model.predict_proba(X_val)[:, 1]

    # Calculate AUC
    auc = roc_auc_score(y_val, probabilities)

    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(
        y_val,
        probabilities
    )

    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    print(f"{name} ROC-AUC: {auc:.3f}")

# Random prediction line
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()

plt.savefig("reports/roc_curve.png")
plt.show()

print("\nROC Curve saved successfully!")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Select best model based on validation accuracy
best_model_name = model_results.sort_values(
    by="Accuracy",
    ascending=False
).iloc[0]["Model"]

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)

# Predict on test data
test_predictions = best_model.predict(X_test)

# Calculate test metrics
print("\nFinal Test Results")

print("Accuracy:", accuracy_score(y_test, test_predictions))
print("Precision:", precision_score(y_test, test_predictions, zero_division=0))
print("Recall:", recall_score(y_test, test_predictions, zero_division=0))
print("F1 Score:", f1_score(y_test, test_predictions, zero_division=0))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))



from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Different tree depths
depths = [1, 3, 5, 10, None]

train_scores = []
val_scores = []

for depth in depths:

    # Create Decision Tree
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    # Train model
    model.fit(X_train, y_train)

    # Training accuracy
    train_pred = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_pred)

    # Validation accuracy
    val_pred = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, val_pred)

    train_scores.append(train_accuracy)
    val_scores.append(val_accuracy)

    print(
        f"Depth {depth}: "
        f"Train {train_accuracy:.3f}, "
        f"Validation {val_accuracy:.3f}"
    )

# Plot comparison
plt.figure(figsize=(9, 5))

plt.plot(
    ["1", "3", "5", "10", "None"],
    train_scores,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    ["1", "3", "5", "10", "None"],
    val_scores,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Decision Tree Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Overfitting Analysis")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("reports/overfitting_analysis.png")
plt.show()


from sklearn.model_selection import cross_val_score

# Create Logistic Regression pipeline
cv_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Perform 5-fold cross-validation
cv_scores = cross_val_score(
    cv_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\n5-Fold Cross Validation Results:")
print("Individual Scores:", cv_scores)
print("Mean Accuracy:", cv_scores.mean())
print("Standard Deviation:", cv_scores.std())


from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Use numerical columns only for this demonstration
X_numeric = df.select_dtypes(include=["int64", "float64"])

# Remove identifier column if present
X_numeric = X_numeric.drop(
    columns=["Loan_ID"],
    errors="ignore"
)

y_leak = df["Loan_Status"].map({"Y": 1, "N": 0})

# Incorrect approach: scaling before splitting
scaler_wrong = StandardScaler()
X_scaled_wrong = scaler_wrong.fit_transform(X_numeric)

X_train_wrong, X_val_wrong, y_train_wrong, y_val_wrong = train_test_split(
    X_scaled_wrong,
    y_leak,
    test_size=0.2,
    random_state=42,
    stratify=y_leak
)

wrong_model = LogisticRegression(max_iter=1000)
wrong_model.fit(X_train_wrong, y_train_wrong)

wrong_accuracy = accuracy_score(
    y_val_wrong,
    wrong_model.predict(X_val_wrong)
)

# Correct approach: split first, scale training data only
X_train_raw, X_val_raw, y_train_raw, y_val_raw = train_test_split(
    X_numeric,
    y_leak,
    test_size=0.2,
    random_state=42,
    stratify=y_leak
)

scaler_correct = StandardScaler()

X_train_correct = scaler_correct.fit_transform(X_train_raw)
X_val_correct = scaler_correct.transform(X_val_raw)

correct_model = LogisticRegression(max_iter=1000)
correct_model.fit(X_train_correct, y_train_raw)

correct_accuracy = accuracy_score(
    y_val_raw,
    correct_model.predict(X_val_correct)
)

print("\nData Leakage Demonstration")
print("Accuracy with incorrect scaling:", wrong_accuracy)
print("Accuracy with correct scaling:", correct_accuracy)


from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

# Select numerical columns
numeric_data = df.select_dtypes(include=["int64", "float64"])

# Scale numerical data before KNN imputation
scaler = StandardScaler()
scaled_data = scaler.fit_transform(numeric_data)

# Apply KNN Imputer
knn_imputer = KNNImputer(n_neighbors=5)

imputed_data = knn_imputer.fit_transform(scaled_data)

print("\nKNN Imputer Results")
print("Original Shape:", numeric_data.shape)
print("After Imputation:", imputed_data.shape)

print("\nMissing Values After Imputation:")
print(pd.DataFrame(imputed_data).isnull().sum().sum())


from sklearn.preprocessing import OrdinalEncoder
import pandas as pd

# Create sample ordered data
size_data = pd.DataFrame({
    "Property_Size": [
        "Low",
        "Medium",
        "High",
        "Low",
        "High"
    ]
})

# Define the correct order
size_order = [["Low", "Medium", "High"]]

# Create Ordinal Encoder
ordinal_encoder = OrdinalEncoder(
    categories=size_order
)

# Transform the data
size_data["Encoded_Size"] = ordinal_encoder.fit_transform(
    size_data[["Property_Size"]]
)

print("\nOrdinal Encoding Results:")
print(size_data)