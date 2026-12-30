
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# --------------------------------
# 1. Load Dataset
# --------------------------------

df = pd.read_csv("data/loan_data.csv")

print("Dataset loaded:", df.shape)

# --------------------------------
# 2. Prepare Features and Target
# --------------------------------

X = df.drop(
    columns=["Loan_Status", "Loan_ID"],
    errors="ignore"
)

y = df["Loan_Status"].map({"Y": 1, "N": 0})

# --------------------------------
# 3. Identify Column Types
# --------------------------------

numeric_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

# --------------------------------
# 4. Create Preprocessing Pipelines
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
# 5. Create Complete ML Pipeline
# --------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)

# --------------------------------
# 6. Split Dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# --------------------------------
# 7. Train Model
# --------------------------------

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel trained successfully")
print("Test accuracy:", round(accuracy, 4))

# --------------------------------
# 8. Save Trained Pipeline
# --------------------------------

joblib.dump(
    model,
    "reports/loan_approval_pipeline.pkl"
)

print("\nPipeline saved successfully")

# --------------------------------
# 9. Load Saved Pipeline
# --------------------------------

loaded_model = joblib.load(
    "reports/loan_approval_pipeline.pkl"
)

print("Saved pipeline loaded successfully")

# --------------------------------
# 10. Create Three New Loan Applications
# --------------------------------

new_applications = pd.DataFrame({

    "Gender": ["Male", "Female", "Male"],
    "Married": ["Yes", "No", "Yes"],
    "Dependents": ["0", "1", "2"],
    "Education": ["Graduate", "Graduate", "Not Graduate"],
    "Self_Employed": ["No", "No", "Yes"],
    "ApplicantIncome": [5000, 3000, 7000],
    "CoapplicantIncome": [1500, 0, 2000],
    "LoanAmount": [150, 100, 200],
    "Loan_Amount_Term": [360, 360, 180],
    "Credit_History": [1.0, 1.0, 0.0],
    "Property_Area": ["Urban", "Rural", "Semiurban"]

})

# --------------------------------
# 11. Predict Using Loaded Pipeline
# --------------------------------

new_predictions = loaded_model.predict(new_applications)

print("\nNEW LOAN APPLICATION PREDICTIONS")

for i, prediction in enumerate(new_predictions, start=1):

    result = "Approved" if prediction == 1 else "Not Approved"

    print(f"Application {i}: {result}")

print("\nTask 2 pipeline completed successfully!")
