import pandas as pd

# Load loan dataset
df = pd.read_csv("data/loan_data.csv")

# Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())



# Target variable distribution
print("\nLoan Status Distribution:")
print(df["Loan_Status"].value_counts())

# Loan status percentage
print("\nLoan Status Percentage:")
print(df["Loan_Status"].value_counts(normalize=True) * 100)

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())


import matplotlib.pyplot as plt

# Loan Status Count
df["Loan_Status"].value_counts().plot(
    kind="bar",
    title="Loan Approval Distribution"
)

plt.xlabel("Loan Status")
plt.ylabel("Number of Applicants")
plt.tight_layout()
plt.savefig("reports/loan_status.png")
plt.show()


# Applicant Income Distribution
plt.figure(figsize=(8, 5))

plt.hist(df["ApplicantIncome"], bins=30)

plt.title("Applicant Income Distribution")
plt.xlabel("Applicant Income")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("reports/applicant_income.png")
plt.show()


# Loan Amount Distribution
plt.figure(figsize=(8, 5))

plt.hist(df["LoanAmount"].dropna(), bins=30)

plt.title("Loan Amount Distribution")
plt.xlabel("Loan Amount")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("reports/loan_amount.png")
plt.show()

# Correlation Analysis

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

print("\nCorrelation Matrix:")
print(correlation)

# Correlation Heatmap
plt.figure(figsize=(10, 6))

plt.imshow(correlation, cmap="coolwarm", aspect="auto")

plt.colorbar()

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=45
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Loan Dataset Correlation Heatmap")
plt.tight_layout()

plt.savefig("reports/correlation_heatmap.png")
plt.show()