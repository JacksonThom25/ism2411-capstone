
"""
ISM2411 Capstone - Small-Business Loan Portfolio Analysis
Author: Jackson Thom
Date: December 6, 2026

Business Questions:
1. How do credit scores affect loan default rates?
2. How does total profit vary by loan application month?
3. How does loan size affect profitability?

AI Disclosure: ChatGPT was used to assist with Python code,
data cleaning, visualizations, interpreting results,
and drafting the written report.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD

DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDuplicate rows:")
print(df.duplicated().sum())

# Data Quality Observations
# - 30 missing application dates
# - 128 missing regions
# - 91 missing credit scores
# - 40 duplicate rows
# - Loan amount and profit are stored as text
# - Industry names contain spelling errors
# - 3 rows have an unrealistic employee count of 9999
# - 521 loans have negative profits
# - Application dates contain inconsistent formats and invalid entries

# 2. CLEAN

# Standardize column names to make them easier to reference.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Convert dates while preserving valid dates in different formats.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)

# Remove currency symbols and commas to allow calculations.
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Standardize industry names so matching industries are grouped together.
df["industry"] = df["industry"].str.strip().str.title()

df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

print("\nUpdated industry names:")
print(df["industry"].value_counts())

print("\nUpdated data types:")
print(df.dtypes)

print("\nRemaining missing values:")
print(df.isnull().sum())

# Remove duplicate rows to avoid counting the same loan twice.
print("\nDuplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()

# Remove employee counts of 9999 because they are unrealistic
# for a small business and appear to be data entry errors.
df = df[df["employees"] != 9999]

# Replace missing regions with Unknown to retain the loans
# without assuming where the businesses are located.
df["region"] = df["region"].fillna("Unknown")

# Keep missing credit scores because replacing them with an
# average could distort the analysis of credit risk.

# Keep loans with missing dates because they can still be
# included in analyses that do not require dates.

# Keep negative profits because loan losses are real financial
# outcomes and removing them would overstate profitability.

print("\nClean shape:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nCleaned descriptive statistics:")
print(df.describe())

print("\nLoan statuses:")
print(df["loan_status"].value_counts())

# 3. DERIVED COLUMNS

# Extract months and quarters for time-based analysis.
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter

# Calculate profit as a percentage of the original loan amount.
df["profit_margin"] = (df["profit"] / df["loan_amount"]) * 100

# Identify defaulted loans to calculate default rates.
df["is_default"] = df["loan_status"] == "Default"

# 4. DESCRIPTIVE SUMMARY

print("\nPortfolio summary:")
print("Total loans:", len(df))
print("Total loan amount:", round(df["loan_amount"].sum(), 2))
print("Total profit:", round(df["profit"].sum(), 2))
print("Default rate (%):", round(df["is_default"].mean() * 100, 2))

print("\nIndustries:")
print(df["industry"].value_counts())

print("\nRegions:")
print(df["region"].value_counts())


from pathlib import Path

Path("charts").mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

# 5. BUSINESS QUESTION 1
# Credit scores and default rates

credit_data = df.dropna(subset=["credit_score"]).copy()

credit_data["credit_group"] = pd.cut(
    credit_data["credit_score"],
    bins=[0, 600, 650, 700, 750, 851],
    labels=["Below 600", "600-649", "650-699", "700-749", "750+"],
    right=False
)

credit_summary = credit_data.groupby("credit_group", observed=True).agg(
    loan_count=("loan_id", "size"),
    default_rate=("is_default", "mean")
)

credit_summary["default_rate"] *= 100

print("\nBusiness Question 1:")
print(credit_summary.round(2))

plt.figure(figsize=(9, 5))
plt.bar(
    credit_summary.index,
    credit_summary["default_rate"],
    color="steelblue"
)
plt.title("Loan Default Rate by Credit Score")
plt.xlabel("Credit Score Range")
plt.ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig("charts/q1_credit_scores.png", dpi=150, bbox_inches="tight")
plt.close()

#Finding: Loans with credit scores below 600 had a default rate
# of 27.34%, compared to only 3.30% for scores of 750 or higher.
# The bank should consider stricter lending requirements for
# borrowers with lower credit scores to reduce potential losses.


# 6. BUSINESS QUESTION 2
# Monthly financial performance

monthly_profit = df.groupby("month")["profit"].sum()

print("\nBusiness Question 2:")
print(monthly_profit.round(2))
print("Highest profit month:", monthly_profit.idxmax())
print("Lowest profit month:", monthly_profit.idxmin())

plt.figure(figsize=(10, 5))
plt.plot(
    monthly_profit.index,
    monthly_profit.values,
    marker="o",
    color="seagreen",
    linewidth=2
)
plt.axhline(0, color="gray", linestyle="--")
plt.title("Total Recorded Profit by Application Month")
plt.xlabel("Application Month")
plt.ylabel("Total Profit ($)")
plt.xticks(
    range(1, 13),
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
)
plt.tight_layout()
plt.savefig("charts/q2_monthly_profit.png", dpi=150, bbox_inches="tight")
plt.close()

# Finding: Loans from September generated the highest total profit
# at $666,337.48, while loans from April produced a loss of
# $1,247,562.89. The bank should investigate differences in lending
# decisions and borrower characteristics between these months.


# 7. BUSINESS QUESTION 3
# Loan amounts and profitability

df["loan_size"] = pd.cut(
    df["loan_amount"],
    bins=[0, 50000, 100000, 250000, float("inf")],
    labels=["Under $50k", "$50k-100k", "$100k-250k", "$250k+"],
    right=False
)

loan_summary = df.groupby("loan_size", observed=True).agg(
    loan_count=("loan_id", "size"),
    total_loan_amount=("loan_amount", "sum"),
    total_profit=("profit", "sum")
)

loan_summary["profit_rate"] = (
    loan_summary["total_profit"] /
    loan_summary["total_loan_amount"]
) * 100

print("\nBusiness Question 3:")
print(loan_summary.round(2).to_string())

plt.figure(figsize=(9, 5))
plt.bar(
    loan_summary.index,
    loan_summary["profit_rate"],
    color="darkcyan"
)
plt.axhline(0, color="gray", linestyle="--")
plt.title("Profitability by Loan Size")
plt.xlabel("Loan Amount")
plt.ylabel("Profit as Percentage of Loan Amount (%)")
plt.tight_layout()
plt.savefig("charts/q3_loan_profitability.png", dpi=150, bbox_inches="tight")
plt.close()

# Finding: Loans of $250,000 or more had a positive profit rate
# of 0.57%, while loans under $50,000 had a negative rate of 0.95%.
# The bank should review its smaller loan pricing and lending
# requirements to improve profitability.


# 8. SAVE CLEAN DATA

df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete.")
print("Cleaned data and all three charts saved successfully.")
