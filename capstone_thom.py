"""
ISM2411 Capstone - Small-Business Loan Portfolio Analysis
Author: Jackson Thom
Date: December 6, 2026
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