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