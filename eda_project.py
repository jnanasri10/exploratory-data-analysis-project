"""
Exploratory Data Analysis (EDA) Project

Features:
- Data Cleaning
- Statistical Summary
- Missing Value Analysis
- Correlation Analysis
- Data Visualization

Author: Your Name
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("dataset.csv")

# Basic Information
print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)

print("\nShape:", df.shape)

print("\nColumns:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# Correlation Analysis
numeric_df = df.select_dtypes(include=np.number)

correlation_matrix = numeric_df.corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)

# Correlation Heatmap
plt.figure(figsize=(10, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# Distribution Plots
numeric_columns = numeric_df.columns

for column in numeric_columns:
    plt.figure(figsize=(8, 4))

    sns.histplot(
        df[column],
        kde=True,
        color="skyblue"
    )

    plt.title(f"Distribution of {column}")
    plt.tight_layout()
    plt.show()

# Boxplots for Outlier Detection
for column in numeric_columns:
    plt.figure(figsize=(8, 4))

    sns.boxplot(
        x=df[column],
        color="orange"
    )

    plt.title(f"Boxplot of {column}")
    plt.tight_layout()
    plt.show()

print("\nEDA Completed Successfully!")
