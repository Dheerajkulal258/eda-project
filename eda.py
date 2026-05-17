# Import libraries
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# Load dataset
data = pd.read_csv("data/student_data.csv")

print("\n========== DATASET PREVIEW ==========\n")
print(data.head())

# -------------------------------
# Basic Information
# -------------------------------
print("\n========== DATASET INFO ==========\n")
print(data.info())

print("\n========== STATISTICAL SUMMARY ==========\n")
print(data.describe())

# -------------------------------
# Check Missing Values
# -------------------------------
print("\n========== MISSING VALUES ==========\n")
print(data.isnull().sum())

# -------------------------------
# Correlation Heatmap
# -------------------------------
plt.figure()
sns.heatmap(data.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

# -------------------------------
# Pairplot (Relationships)
# -------------------------------
pair = sns.pairplot(data)
pair.fig.suptitle("Feature Relationships", y=1.02)
pair.savefig("outputs/pairplot.png")
plt.close()

# -------------------------------
# Distribution Plots
# -------------------------------
for col in data.columns:
    plt.figure()
    sns.histplot(data[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.tight_layout()
    plt.savefig(f"outputs/{col}_distribution.png")
    plt.close()

# -------------------------------
# Scatter Plot (Key Insight)
# -------------------------------
plt.figure()
sns.scatterplot(x="hours_studied", y="marks", data=data)
plt.title("Hours Studied vs Marks")
plt.tight_layout()
plt.savefig("outputs/study_vs_marks.png")
plt.close()

# -------------------------------
# Boxplot (Outlier Detection)
# -------------------------------
plt.figure()
sns.boxplot(data=data)
plt.title("Boxplot for Outlier Detection")
plt.tight_layout()
plt.savefig("outputs/boxplot.png")
plt.close()

print("\n✅ EDA Completed! Check 'outputs' folder for visualizations.\n")