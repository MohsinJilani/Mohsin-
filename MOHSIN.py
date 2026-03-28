# Person 1: Data loading and preprocessing

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================================================
# Set the folder that contains train.csv
# Change this if your file is stored elsewhere
# ============================================================
BASE_DIR = r"D:\PFAI\plab05\POSTLAB#5"
train_path = os.path.join(BASE_DIR, "train.csv")
gender_path = os.path.join(BASE_DIR, "gender_submission.csv")

# ============================================================
# Check if the training file exists
# ============================================================
if not os.path.exists(train_path):
    raise FileNotFoundError(
        f"train.csv not found at: {train_path}\n"
        f"Please place train.csv inside {BASE_DIR} or update BASE_DIR."
    )

# ============================================================
# Load the training dataset
# ============================================================
df = pd.read_csv(train_path)

# ============================================================
# Optional: load gender_submission.csv for preview/reference
# ============================================================
if os.path.exists(gender_path):
    gender_df = pd.read_csv(gender_path)
else:
    gender_df = None
    print(f"Warning: gender_submission.csv not found at: {gender_path}")

# ============================================================
# Select only the important columns
# Survived is the target label
# ============================================================
cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Survived"]
df = df[cols].copy()

# ============================================================
# Fill missing values
# ============================================================
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# ============================================================
# Convert categorical variables into numeric columns
# ============================================================
df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True)

# ============================================================
# Split features and target
# ============================================================
X = df.drop("Survived", axis=1).values.astype(np.float32)
y = df["Survived"].values.astype(np.float32)

# ============================================================
# Standardize the feature values
# ============================================================
scaler = StandardScaler()
X = scaler.fit_transform(X).astype(np.float32)

# ============================================================
# Split into training and testing sets
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================================
# Print output so we can verify the preprocessing worked
# ============================================================
print("Data loaded and preprocessed successfully.")
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

if gender_df is not None:
    print("\nGender submission preview:")
    print(gender_df.head())