# =====================================================
# KOTAK MAHINDRA BANK
# MACHINE LEARNING PREDICTION MODEL
# CSV FILE VERSION
# =====================================================

# Install libraries first if not installed
# pip install pandas numpy scikit-learn matplotlib seaborn joblib

# =====================================================
# IMPORT LIBRARIES
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =====================================================
# LOAD CSV FILE
# =====================================================

file_path = r"C:\Users\khatr\Downloads\kotakBS.csv"

df = pd.read_csv(file_path)

# =====================================================
# SHOW DATA
# =====================================================

print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== COLUMN NAMES =====")
print(df.columns)

# =====================================================
# REMOVE MISSING VALUES
# =====================================================

df = df.dropna()

# =====================================================
# CONVERT TEXT COLUMNS INTO NUMBERS
# =====================================================

label_encoder = LabelEncoder()

for column in df.columns:
    if df[column].dtype == 'object':
        df[column] = label_encoder.fit_transform(df[column].astype(str))

# =====================================================
# TARGET COLUMN
# =====================================================

# CHANGE THIS COLUMN NAME IF NEEDED
target_column = "Loan_Status"

# Check if target column exists
if target_column not in df.columns:
    print(f"\nERROR: '{target_column}' column not found.")
    print("Available columns are:")
    print(df.columns)
    exit()

# =====================================================
# FEATURES & TARGET
# =====================================================

X = df.drop(target_column, axis=1)
y = df[target_column]

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# CREATE MODEL
# =====================================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# =====================================================
# TRAIN MODEL
# =====================================================

model.fit(X_train, y_train)

# =====================================================
# PREDICTIONS
# =====================================================

y_pred = model.predict(X_test)

# =====================================================
# ACCURACY
# =====================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL ACCURACY =====")
print(f"Accuracy: {accuracy:.2f}")

# =====================================================
# CLASSIFICATION REPORT
# =====================================================

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Kotak Mahindra Bank Prediction Model")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance)

# =====================================================
# SAVE MODEL
# =====================================================

joblib.dump(model, "kotak_prediction_model.pkl")

print("\nModel Saved Successfully!")

# =====================================================
# SAMPLE PREDICTION
# =====================================================

sample_data = X.iloc[:1]

prediction = model.predict(sample_data)

print("\n===== SAMPLE PREDICTION =====")
print(prediction)
