# =====================================================
# PREDIKSI PENYAKIT DIABETES
# RANDOM FOREST + SMOTE
# =====================================================

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from imblearn.over_sampling import SMOTE

# =====================================================
# 1. IMPORT DATASET
# =====================================================

print("="*60)
print("IMPORT DATASET")
print("="*60)

df = pd.read_csv("diabetes.csv")

print("\n5 Data Pertama:")
print(df.head())

# =====================================================
# 2. PREPROCESSING DATA
# =====================================================

print("\n" + "="*60)
print("PREPROCESSING DATA")
print("="*60)

# Mengganti nilai 0 yang tidak masuk akal
kolom = [
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI'
]

for col in kolom:
    df[col] = df[col].replace(
        0,
        df[col].median()
    )

print("\nMissing Value:")
print(df.isnull().sum())

# =====================================================
# 3. MEMISAHKAN INPUT DAN OUTPUT
# =====================================================

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

print("\nDistribusi Data Sebelum SMOTE")
print(y.value_counts())

# =====================================================
# 4. SMOTE
# =====================================================

smote = SMOTE(random_state=42)

X_smote, y_smote = smote.fit_resample(X, y)

print("\nDistribusi Data Setelah SMOTE")
print(pd.Series(y_smote).value_counts())

# =====================================================
# 5. SPLIT DATA
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_smote,
    y_smote,
    test_size=0.2,
    random_state=42
)

print("\nJumlah Data Training :", len(X_train))
print("Jumlah Data Testing  :", len(X_test))

# =====================================================
# 6. MEMBANGUN MODEL RANDOM FOREST
# =====================================================

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=15,
    random_state=42
)

# =====================================================
# 7. TRAINING MODEL
# =====================================================

print("\nTraining Model...")

model.fit(X_train, y_train)

print("Training Selesai!")

# =====================================================
# 8. PREDIKSI
# =====================================================

y_pred = model.predict(X_test)

# =====================================================
# 9. EVALUASI MODEL
# =====================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "="*60)
print("HASIL EVALUASI MODEL")
print("="*60)

print(f"\nAccuracy : {accuracy:.2%}")

# =====================================================
# CONFUSION MATRIX
# =====================================================

print("\nConfusion Matrix")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# =====================================================
# CLASSIFICATION REPORT
# =====================================================

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# =====================================================
# 10. MENYIMPAN MODEL
# =====================================================

with open("model_diabetes.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel berhasil disimpan!")
print("Nama File : model_diabetes.pkl")