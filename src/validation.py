# validation.py
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

print("🔍 VALIDATING MODEL PERFORMANCE")
print("="*50)

# Load data and model
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "dataset", "waterQuality1.csv")
df = pd.read_csv(DATA_PATH)

# Replace '#NUM!' error values with NaN
df = df.replace('#NUM!', np.nan)

# Convert all columns except 'is_safe' to numeric
for col in df.columns:
    if col != 'is_safe':
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Load your trained CatBoost
model = joblib.load(os.path.join(MODELS_DIR, "CatBoost.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
imputer = joblib.load(os.path.join(MODELS_DIR, "imputer.pkl"))

# Safety thresholds for feature engineering (must match train_models.py)
safety_thresholds = {
    'aluminium': 2.8, 'ammonia': 32.5, 'arsenic': 0.01, 'barium': 2,
    'cadmium': 0.005, 'chloramine': 4, 'chromium': 0.1, 'copper': 1.3,
    'flouride': 1.5, 'bacteria': 0, 'viruses': 0, 'lead': 0.015,
    'nitrates': 10, 'nitrites': 1, 'mercury': 0.002, 'perchlorate': 56,
    'radium': 5, 'selenium': 0.5, 'silver': 0.1, 'uranium': 0.3
}

# Create engineered features (must match train_models.py)
# 1. Create binary exceedance features
for chemical, threshold in safety_thresholds.items():
    if chemical in df.columns:
        df[f'{chemical}_exceeds'] = (df[chemical] > threshold).astype(int)

# 2. Count total exceedances
exceedance_cols = [f'{chem}_exceeds' for chem in safety_thresholds.keys() 
                   if f'{chem}_exceeds' in df.columns]
df['total_exceedances'] = df[exceedance_cols].sum(axis=1)

# 3. Ratio features
for chemical, threshold in safety_thresholds.items():
    if chemical in df.columns:
        df[f'{chemical}_ratio'] = df[chemical] / (threshold + 0.001)

# 4. Interaction features for toxic pairs
toxic_pairs = [('arsenic', 'lead'), ('cadmium', 'mercury'), 
               ('nitrates', 'nitrites'), ('bacteria', 'viruses')]
for chem1, chem2 in toxic_pairs:
    if chem1 in df.columns and chem2 in df.columns:
        df[f'{chem1}_{chem2}_toxic_sum'] = df[chem1] + df[chem2]

# Prepare features
X = df.drop('is_safe', axis=1)
y = df['is_safe']

# Convert target to numeric and remove NaN rows
y = pd.to_numeric(y, errors='coerce')
valid_idx = y.notna()
X = X[valid_idx]
y = y[valid_idx]

# Preprocess
X_imputed = imputer.transform(X)
X_scaled = scaler.transform(X_imputed)

# =============================
# 1. CROSS-VALIDATION (Most Important)
# =============================
print("\n📊 5-FOLD CROSS-VALIDATION RESULTS:")
print("-"*40)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='accuracy')

print(f"Fold 1: {cv_scores[0]:.4f}")
print(f"Fold 2: {cv_scores[1]:.4f}")
print(f"Fold 3: {cv_scores[2]:.4f}")
print(f"Fold 4: {cv_scores[3]:.4f}")
print(f"Fold 5: {cv_scores[4]:.4f}")
print(f"\nMean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

if cv_scores.mean() > 0.95:
    print("✅ Cross-validation confirms model is robust!")

# =============================
# 2. TRAIN-TEST GAP ANALYSIS
# =============================
print("\n📊 TRAIN-TEST PERFORMANCE GAP:")
print("-"*40)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

train_acc = accuracy_score(y_train, train_pred)
test_acc = accuracy_score(y_test, test_pred)

print(f"Training Accuracy: {train_acc:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Gap: {train_acc - test_acc:.4f}")

if train_acc - test_acc < 0.05:
    print("✅ Small train-test gap - no overfitting!")
else:
    print("⚠️ Large gap - possible overfitting")

# =============================
# 3. CONFUSION MATRIX ANALYSIS
# =============================
print("\n📊 CONFUSION MATRIX:")
print("-"*40)

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, test_pred)
print("Actual\\Predicted | Negative | Positive")
print("-" * 35)
print(f"Actual Negative  | {cm[0,0]:6d}   | {cm[0,1]:6d}")
print(f"Actual Positive  | {cm[1,0]:6d}   | {cm[1,1]:6d}")

# Calculate per-class accuracy
neg_acc = cm[0,0] / (cm[0,0] + cm[0,1])
pos_acc = cm[1,1] / (cm[1,0] + cm[1,1])

print(f"\nNegative Class Accuracy: {neg_acc:.2%}")
print(f"Positive Class Accuracy: {pos_acc:.2%}")

# =============================
# 4. FEATURE IMPORTANCE (Prove it's learning real patterns)
# =============================
print("\n📊 TOP 10 MOST IMPORTANT FEATURES:")
print("-"*40)

if hasattr(model, 'feature_importances_'):
    importances = model.feature_importances_
    feature_names = X.columns
    indices = np.argsort(importances)[::-1][:10]
    
    for i, idx in enumerate(indices):
        print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
    
    # Plot
    plt.figure(figsize=(10,6))
    plt.title("Feature Importances")
    plt.bar(range(10), importances[indices])
    plt.xticks(range(10), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    print("\n✅ Feature importance plot saved as 'feature_importance.png'")

print("\n" + "="*50)
print("✅ VALIDATION COMPLETE")
print("="*50)