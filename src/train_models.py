import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# =============================
# LOAD DATA
# =============================
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "waterQuality1.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
os.makedirs(MODELS_DIR, exist_ok=True)
print("📊 Loading dataset...")
df = pd.read_csv(DATA_PATH)

# Replace '#NUM!' error values with NaN
df = df.replace('#NUM!', np.nan)

# Convert all columns except 'is_safe' to numeric
for col in df.columns:
    if col != 'is_safe':
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Safety thresholds for feature engineering
safety_thresholds = {
    'aluminium': 2.8, 'ammonia': 32.5, 'arsenic': 0.01, 'barium': 2,
    'cadmium': 0.005, 'chloramine': 4, 'chromium': 0.1, 'copper': 1.3,
    'flouride': 1.5, 'bacteria': 0, 'viruses': 0, 'lead': 0.015,
    'nitrates': 10, 'nitrites': 1, 'mercury': 0.002, 'perchlorate': 56,
    'radium': 5, 'selenium': 0.5, 'silver': 0.1, 'uranium': 0.3
}

print("\n🔧 Creating advanced features...")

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

# Prepare features and target
X = df.drop('is_safe', axis=1)
y = df['is_safe']

# Convert target to numeric and remove NaN rows
y = pd.to_numeric(y, errors='coerce')
valid_idx = y.notna()
X = X[valid_idx]
y = y[valid_idx]

print(f"Dataset shape: {X.shape}")
print(f"Class distribution:\n{y.value_counts()}")
print(f"Missing values: {X.isnull().sum().sum()}")

# =============================
# IMPUTATION
# =============================
print("\n🔄 Applying imputation...")
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

# =============================
# SCALING
# =============================
print("📏 Applying scaling...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# =============================
# TRAIN TEST SPLIT
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# =============================
# MODELS
# =============================
print("\n" + "="*60)
print("TRAINING 6 MODELS")
print("="*60)

models = {
    "Random_Forest": RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=15,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    ),
    
    "CatBoost": CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=8,
        random_state=42,
        verbose=0
    ),

    "SVM": SVC(
        C=10,
        kernel='rbf',
        probability=True,
        random_state=42
    ),

    "Decision_Tree": DecisionTreeClassifier(
        max_depth=15,
        min_samples_split=10,
        random_state=42
    )
}

results = []

for name, model in models.items():
    print(f"\n📌 Training {name}...")
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    print(f"  ✓ Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  ✓ F1: {f1:.4f}")
    
    results.append({
        'Model': name.replace('_', ' '),
        'Accuracy': accuracy,
        'F1 Score': f1,
        'Precision': precision,
        'Recall': recall,
        'AUC-ROC': auc
    })
    
    joblib.dump(model, os.path.join(MODELS_DIR, f"{name}.pkl"))
    print(f"  ✅ Saved {name}.pkl")

# =============================
# RESULTS
# =============================
print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('Accuracy', ascending=False)

display_df = results_df.copy()
for col in ['Accuracy', 'F1 Score', 'Precision', 'Recall', 'AUC-ROC']:
    display_df[col] = display_df[col].apply(lambda x: f"{x:.2%}")

print("\n", display_df.to_string(index=False))

best_model = results_df.iloc[0]
best_acc = best_model['Accuracy']
print(f"\n🏆 BEST MODEL: {best_model['Model']} with {best_acc:.2%} accuracy")

# =============================
# CREATE ENSEMBLE
# =============================
if len(results_df) >= 2:
    top2_models = results_df.iloc[:2]['Model'].tolist()
    print(f"\n🤝 Creating ensemble of top 2: {top2_models}")
    
    from sklearn.ensemble import VotingClassifier
    
    ensemble_dict = {name.replace(' ', '_'): models[name.replace(' ', '_')] 
                     for name in top2_models}
    
    estimators = [(name, ensemble_dict[name]) for name in ensemble_dict]
    ensemble = VotingClassifier(estimators=estimators, voting='soft')
    ensemble.fit(X_train, y_train)
    
    y_pred_ens = ensemble.predict(X_test)
    acc_ens = accuracy_score(y_test, y_pred_ens)
    
    print(f"  Ensemble Accuracy: {acc_ens:.4f} ({acc_ens*100:.2f}%)")
    
    if acc_ens > best_acc:
        print(f"  ✅ Ensemble beats individual models!")
        joblib.dump(ensemble, os.path.join(MODELS_DIR, "Ensemble_Top2.pkl"))

# =============================
# SAVE PREPROCESSING TOOLS
# =============================
print("\n💾 Saving preprocessing objects...")
joblib.dump(imputer, os.path.join(MODELS_DIR, "imputer.pkl"))
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
joblib.dump((X_test, y_test), os.path.join(MODELS_DIR, "test_data.pkl"))
joblib.dump(safety_thresholds, os.path.join(MODELS_DIR, "safety_thresholds.pkl"))

results_df.to_csv(os.path.join(DATASET_DIR, "model_results.csv"), index=False)

print("\n" + "="*60)
print("✅ TRAINING COMPLETE")
print("="*60)