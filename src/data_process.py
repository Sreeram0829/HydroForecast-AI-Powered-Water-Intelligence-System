import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import IsolationForest
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')


def process_and_visualize(filepath):
    df = pd.read_csv(filepath)
    
    # Replace '#NUM!' error values with NaN
    df = df.replace('#NUM!', np.nan)
    
    # Convert all columns except 'is_safe' to numeric
    for col in df.columns:
        if col != 'is_safe':
            df[col] = pd.to_numeric(df[col], errors='coerce')

    st.title("🛡️ Data Preprocessing & Analysis")

    # =============================
    # VISUAL DOCUMENTATION
    # =============================

    st.subheader("1. Null Value Analysis")
    fig1, ax1 = plt.subplots(figsize=(10, 4))
    sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap='viridis', ax=ax1)
    
    col1, col2 = st.columns([0.95, 0.05])
    with col1:
        st.pyplot(fig1)
    with col2:
        buffer1 = BytesIO()
        fig1.savefig(buffer1, format='png', bbox_inches='tight', dpi=100)
        buffer1.seek(0)
        st.download_button(
            label="📥",
            data=buffer1,
            file_name="null_values_analysis.png",
            mime="image/png",
            help="Download as PNG"
        )
    plt.close(fig1)

    st.subheader("2. Target Class Distribution")
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    sns.countplot(x='is_safe', data=df, palette='Set2', ax=ax2)
    
    col1, col2 = st.columns([0.95, 0.05])
    with col1:
        st.pyplot(fig2)
    with col2:
        buffer2 = BytesIO()
        fig2.savefig(buffer2, format='png', bbox_inches='tight', dpi=100)
        buffer2.seek(0)
        st.download_button(
            label="📥",
            data=buffer2,
            file_name="target_distribution.png",
            mime="image/png",
            help="Download as PNG"
        )
    plt.close(fig2)

    st.subheader("3. Feature Correlation Matrix")
    fig3, ax3 = plt.subplots(figsize=(14, 12))
    sns.heatmap(df.corr(), annot=False, cmap='coolwarm', ax=ax3)
    
    col1, col2 = st.columns([0.95, 0.05])
    with col1:
        st.pyplot(fig3)
    with col2:
        buffer3 = BytesIO()
        fig3.savefig(buffer3, format='png', bbox_inches='tight', dpi=100)
        buffer3.seek(0)
        st.download_button(
            label="📥",
            data=buffer3,
            file_name="correlation_matrix.png",
            mime="image/png",
            help="Download as PNG"
        )
    plt.close(fig3)

    # =============================
    # ENHANCED FEATURE ENGINEERING with Safety Thresholds
    # =============================

    st.subheader("4. Enhanced Feature Engineering")
    
    # Store original columns count
    original_cols = len(df.columns)
    
    # Safety thresholds from dataset description
    safety_thresholds = {
        'aluminium': 2.8,
        'ammonia': 32.5,
        'arsenic': 0.01,
        'barium': 2,
        'cadmium': 0.005,
        'chloramine': 4,
        'chromium': 0.1,
        'copper': 1.3,
        'flouride': 1.5,
        'bacteria': 0,
        'viruses': 0,
        'lead': 0.015,
        'nitrates': 10,
        'nitrites': 1,
        'mercury': 0.002,
        'perchlorate': 56,
        'radium': 5,
        'selenium': 0.5,
        'silver': 0.1,
        'uranium': 0.3
    }
    
    # 1. Create binary features for each threshold
    st.info("Creating safety threshold features...")
    for chemical, threshold in safety_thresholds.items():
        if chemical in df.columns:
            df[f'{chemical}_exceeds'] = (df[chemical] > threshold).astype(int)
    
    # 2. Count total exceedances
    exceedance_cols = [f'{chem}_exceeds' for chem in safety_thresholds.keys() 
                       if f'{chem}_exceeds' in df.columns]
    if exceedance_cols:
        df['total_exceedances'] = df[exceedance_cols].sum(axis=1)
    
    # 3. Handle outliers
    st.info("Detecting and handling outliers...")
    for col in df.select_dtypes(include=[np.number]).columns:
        if col not in ['is_safe'] and not col.startswith('is_'):
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df[col] = df[col].clip(lower_bound, upper_bound)
    
    # 4. Interaction features for important chemicals
    important_pairs = [
        ('arsenic', 'lead'),
        ('cadmium', 'mercury'),
        ('nitrates', 'nitrites'),
        ('bacteria', 'viruses')
    ]
    
    for pair in important_pairs:
        if pair[0] in df.columns and pair[1] in df.columns:
            df[f'{pair[0]}_{pair[1]}_sum'] = df[pair[0]] + df[pair[1]]
            df[f'{pair[0]}_{pair[1]}_product'] = df[pair[0]] * df[pair[1]]
    
    # 5. Ratio features (normalized by thresholds)
    for chemical, threshold in safety_thresholds.items():
        if chemical in df.columns:
            df[f'{chemical}_ratio'] = df[chemical] / (threshold + 0.001)
            df[f'{chemical}_squared'] = df[chemical] ** 2
            df[f'{chemical}_log'] = np.log1p(df[chemical])
    
    new_features = len(df.columns) - original_cols
    st.success(f"Added {new_features} new features!")
    
    # Show correlation with target
    st.subheader("5. Feature Importance Analysis")
    correlations = df.corr()['is_safe'].abs().sort_values(ascending=False)
    top_features = correlations.head(20)
    
    fig4, ax4 = plt.subplots(figsize=(12, 8))
    top_features[1:].plot(kind='barh', ax=ax4, color='skyblue')
    ax4.set_xlabel('Correlation with is_safe')
    ax4.set_title('Top 20 Features by Correlation with Target')
    
    col1, col2 = st.columns([0.95, 0.05])
    with col1:
        st.pyplot(fig4)
    with col2:
        buffer4 = BytesIO()
        fig4.savefig(buffer4, format='png', bbox_inches='tight', dpi=100)
        buffer4.seek(0)
        st.download_button(
            label="📥",
            data=buffer4,
            file_name="feature_importance.png",
            mime="image/png",
            help="Download as PNG"
        )
    plt.close(fig4)

    # =============================
    # SPLIT FEATURES / TARGET
    # =============================

    X = df.drop('is_safe', axis=1)
    y = df['is_safe']
    
    # Convert target to numeric and remove NaN rows
    y = pd.to_numeric(y, errors='coerce')
    valid_idx = y.notna()
    X = X[valid_idx]
    y = y[valid_idx]

    # =============================
    # SMART IMPUTATION
    # =============================

    st.subheader("6. Handling Missing Values")
    
    missing_before = X.isnull().sum().sum()
    st.info(f"Missing values before: {missing_before}")
    
    imputer = KNNImputer(n_neighbors=7, weights='distance')
    X_imputed = imputer.fit_transform(X)
    
    missing_after = np.isnan(X_imputed).sum()
    st.success(f"Missing values after imputation: {missing_after}")

    # =============================
    # OUTLIER DETECTION
    # =============================
    
    st.subheader("7. Outlier Detection")
    
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    outlier_labels = iso_forest.fit_predict(X_imputed)
    
    outliers_detected = (outlier_labels == -1).sum()
    st.info(f"Potential outliers detected: {outliers_detected} ({outliers_detected/len(y)*100:.1f}%)")

    # =============================
    # SCALING
    # =============================

    st.subheader("8. Feature Scaling")
    
    scaler = PowerTransformer(method='yeo-johnson')
    X_scaled = scaler.fit_transform(X_imputed)
    
    st.success("Applied Yeo-Johnson transformation for normality")

    # =============================
    # FEATURE SELECTION
    # =============================

    st.subheader("9. Feature Selection")
    
    selector = SelectKBest(score_func=mutual_info_classif, k=min(30, X_scaled.shape[1]))
    X_selected = selector.fit_transform(X_scaled, y)
    
    selected_mask = selector.get_support()
    selected_features = X.columns[selected_mask].tolist()
    
    st.info(f"Selected {len(selected_features)} most important features out of {X_scaled.shape[1]}")
    
    if st.checkbox("Show selected features"):
        st.write(selected_features)

    return X_selected, y, selected_features, imputer, scaler, selector


if __name__ == "__main__":
    import os
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base_dir, "dataset", "waterQuality1.csv")
    X, y, features, imputer, scaler, selector = process_and_visualize(path)
    
    print("\n✅ Preprocessing complete!")
    print(f"Final feature matrix shape: {X.shape}")
    print(f"Number of samples: {len(y)}")
    print(f"Number of features: {X.shape[1]}")