import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

st.set_page_config(
    page_title="Model Performance Dashboard",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    * { font-family: 'Plus Jakarta Sans', sans-serif; }
    .main-header { font-size: 2.5rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 700; }
    .metric-card { background: white; border-radius: 12px; padding: 1.2rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05); border-left: 4px solid #667eea; }
    .metric-value { font-size: 2rem; font-weight: 700; color: #2d3748; }
    .metric-label { font-size: 0.9rem; color: #718096; text-transform: uppercase; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>📊 Model Performance Comparison</h1>", unsafe_allow_html=True)

# Load results from parent directory
import os
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
models_dir = os.path.join(parent_dir, "models")
dataset_dir = os.path.join(parent_dir, "dataset")

try:
    results_csv = os.path.join(dataset_dir, "model_results.csv")
    test_pkl = os.path.join(models_dir, "test_data.pkl")
    
    if not os.path.exists(results_csv):
        st.error(f"❌ model_results.csv not found at {results_csv}")
        st.info("Please run the training pipeline first: python src/train_models.py")
        st.stop()
    
    results_df = pd.read_csv(results_csv)
    
    if os.path.exists(test_pkl):
        X_test, y_test = joblib.load(test_pkl)
    else:
        X_test, y_test = None, None
    
    st.success(f"✅ Loaded {len(results_df)} models")
except Exception as e:
    st.error(f"Error loading files: {str(e)}")
    st.stop()

# Header metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    best_acc = results_df['Accuracy'].max()
    st.metric("Best Accuracy", f"{best_acc:.2%}")
with col2:
    best_f1 = results_df['F1 Score'].max()
    st.metric("Best F1 Score", f"{best_f1:.2%}")
with col3:
    avg_acc = results_df['Accuracy'].mean()
    st.metric("Average Accuracy", f"{avg_acc:.2%}")
with col4:
    best_model = results_df.loc[results_df['Accuracy'].idxmax(), 'Model']
    st.metric("Best Model", best_model)

# Main comparison chart
st.markdown("## 📈 Model Performance")

fig = make_subplots(rows=2, cols=2,
    subplot_titles=("Accuracy Comparison", "F1 Score Comparison",
                   "Accuracy vs F1 Score", "Performance Heatmap"))

# Accuracy bar chart
fig.add_trace(
    go.Bar(x=results_df['Model'], y=results_df['Accuracy'],
           name="Accuracy", marker_color='#3b82f6',
           text=results_df['Accuracy'].apply(lambda x: f'{x:.1%}'),
           textposition='outside'),
    row=1, col=1
)

# F1 bar chart
fig.add_trace(
    go.Bar(x=results_df['Model'], y=results_df['F1 Score'],
           name="F1 Score", marker_color='#10b981',
           text=results_df['F1 Score'].apply(lambda x: f'{x:.1%}'),
           textposition='outside'),
    row=1, col=2
)

# Scatter plot
fig.add_trace(
    go.Scatter(x=results_df['Accuracy'], y=results_df['F1 Score'],
               mode='markers+text', text=results_df['Model'],
               textposition="top center",
               marker=dict(size=15, color=results_df['Accuracy'],
                          colorscale='Viridis', showscale=True)),
    row=2, col=1
)

# Heatmap
corr_matrix = results_df[['Accuracy', 'F1 Score', 'Precision', 'Recall']].corr()
fig.add_trace(
    go.Heatmap(z=corr_matrix.values,
               x=corr_matrix.columns,
               y=corr_matrix.columns,
               colorscale='Blues',
               text=corr_matrix.values.round(2),
               texttemplate='%{text}'),
    row=2, col=2
)

fig.update_layout(
    height=1000, 
    showlegend=True,
    title_text="Model Performance Comparison Dashboard",
    title_x=0.5,
    title_font_size=20,
    margin=dict(l=80, r=50, t=100, b=150),
    hovermode='x unified'
)
fig.update_xaxes(tickangle=-45, tickfont=dict(size=10))
fig.update_yaxes(tickfont=dict(size=10))
st.plotly_chart(fig, use_container_width=True)

# Detailed results table
st.markdown("## 📋 Detailed Results")
display_df = results_df.copy()
for col in ['Accuracy', 'F1 Score', 'Precision', 'Recall', 'AUC-ROC']:
    display_df[col] = display_df[col].apply(lambda x: f"{x:.2%}")
st.dataframe(display_df, use_container_width=True)

# Confusion matrices
st.markdown("## 🔍 Confusion Matrices")
selected_model = st.selectbox("Select model", results_df['Model'].tolist())

try:
    model_name = selected_model.replace(' ', '_')
    model = joblib.load(os.path.join(models_dir, f"{model_name}.pkl"))
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig_cm = go.Figure(data=go.Heatmap(
        z=cm, x=['Predicted Negative', 'Predicted Positive'],
        y=['Actual Negative', 'Actual Positive'],
        colorscale='Blues', text=cm, texttemplate='%{text}', textfont={"size": 16}
    ))
    fig_cm.update_layout(title=f"Confusion Matrix - {selected_model}", height=400)
    st.plotly_chart(fig_cm, use_container_width=True)
except Exception as e:
    st.error(f"Could not load model: {str(e)}")

# Download button
st.markdown("---")
csv = results_df.to_csv(index=False)
st.download_button(
    label="📥 Download Results CSV",
    data=csv,
    file_name="model_comparison_results.csv",
    mime="text/csv"
)