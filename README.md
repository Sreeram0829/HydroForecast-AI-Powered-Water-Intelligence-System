🌊 HydroForecast: AI-Powered Water Quality Intelligence System
https://img.shields.io/badge/Python-3.8%252B-blue
https://img.shields.io/badge/Streamlit-1.28%252B-red
https://img.shields.io/badge/CatBoost-1.2%252B-green
https://img.shields.io/badge/Accuracy-97.19%2525-brightgreen

📋 Table of Contents
About The Project
Key Features
Tech Stack
Model Performance
Getting Started
Installation
Usage
Project Structure
Results
Contributing
License
Contact

🎯 About The Project
HydroForecast is a production-ready machine learning system that predicts water potability with 97.19% accuracy. It analyzes 20 chemical parameters in real-time to determine if water is safe for consumption, identifies contamination sources, and provides risk assessments through an intuitive web interface.

GitHub Repository: [(https://github.com/Sreeram0829/HydroForecast-AI-Powered-Water-Intelligence-System)]

✨ Key Features
✅ Real-time Prediction - Get water safety results in under 100ms
✅ 97.19% Accuracy - CatBoost model with 99.30% AUC-ROC
✅ 20 Chemical Parameters - Comprehensive water quality analysis
✅ Contamination Source Detection - Identify industrial, agricultural, or biological sources
✅ Risk Assessment - Actionable recommendations based on risk level
✅ What-If Simulation - Test different scenarios by adjusting parameters
✅ Interactive Dashboard - User-friendly Streamlit interface
✅ Export Reports - Download analysis results for documentation

🛠️ Tech Stack
*Machine Learning & Data Science*
Core Logic: Python 3.10+
Algorithms: CatBoost (Primary), XGBoost, LightGBM, Random Forest
Preprocessing: Scikit-Learn (KNNImputer, PowerTransformer, RobustScaler)
Validation: Stratified K-Fold Cross-Validation
Resampling: SMOTE (via Imbalanced-Learn)

*Frontend & Visualization*
Dashboard Framework: Streamlit (Modern UI with Custom CSS)
Interactive Graphics: Plotly (Gauge charts, Heatmaps, Scatter plots)
Static Analytics: Seaborn & Matplotlib

*Tools & DevOps*
Environment Management: Pip / Virtualenv
Model Persistence: Joblib (Binary serialization)
Version Control: Git / GitHub
Data Handling: Pandas (Vectorized operations), NumPy

*Validation Results:*
5-Fold Cross-Validation: 97.05% (±0.64%)
Train-Test Gap: 2.78% (No overfitting)
Negative Class Accuracy: 99.57%
Positive Class Accuracy: 80.50%


🚀 Getting Started
*Prerequisites*
Python 3.8 or higher
pip package manager
Git (optional)

*Dataset*
The project uses the Water Quality Dataset from Kaggle:
Source: Water Quality Dataset
Samples: ~8,000 water samples
Features: 20 chemical parameters
Target: is_safe (0 = unsafe, 1 = safe)

📦 Installation
1. Clone the Repository
git clone https://github.com/Sreeram0829/HydroForecast-AI-Powered-Water-Intelligence-System.git
cd HydroForecast

2. Create Project Directory
mkdir C:\HydroForecast_AI_Powered_Water_Intelligence_System
cd C:\HydroForecast_AI_Powered_Water_Intelligence_System

3. Download Dataset
Download waterQuality1.csv from Kaggle and place it in the project directory.

4. Install Dependencies
pip install -r requirements.txt

5. Train Models
python train_models.py

6. Launch Applications
# Main Dashboard
streamlit run main_dash.py
# Model Comparison Dashboard
streamlit run comparison_dash.py
# Data Preprocessing Visualization
streamlit run data_process.py


📁 Project Structure (current)
HydroForecast_AI_Powered_Water_Intelligence_System/
│
├── 📄 main_dash.py                   # Main application dashboard (production)
├── 📄 comparison_dash.py             # Model comparison dashboard
├── 📄 train_models.py                # Model training pipeline
├── 📄 data_process.py                # Data preprocessing & visualization
├── 📄 validation.py                  # Model validation script
├── 📄 requirements.txt               # Project dependencies
├── 📄 README.md                      # Project documentation
├── 📄 feature_importance.png         
│
├── 📁 models/                        # Trained models & preprocessing artifacts
│   ├── 📄 CatBoost.pkl
│   ├── 📄 Random_Forest.pkl
│   ├── 📄 XGBoost.pkl
│   ├── 📄 LightGBM.pkl
│   ├── 📄 SVM.pkl
│   ├── 📄 Decision_Tree.pkl
│   ├── 📄 imputer.pkl
│   ├── 📄 scaler.pkl
│   ├── 📄 safety_thresholds.pkl
│   └── 📄 test_data.pkl
│
├── 📁 dataset/                       # Source data and generated outputs
│   ├── 📄 waterQuality1.csv
│   └── 📄 model_results.csv
│
├── 📁 src/                           # Developer scripts / alternate entrypoints
│   ├── 📄 train_models.py
│   ├── 📄 data_process.py
│   ├── 📄 comparison_dash.py
│   └── 📄 validation.py
│
├── README.md


💻 Usage
**Main Dashboard**
streamlit run main_dash.py

Features:
Input 20 chemical parameters
Get real-time safety prediction
View contamination source analysis
Receive risk-based recommendations
Run what-if scenarios

**Screenshots(Main Dashboard)**



**Model Comparison Dashboard**
streamlit run comparison_dash.py

Features:
Compare all 6 models side-by-side
View confusion matrices
Analyze feature importance
Download results as CSV

**Model Performance Section**
Metric,Score,Status
Accuracy       -  97.19% - ✅ High Precision
AUC-ROC        -  99.30% - 🏆 Best-in-Class
F1-Score       -  87.74% - ✅ Balanced
Cross-Val Mean -  97.05% - 🛡️ Robust

**Data Preprocessing**
streamlit run data_process.py

Features:
Visualize missing values
View class distribution
Analyze feature correlations
Export preprocessing charts

📈 Results
Feature Importance (Top 10)
1. bacteria_viruses_toxic_sum: 7.0891
2. aluminium_ratio: 6.1393
3. aluminium: 5.1477
4. perchlorate: 4.8766
5. cadmium_ratio: 4.7183
6. perchlorate_ratio: 3.7509
7. cadmium: 3.6074
8. uranium_ratio: 3.6050
9. ammonia_ratio: 3.4178
10. uranium: 3.3508

**Key Insights**
Biological contaminants (bacteria/viruses) are the strongest predictors
Heavy metals (aluminium, cadmium, uranium) are critical indicators
Chemical ratios often more important than absolute values
97.19% accuracy demonstrates robust predictive power

🤝 Contributing
Contributions are welcome! Please follow these steps:
Fork the repository
Create your feature branch (git checkout -b feature/AmazingFeature)
Commit your changes (git commit -m 'Add some AmazingFeature')
Push to the branch (git push origin feature/AmazingFeature)
Open a Pull Request
Development Guidelines
Follow PEP 8 style guide
Add comments for complex logic
Update documentation for new features
Include tests for new functionality

📄 License
Distributed under the MIT License. See LICENSE file for more information.

📧 Contact
Project Maintainer: Chapala Sriram
Email: ramsr0099@gmail.com
GitHub: Sreeram0829
Project Link: [https://github.com/Sreeram0829/HydroForecast-AI-Powered-Water-Intelligence-System]

🙏 Acknowledgments
Dataset: MsSmartyPants for the water quality dataset
Libraries: Streamlit, CatBoost, Scikit-learn teams



