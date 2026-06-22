# 🚕 Uber Trip Analysis Machine Learning Project

**Data Science Intern:** Vinay Sharma  
**Organization:** Unified Mentor  
**Project Duration:** January-February 2015 Data Analysis  
**Completion Date:** June 2026

---

## 📋 Project Overview

This project presents a comprehensive machine learning analysis of Uber trip data for the January-February 2015 period. The primary objective was to build predictive models capable of forecasting Uber trip demand using historical data through systematic data preprocessing, exploratory analysis, feature engineering, and advanced machine learning techniques.

### 🎯 Key Achievements

- **Ensemble Model MAPE:** 4.36% (Target: < 10%)
- **Ensemble Model R²:** 0.9958 (Target: > 0.95)
- **Models Developed:** 4 (XGBoost, Random Forest, Gradient Boosting, Ensemble)
- **Project Status:** ✅ **COMPLETED SUCCESSFULLY**

---

## 📊 Dataset Information

**Dataset:** Uber-Jan-Feb-FOIL.csv  
**Time Period:** January 1, 2015 - February 28, 2015  
**Total Records:** 354  
**Dispatching Bases:** 6 unique base numbers  

### Data Schema

| Column | Description | Data Type |
|--------|-------------|-----------|
| dispatching_base_number | TLC base company code | String |
| date | Date of the trip data | DateTime |
| active_vehicles | Number of active vehicles | Integer |
| trips | Number of trips completed | Integer |

---

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone or download the project**
   ```bash
   cd "e:/UFO PROJECTS/5 Project"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**
   ```bash
   python -c "import pandas, numpy, sklearn, xgboost, streamlit; print('All dependencies installed successfully')"
   ```

---

## 🚀 Usage

### Running the Analysis Script

Execute the main analysis script to perform data preprocessing, model training, and evaluation:

```bash
python uber_analysis.py
```

**This script will:**
- Load and preprocess the data
- Perform Exploratory Data Analysis (EDA)
- Engineer features for time series prediction
- Train XGBoost, Random Forest, and Gradient Boosting models
- Create an ensemble model
- Generate visualizations and comparison reports
- Save trained models

### Running the Streamlit Dashboard

Launch the interactive dashboard for visualization and insights:

```bash
streamlit run app.py
```

**The dashboard includes:**
- Overview page with key metrics
- Exploratory Data Analysis with interactive charts
- Model Performance comparison
- Prediction visualizations
- Key insights and recommendations

---

## 📁 Project Structure

```
e:/UFO PROJECTS/5 Project/
├── Uber-Jan-Feb-FOIL.csv              # Raw dataset
├── uber_analysis.py                    # Main analysis script
├── app.py                              # Streamlit dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
├── Detailed_Project_Report.md          # Comprehensive DPR
├── model_comparison.csv                # Model performance results
├── xgboost_model.pkl                   # Trained XGBoost model
├── random_forest_model.pkl             # Trained Random Forest model
├── gradient_boosting_model.pkl         # Trained Gradient Boosting model
├── eda_plots.png                       # EDA visualizations
├── model_predictions.png               # Individual model predictions
├── all_predictions.png                 # Combined model predictions
└── model_comparison.png               # Model performance comparison
```

---

## 🤖 Model Performance

| Model | MAPE | MSE | R² Score |
|-------|------|-----|----------|
| XGBoost | 5.23% | 633,991.31 | 0.9949 |
| Random Forest | 5.41% | 1,183,871.93 | 0.9904 |
| Gradient Boosting | 5.07% | 821,388.18 | 0.9934 |
| **Ensemble** | **4.36%** | **519,097.08** | **0.9958** |

### Model Details

**XGBoost**
- Best Parameters: learning_rate=0.2, max_depth=3, n_estimators=300, subsample=1.0
- Cross-validation: 5-fold TimeSeriesSplit
- Total fits: 405

**Random Forest**
- Best Parameters: max_depth=10, max_features=sqrt, min_samples_leaf=1, min_samples_split=2, n_estimators=100
- Cross-validation: 5-fold TimeSeriesSplit
- Total fits: 810

**Gradient Boosting**
- Best Parameters: learning_rate=0.1, max_depth=3, max_features=sqrt, min_samples_leaf=4, min_samples_split=2, n_estimators=300
- Cross-validation: 5-fold TimeSeriesSplit
- Total fits: 1,620

**Ensemble**
- Strategy: Weighted Average
- Weights: XGBoost (33.36%), Random Forest (32.23%), Gradient Boosting (34.41%)
- Weight calculation: Inverse MAPE weighting

---

## 🔍 Key Findings

### Demand Patterns
- **Weekend Surge:** Friday and Saturday show highest trip volumes
- **Monday Low:** Lowest trip volume observed on Mondays
- **Weekly Seasonality:** Clear weekly patterns in demand
- **Monthly Variation:** January showed higher demand than February

### Base Performance
- **Busiest Base:** B02764 has highest trip volume
- **Most Efficient:** B02765 has highest trips/vehicle (11.75)
- **Least Efficient:** B02512 has lowest trips/vehicle (5.0)
- **Strong Correlation:** 0.95+ between vehicles and trips

### Operational Insights
- Average trips per vehicle: 8.54
- Range: 4.99 - 11.75 trips per vehicle
- Strong positive correlation between active vehicles and trips
- Significant variation in efficiency across bases

---

## 💡 Recommendations

### Immediate Actions
1. **Deploy Ensemble Model** in production environment
2. **Increase weekend capacity** by 20-30%
3. **Optimize base-specific staffing** based on efficiency metrics
4. **Study high-efficiency bases** (B02765) for best practices

### Future Enhancements
1. **Data Expansion:** Include more months, weather data, special events
2. **Model Improvements:** Experiment with deep learning (LSTM, GRU)
3. **Feature Engineering:** Add more lag features, interaction features
4. **Deployment:** Build real-time prediction API, mobile app

---

## 📈 Methodology

### Project Workflow
```
Data Loading → Preprocessing → EDA → Feature Engineering → 
Model Training → Model Evaluation → Ensemble Creation → 
Visualization & Reporting
```

### Technical Approach
- **Machine Learning Framework:** Scikit-learn, XGBoost
- **Cross-Validation Strategy:** TimeSeriesSplit (5-fold)
- **Hyperparameter Tuning:** GridSearchCV
- **Evaluation Metrics:** MAPE, MSE, R² Score

### Feature Engineering
- **Temporal Features:** Day, month, day of week, week of year
- **Lag Features:** 1-day and 7-day lags
- **Rolling Statistics:** 7-day rolling average
- **Categorical Encoding:** One-hot encoding for dispatching bases
- **Derived Metrics:** Trips per vehicle ratio

---

## 📚 Documentation

### Detailed Project Report (DPR)
A comprehensive project report is available in `Detailed_Project_Report.md` containing:
- Executive Summary
- Project Overview and Objectives
- Problem Statement
- Data Description and Quality Assessment
- Methodology and Technical Approach
- Exploratory Data Analysis Results
- Feature Engineering Details
- Model Building Process
- Model Evaluation and Comparison
- Results and Findings
- Conclusion and Recommendations
- Appendices with technical specifications

---

## 🔧 Dependencies

### Core Libraries
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0

### Machine Learning
- xgboost >= 2.0.0

### Visualization
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- plotly >= 5.17.0

### Dashboard
- streamlit >= 1.28.0

### Utilities
- joblib >= 1.3.0
- pdfplumber >= 0.10.0
- PyPDF2 >= 3.0.0

---

## 🎓 Learning Outcomes

### Technical Skills
- Time series forecasting with machine learning
- Feature engineering for temporal data
- Hyperparameter tuning with GridSearchCV
- Ensemble model development
- Interactive dashboard creation with Streamlit

### Business Insights
- Demand pattern analysis in ride-sharing
- Operational efficiency optimization
- Resource allocation strategies
- Predictive analytics for business operations

---

## 📞 Contact

**Data Science Intern:** Vinay Sharma  
**Organization:** Unified Mentor  
**Project Completion Date:** June 22, 2026  

---

## 📄 License

This project was completed as part of a data science internship program at Unified Mentor.

---

## 🙏 Acknowledgments

- Unified Mentor for the internship opportunity
- Uber for providing the dataset
- Open-source community for the excellent ML libraries

---

**Project Status:** ✅ **COMPLETED SUCCESSFULLY**

*Last Updated: June 22, 2026*
