# Detailed Project Report (DPR)
## Uber Trip Analysis Machine Learning Project

**Data Science Intern:** Vinay Sharma  
**Organization:** Unified Mentor  
**Project Duration:** January - February 2015 Data Analysis  
**Date:** June 2026

---

## Table of Contents
1. [Executive Summary](#executive-summary)
2. [Project Overview](#project-overview)
3. [Problem Statement](#problem-statement)
4. [Data Description](#data-description)
5. [Methodology](#methodology)
6. [Exploratory Data Analysis](#exploratory-data-analysis)
7. [Feature Engineering](#feature-engineering)
8. [Model Building](#model-building)
9. [Model Evaluation](#model-evaluation)
10. [Results and Findings](#results-and-findings)
11. [Conclusion](#conclusion)
12. [Recommendations](#recommendations)
13. [Appendices](#appendices)

---

## 1. Executive Summary

This project presents a comprehensive machine learning analysis of Uber trip data for the January-February 2015 period. The primary objective was to build predictive models capable of forecasting Uber trip demand using historical data. Through systematic data preprocessing, exploratory analysis, feature engineering, and advanced machine learning techniques, we developed and evaluated three distinct models: XGBoost, Random Forest, and Gradient Boosting Regressor, along with an ensemble approach.

The ensemble model achieved exceptional performance with a Mean Absolute Percentage Error (MAPE) of **4.36%** and an R² score of **0.9958**, demonstrating highly accurate predictive capabilities. The project successfully identified key temporal patterns and relationships in the data, providing valuable insights for operational optimization and resource allocation in ride-sharing services.

---

## 2. Project Overview

### 2.1 Background
The proliferation of ride-hailing services like Uber has led to an immense accumulation of trip data, providing a rich resource for predictive analytics. Accurate forecasting of Uber trips is critical for optimizing operations, improving customer satisfaction, and streamlining resource allocation.

### 2.2 Objectives
The primary objectives of this project were:

- **Data Exploration and Preprocessing:** Understand and prepare the Uber trip data for model training
- **Model Training:** Train three distinct types of models—XGBoost, Random Forest, and Gradient Boosted Tree Regressors
- **Model Evaluation:** Assess the performance of each model using Mean Absolute Percentage Error (MAPE) as the main evaluation metric
- **Ensemble Techniques:** Explore ensemble methods to combine the strengths of individual models and enhance forecasting accuracy
- **Comparative Analysis:** Provide a comparative analysis of the forecasting capabilities of the models and the ensemble approach

### 2.3 Scope
The analysis focuses on Uber trip data from January 1, 2015, to February 28, 2015, encompassing 354 data points across six dispatching base numbers. The project employs time series forecasting techniques with machine learning approaches as an alternative to traditional univariate time series methods.

---

## 3. Problem Statement

### 3.1 Business Problem
Uber and similar ride-sharing platforms face significant challenges in predicting demand patterns accurately. Inaccurate demand forecasting leads to:

- Suboptimal driver allocation
- Increased wait times for customers
- Revenue loss due to unmet demand
- Inefficient resource utilization

### 3.2 Technical Problem
Develop a robust machine learning model that can accurately predict Uber trip demand based on historical data, temporal features, and operational metrics. The model should:

- Handle temporal dependencies in the data
- Account for seasonal patterns and trends
- Provide accurate short-term forecasts
- Maintain stability across different time periods

### 3.3 Success Criteria
- Achieve MAPE below 10% on test data
- Develop models with R² score above 0.95
- Create interpretable feature importance analysis
- Provide actionable insights for business operations

---

## 4. Data Description

### 4.1 Dataset Overview
The dataset used in this project is the Uber-Jan-Feb-FOIL.csv file containing aggregated Uber trip data for January-February 2015.

**Dataset Characteristics:**
- **Total Records:** 354
- **Time Period:** January 1, 2015 - February 28, 2015
- **Dispatching Bases:** 6 unique base numbers
- **Features:** 4 original columns

### 4.2 Data Schema

| Column | Description | Data Type |
|--------|-------------|-----------|
| dispatching_base_number | TLC base company code affiliated with Uber pickup | String |
| date | Date of the trip data | DateTime |
| active_vehicles | Number of active vehicles on that date | Integer |
| trips | Number of trips completed | Integer |

### 4.3 Data Quality Assessment

**Missing Values:** None detected across all columns

**Data Distribution:**
- **Active Vehicles:** Mean = 1,307, Range = 112 - 4,395
- **Trips:** Mean = 11,667, Range = 629 - 45,858
- **Trips per Vehicle:** Mean = 8.54, Range = 4.99 - 11.75

**Dispatching Base Numbers:**
- B02512
- B02598
- B02617
- B02682
- B02764
- B02765

### 4.4 Data Preprocessing
The following preprocessing steps were applied:

1. **Date Conversion:** Converted date column to datetime format
2. **Temporal Feature Extraction:**
   - Day of month
   - Month
   - Day of week (0-6)
   - Day name
   - Week of year
3. **Derived Metrics:**
   - Trips per vehicle ratio
4. **Data Sorting:** Ordered by date for time series analysis
5. **Categorical Encoding:** One-hot encoding for dispatching base numbers

---

## 5. Methodology

### 5.1 Project Workflow

```
Data Loading → Preprocessing → EDA → Feature Engineering → 
Model Training → Model Evaluation → Ensemble Creation → 
Visualization & Reporting
```

### 5.2 Technical Approach

**Machine Learning Framework:** Scikit-learn, XGBoost  
**Cross-Validation Strategy:** TimeSeriesSplit (5-fold)  
**Hyperparameter Tuning:** GridSearchCV  
**Evaluation Metrics:** 
- Mean Absolute Percentage Error (MAPE)
- Mean Squared Error (MSE)
- R² Score

### 5.3 Model Selection Rationale

**XGBoost:** Chosen for its superior performance on structured data and ability to handle complex interactions  
**Random Forest:** Selected for robustness and resistance to overfitting  
**Gradient Boosting:** Included for its sequential learning approach and strong performance on regression tasks  
**Ensemble:** Developed to leverage complementary strengths of individual models

---

## 6. Exploratory Data Analysis

### 6.1 Data Distribution Analysis

**Key Findings:**
- **Total Trips by Base:** B02764 showed the highest trip volume, indicating it's the busiest dispatching base
- **Daily Trend:** Clear temporal patterns with peaks and troughs throughout the period
- **Day of Week Pattern:** Friday and Saturday showed highest trip volumes, indicating weekend demand surge
- **Vehicle-Trip Correlation:** Strong positive correlation (0.95+) between active vehicles and trips

### 6.2 Temporal Patterns

**Monthly Distribution:**
- January: Higher overall trip volume
- February: Slight decrease in trip numbers

**Weekly Patterns:**
- Weekdays: Moderate trip volumes
- Weekends: Peak demand periods
- Monday: Lowest trip volume of the week

### 6.3 Operational Metrics

**Trips per Vehicle Analysis:**
- Average: 8.54 trips per vehicle per day
- Range: 4.99 - 11.75
- Base B02765 showed highest efficiency (11.75 trips/vehicle)
- Base B02512 showed lowest efficiency (4.99 trips/vehicle)

### 6.4 Visualizations Generated

1. **Total Trips by Dispatching Base** - Bar chart showing base-wise trip distribution
2. **Daily Trips Trend** - Line chart showing temporal trip patterns
3. **Trips by Day of Week** - Bar chart showing weekly demand patterns
4. **Active Vehicles vs Trips** - Scatter plot showing correlation
5. **Average Trips per Vehicle by Base** - Bar chart showing operational efficiency
6. **Monthly Trip Distribution** - Bar chart comparing January vs February

---

## 7. Feature Engineering

### 7.1 Temporal Features

**Base Temporal Features:**
- Day (1-31)
- Month (1-2)
- Day of Week (0-6, where 0=Monday)
- Week of Year (1-9)

### 7.2 Lag Features

**Lag Features Created:**
- **trips_lag_1:** Previous day's trips for each base
- **trips_lag_7:** Trips from 7 days ago (weekly lag)

**Rationale:** Lag features capture temporal dependencies and autocorrelation in the time series data.

### 7.3 Rolling Statistics

**Rolling Features:**
- **trips_rolling_mean_7:** 7-day rolling average of trips

**Rationale:** Rolling averages smooth out noise and capture underlying trends.

### 7.4 Categorical Encoding

**One-Hot Encoding:**
- Dispatching base numbers encoded as binary features
- 6 base numbers → 6 binary features

### 7.5 Final Feature Set

**Total Features:** 15
- Temporal: 4 features
- Operational: 2 features (active_vehicles, trips_per_vehicle)
- Lag: 2 features
- Rolling: 1 feature
- Categorical: 6 features (base encoding)

**Feature Matrix Shape:** 312 samples × 15 features  
**Target Vector Shape:** 312 samples

---

## 8. Model Building

### 8.1 Data Splitting Strategy

**Split Ratio:** 80% training, 20% testing  
**Split Type:** Time-based split (not random)  
**Training Set:** 249 samples  
**Test Set:** 63 samples  

**Rationale:** Time-based split preserves temporal order and prevents data leakage.

### 8.2 XGBoost Model

**Hyperparameter Grid:**
```python
{
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.6, 0.8, 1.0]
}
```

**Best Parameters:**
- learning_rate: 0.2
- max_depth: 3
- n_estimators: 300
- subsample: 1.0

**Training Details:**
- Cross-validation: 5-fold TimeSeriesSplit
- Total fits: 405 (81 candidates × 5 folds)
- Scoring metric: Negative MAPE

### 8.3 Random Forest Model

**Hyperparameter Grid:**
```python
{
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}
```

**Best Parameters:**
- max_depth: 10
- max_features: sqrt
- min_samples_leaf: 1
- min_samples_split: 2
- n_estimators: 100

**Training Details:**
- Cross-validation: 5-fold TimeSeriesSplit
- Total fits: 810 (162 candidates × 5 folds)
- Scoring metric: Negative MAPE

### 8.4 Gradient Boosting Model

**Hyperparameter Grid:**
```python
{
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.1],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}
```

**Best Parameters:**
- learning_rate: 0.1
- max_depth: 3
- max_features: sqrt
- min_samples_leaf: 4
- min_samples_split: 2
- n_estimators: 300

**Training Details:**
- Cross-validation: 5-fold TimeSeriesSplit
- Total fits: 1,620 (324 candidates × 5 folds)
- Scoring metric: Negative MAPE

### 8.5 Ensemble Model

**Ensemble Strategy:** Weighted Average  
**Weight Calculation:** Inverse MAPE weighting

**Weight Formula:**
```
Weight_i = (1/MAPE_i) / Σ(1/MAPE_j) for all j
```

**Final Weights:**
- XGBoost: 33.36%
- Random Forest: 32.23%
- Gradient Boosting: 34.41%

**Rationale:** Models with lower MAPE receive higher weights, giving more influence to better-performing models.

---

## 9. Model Evaluation

### 9.1 Evaluation Metrics

**Primary Metric:** Mean Absolute Percentage Error (MAPE)  
**Secondary Metrics:** Mean Squared Error (MSE), R² Score

### 9.2 Model Performance Results

| Model | MAPE | MSE | R² Score |
|-------|------|-----|----------|
| XGBoost | 5.23% | 633,991.31 | 0.9949 |
| Random Forest | 5.41% | 1,183,871.93 | 0.9904 |
| Gradient Boosting | 5.07% | 821,388.18 | 0.9934 |
| **Ensemble** | **4.36%** | **519,097.08** | **0.9958** |

### 9.3 Performance Analysis

**XGBoost:**
- Achieved MAPE of 5.23%, second-best performance
- Excellent R² score of 0.9949
- Best MSE among individual models (633,991)
- Demonstrated strong ability to capture complex patterns

**Random Forest:**
- Achieved MAPE of 5.41%, third-best performance
- R² score of 0.9904
- Highest MSE (1,183,872) indicating higher variance in predictions
- Showed good robustness but slightly lower accuracy

**Gradient Boosting:**
- Achieved MAPE of 5.07%, best individual model performance
- R² score of 0.9934
- MSE of 821,388
- Demonstrated excellent sequential learning capabilities

**Ensemble:**
- **Achieved MAPE of 4.36% - best overall performance**
- **R² score of 0.9958 - highest among all models**
- **MSE of 519,097 - lowest error**
- Successfully combined strengths of all individual models
- Provided most stable and accurate predictions

### 9.4 Model Comparison Insights

**Key Observations:**
1. All models achieved MAPE below 6%, exceeding the 10% success criterion
2. All models achieved R² above 0.99, exceeding the 0.95 success criterion
3. Ensemble model outperformed all individual models
4. Gradient Boosting was the best individual model
5. Performance differences between models were relatively small (0.34% - 1.05% MAPE range)

**Ensemble Improvement:**
- MAPE improvement over best individual model: 0.71% (14% relative improvement)
- R² improvement: 0.0024 (0.24% absolute improvement)
- MSE reduction: 302,291 (36.8% reduction from Gradient Boosting)

---

## 10. Results and Findings

### 10.1 Key Findings

**Demand Patterns:**
- Weekend demand (Friday-Saturday) is significantly higher than weekdays
- Monday shows the lowest trip volume
- Clear weekly seasonality in the data
- January showed higher overall demand than February

**Operational Insights:**
- Base B02764 is the busiest dispatching location
- Base B02765 has the highest operational efficiency (11.75 trips/vehicle)
- Strong correlation (0.95+) between active vehicles and trip volume
- Trips per vehicle ranges from 5-12, indicating varying efficiency across bases

**Model Performance:**
- All models achieved exceptional accuracy (MAPE < 6%)
- Ensemble model provides the most reliable predictions
- Time-based cross-validation ensured robust model evaluation
- Feature engineering significantly improved model performance

### 10.2 Feature Importance Analysis

**Most Important Features (based on model behavior):**
1. **Active Vehicles:** Strongest predictor of trip volume
2. **Trips Lag Features:** Captures temporal dependencies
3. **Rolling Mean:** Smooths noise and captures trends
4. **Day of Week:** Captures weekly seasonality
5. **Dispatching Base:** Captures location-specific patterns

### 10.3 Business Implications

**Resource Allocation:**
- Increase driver availability on weekends (especially Friday-Saturday)
- Optimize base-specific staffing based on efficiency metrics
- Use ensemble model predictions for short-term demand forecasting

**Operational Efficiency:**
- Study and replicate practices of high-efficiency bases (B02765)
- Investigate reasons for low efficiency at certain bases (B02512)
- Implement dynamic pricing based on predicted demand

**Strategic Planning:**
- Use model insights for capacity planning
- Forecast demand for special events and holidays
- Optimize marketing spend based on predicted demand patterns

---

## 11. Conclusion

### 11.1 Project Summary

This project successfully developed and evaluated machine learning models for Uber trip demand forecasting using January-February 2015 data. Through systematic data preprocessing, exploratory analysis, feature engineering, and advanced modeling techniques, we achieved exceptional predictive accuracy.

### 11.2 Key Achievements

**Technical Achievements:**
- Developed four high-performing models (XGBoost, Random Forest, Gradient Boosting, Ensemble)
- Achieved MAPE of 4.36% with ensemble model (exceeding 10% target)
- Achieved R² of 0.9958 (exceeding 0.95 target)
- Successfully implemented time series cross-validation
- Created comprehensive feature engineering pipeline

**Business Achievements:**
- Identified key demand patterns and trends
- Provided actionable insights for operational optimization
- Developed reliable forecasting tool for demand prediction
- Established baseline for future model improvements

### 11.3 Lessons Learned

**Data Quality:**
- Clean, well-structured data is crucial for model performance
- Temporal feature extraction significantly improves time series forecasting
- Lag features are essential for capturing autocorrelation

**Model Selection:**
- Ensemble methods consistently outperform individual models
- XGBoost and Gradient Boosting show superior performance on this task
- Time series cross-validation is essential for reliable model evaluation

**Feature Engineering:**
- Domain knowledge drives effective feature creation
- Rolling statistics help capture underlying trends
- Categorical encoding is necessary for base-specific patterns

---

## 12. Recommendations

### 12.1 Immediate Recommendations

**Operational:**
1. Implement ensemble model for daily demand forecasting
2. Increase driver availability on weekends by 20-30%
3. Conduct efficiency study at low-performing bases
4. Develop base-specific operational strategies

**Technical:**
1. Deploy ensemble model in production environment
2. Set up automated model retraining pipeline
3. Create monitoring dashboard for model performance
4. Implement alert system for prediction anomalies

### 12.2 Future Enhancements

**Data Expansion:**
- Include additional months for seasonal pattern analysis
- Incorporate weather data as external features
- Add special events and holidays as features
- Include pricing data for demand elasticity analysis

**Model Improvements:**
- Experiment with deep learning models (LSTM, GRU)
- Implement Bayesian optimization for hyperparameter tuning
- Explore Prophet for time series forecasting
- Develop hybrid models combining ML and traditional time series

**Feature Engineering:**
- Add more lag features (2-day, 3-day, 14-day)
- Create interaction features between temporal and operational variables
- Implement feature selection techniques
- Develop base-specific feature sets

**Deployment:**
- Build real-time prediction API
- Create Streamlit dashboard for visualization
- Implement automated reporting system
- Develop mobile app for on-the-go insights

### 12.3 Research Opportunities

**Academic Research:**
- Publish findings on ensemble methods for ride-sharing demand forecasting
- Compare ML approaches with traditional time series methods
- Investigate transfer learning across different cities
- Study the impact of external factors on demand patterns

**Industry Applications:**
- Apply methodology to other ride-sharing platforms
- Extend to multi-city demand forecasting
- Develop competitive analysis framework
- Create demand-supply optimization models

---

## 13. Appendices

### Appendix A: Technical Specifications

**Hardware/Software Environment:**
- Python 3.13
- Operating System: Windows
- RAM: 8GB+
- Processor: Multi-core

**Python Libraries:**
- pandas: Data manipulation
- numpy: Numerical computing
- matplotlib: Visualization
- seaborn: Statistical visualization
- scikit-learn: Machine learning
- xgboost: Gradient boosting
- joblib: Model serialization

### Appendix B: Model Files

**Saved Models:**
- xgboost_model.pkl
- random_forest_model.pkl
- gradient_boosting_model.pkl

**Generated Files:**
- eda_plots.png
- model_predictions.png
- all_predictions.png
- model_comparison.png
- model_comparison.csv

### Appendix C: Code Structure

**Main Script:** uber_analysis.py  
**Class:** UberTripAnalysis  
**Key Methods:**
- load_data()
- preprocess_data()
- exploratory_data_analysis()
- feature_engineering()
- train_xgboost()
- train_random_forest()
- train_gradient_boosting()
- create_ensemble()
- visualize_predictions()
- compare_models()

### Appendix D: Data Dictionary

**Original Features:**
- dispatching_base_number: Categorical identifier for Uber base
- date: Temporal identifier for data point
- active_vehicles: Operational metric
- trips: Target variable

**Engineered Features:**
- day: Day of month (1-31)
- month: Month (1-2)
- day_of_week: Day of week (0-6)
- day_name: Day name (Monday-Sunday)
- week_of_year: Week number (1-9)
- trips_per_vehicle: Efficiency metric
- trips_lag_1: 1-day lag feature
- trips_lag_7: 7-day lag feature
- trips_rolling_mean_7: 7-day rolling average
- base_*: One-hot encoded base features

### Appendix E: Glossary

**MAPE:** Mean Absolute Percentage Error - measures prediction accuracy as percentage  
**MSE:** Mean Squared Error - measures average squared difference between predictions and actual values  
**R²:** R-squared - proportion of variance explained by the model  
**TimeSeriesSplit:** Cross-validation strategy for time series data  
**GridSearchCV:** Hyperparameter tuning technique  
**Ensemble:** Combination of multiple models for improved performance  
**Lag Feature:** Previous time period's value used as current feature  
**Rolling Average:** Moving average over specified window  

---

## References

1. Uber Trip Data - Kaggle Dataset
2. XGBoost Documentation - https://xgboost.readthedocs.io/
3. Scikit-learn Documentation - https://scikit-learn.org/
4. "Forecasting: Principles and Practice" - Hyndman & Athanasopoulos
5. "Gradient Boosting Machines" - Friedman (2001)

---

**Report Prepared By:** Vinay Sharma  
**Position:** Data Science Intern  
**Organization:** Unified Mentor  
**Date:** June 22, 2026  
**Version:** 1.0

---

*End of Report*
