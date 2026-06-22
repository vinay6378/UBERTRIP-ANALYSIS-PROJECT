"""
Uber Trip Analysis Machine Learning Project
Data Science Intern: Vinay Sharma
Organization: Unified Mentor

This script performs comprehensive analysis of Uber trip data including:
- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Feature engineering
- Machine Learning model building (XGBoost, Random Forest, Gradient Boosting)
- Ensemble model creation
- Model evaluation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ML libraries
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
import xgboost as xgb

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class UberTripAnalysis:
    def __init__(self, data_path):
        """Initialize the analysis with data path"""
        self.data_path = data_path
        self.df = None
        self.models = {}
        self.predictions = {}
        self.metrics = {}
        
    def load_data(self):
        """Load and preprocess the data"""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        print(f"Data shape: {self.df.shape}")
        print(f"Columns: {self.df.columns.tolist()}")
        return self.df.head()
    
    def preprocess_data(self):
        """Preprocess the data"""
        print("\nPreprocessing data...")
        
        # Convert date to datetime
        self.df['date'] = pd.to_datetime(self.df['date'])
        
        # Extract temporal features
        self.df['day'] = self.df['date'].dt.day
        self.df['month'] = self.df['date'].dt.month
        self.df['day_of_week'] = self.df['date'].dt.dayofweek
        self.df['day_name'] = self.df['date'].dt.day_name()
        self.df['week_of_year'] = self.df['date'].dt.isocalendar().week
        
        # Calculate trips per vehicle
        self.df['trips_per_vehicle'] = self.df['trips'] / self.df['active_vehicles']
        
        # Sort by date
        self.df = self.df.sort_values('date')
        
        print("Preprocessing completed!")
        return self.df.head()
    
    def exploratory_data_analysis(self):
        """Perform comprehensive EDA"""
        print("\nPerforming Exploratory Data Analysis...")
        
        # Basic statistics
        print("\n=== Basic Statistics ===")
        print(self.df.describe())
        
        # Missing values
        print("\n=== Missing Values ===")
        print(self.df.isnull().sum())
        
        # Create visualizations
        self._create_eda_plots()
        
    def _create_eda_plots(self):
        """Create EDA visualizations"""
        fig, axes = plt.subplots(3, 2, figsize=(18, 15))
        
        # 1. Trips by dispatching base
        trips_by_base = self.df.groupby('dispatching_base_number')['trips'].sum().sort_values(ascending=False)
        axes[0, 0].bar(trips_by_base.index, trips_by_base.values, color='steelblue')
        axes[0, 0].set_title('Total Trips by Dispatching Base', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Base Number')
        axes[0, 0].set_ylabel('Total Trips')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Daily trips trend
        daily_trips = self.df.groupby('date')['trips'].sum()
        axes[0, 1].plot(daily_trips.index, daily_trips.values, color='darkorange', linewidth=2)
        axes[0, 1].set_title('Daily Trips Trend', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Total Trips')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Trips by day of week
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        trips_by_day = self.df.groupby('day_name')['trips'].sum().reindex(day_order)
        axes[1, 0].bar(trips_by_day.index, trips_by_day.values, color='forestgreen')
        axes[1, 0].set_title('Trips by Day of Week', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Day of Week')
        axes[1, 0].set_ylabel('Total Trips')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. Active vehicles vs Trips scatter
        axes[1, 1].scatter(self.df['active_vehicles'], self.df['trips'], alpha=0.5, color='purple')
        axes[1, 1].set_title('Active Vehicles vs Trips', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Active Vehicles')
        axes[1, 1].set_ylabel('Trips')
        
        # 5. Trips per vehicle by base
        trips_per_vehicle_base = self.df.groupby('dispatching_base_number')['trips_per_vehicle'].mean()
        axes[2, 0].bar(trips_per_vehicle_base.index, trips_per_vehicle_base.values, color='crimson')
        axes[2, 0].set_title('Average Trips per Vehicle by Base', fontsize=14, fontweight='bold')
        axes[2, 0].set_xlabel('Base Number')
        axes[2, 0].set_ylabel('Trips per Vehicle')
        axes[2, 0].tick_params(axis='x', rotation=45)
        
        # 6. Monthly distribution
        monthly_trips = self.df.groupby('month')['trips'].sum()
        axes[2, 1].bar(monthly_trips.index, monthly_trips.values, color='teal')
        axes[2, 1].set_title('Monthly Trip Distribution', fontsize=14, fontweight='bold')
        axes[2, 1].set_xlabel('Month')
        axes[2, 1].set_ylabel('Total Trips')
        axes[2, 1].set_xticks([1, 2])
        axes[2, 1].set_xticklabels(['January', 'February'])
        
        plt.tight_layout()
        plt.savefig('e:/UFO PROJECTS/5 Project/eda_plots.png', dpi=300, bbox_inches='tight')
        print("EDA plots saved to eda_plots.png")
        plt.close()
    
    def feature_engineering(self):
        """Perform feature engineering for ML models"""
        print("\nPerforming Feature Engineering...")
        
        # Create lag features
        self.df['trips_lag_1'] = self.df.groupby('dispatching_base_number')['trips'].shift(1)
        self.df['trips_lag_7'] = self.df.groupby('dispatching_base_number')['trips'].shift(7)
        
        # Create rolling mean features
        self.df['trips_rolling_mean_7'] = self.df.groupby('dispatching_base_number')['trips'].transform(
            lambda x: x.rolling(window=7, min_periods=1).mean()
        )
        
        # Encode categorical variables
        self.df = pd.get_dummies(self.df, columns=['dispatching_base_number'], prefix='base')
        
        # Select features for modeling
        feature_cols = ['day', 'month', 'day_of_week', 'week_of_year', 'active_vehicles',
                        'trips_per_vehicle', 'trips_lag_1', 'trips_lag_7', 'trips_rolling_mean_7']
        
        # Add base dummy columns
        base_cols = [col for col in self.df.columns if col.startswith('base_')]
        feature_cols.extend(base_cols)
        
        # Drop rows with NaN values (from lag features)
        self.df_model = self.df.dropna(subset=['trips_lag_1', 'trips_lag_7'])
        
        self.X = self.df_model[feature_cols]
        self.y = self.df_model['trips']
        
        print(f"Feature matrix shape: {self.X.shape}")
        print(f"Target vector shape: {self.y.shape}")
        print(f"Features: {feature_cols}")
        
        return self.X, self.y
    
    def split_data(self, test_size=0.2):
        """Split data into train and test sets using time series split"""
        print("\nSplitting data...")
        
        # Use time-based split
        split_idx = int(len(self.df_model) * (1 - test_size))
        
        self.X_train = self.X.iloc[:split_idx]
        self.X_test = self.X.iloc[split_idx:]
        self.y_train = self.y.iloc[:split_idx]
        self.y_test = self.y.iloc[split_idx:]
        
        print(f"Training set size: {len(self.X_train)}")
        print(f"Test set size: {len(self.X_test)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_xgboost(self):
        """Train XGBoost model with hyperparameter tuning"""
        print("\nTraining XGBoost model...")
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.6, 0.8, 1.0]
        }
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        # Create model
        xgb_model = xgb.XGBRegressor(random_state=42)
        
        # Grid search
        grid_search = GridSearchCV(
            estimator=xgb_model,
            param_grid=param_grid,
            cv=tscv,
            scoring='neg_mean_absolute_percentage_error',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        # Best model
        self.models['xgboost'] = grid_search.best_estimator_
        self.predictions['xgboost'] = self.models['xgboost'].predict(self.X_test)
        
        # Calculate metrics
        mape = mean_absolute_percentage_error(self.y_test, self.predictions['xgboost'])
        mse = mean_squared_error(self.y_test, self.predictions['xgboost'])
        r2 = r2_score(self.y_test, self.predictions['xgboost'])
        
        self.metrics['xgboost'] = {
            'MAPE': mape,
            'MSE': mse,
            'R2': r2,
            'best_params': grid_search.best_params_
        }
        
        print(f"XGBoost MAPE: {mape:.2%}")
        print(f"XGBoost MSE: {mse:.2f}")
        print(f"XGBoost R2: {r2:.4f}")
        print(f"Best parameters: {grid_search.best_params_}")
        
        return self.models['xgboost']
    
    def train_random_forest(self):
        """Train Random Forest model with hyperparameter tuning"""
        print("\nTraining Random Forest model...")
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        # Create model
        rf_model = RandomForestRegressor(random_state=42)
        
        # Grid search
        grid_search = GridSearchCV(
            estimator=rf_model,
            param_grid=param_grid,
            cv=tscv,
            scoring='neg_mean_absolute_percentage_error',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        # Best model
        self.models['random_forest'] = grid_search.best_estimator_
        self.predictions['random_forest'] = self.models['random_forest'].predict(self.X_test)
        
        # Calculate metrics
        mape = mean_absolute_percentage_error(self.y_test, self.predictions['random_forest'])
        mse = mean_squared_error(self.y_test, self.predictions['random_forest'])
        r2 = r2_score(self.y_test, self.predictions['random_forest'])
        
        self.metrics['random_forest'] = {
            'MAPE': mape,
            'MSE': mse,
            'R2': r2,
            'best_params': grid_search.best_params_
        }
        
        print(f"Random Forest MAPE: {mape:.2%}")
        print(f"Random Forest MSE: {mse:.2f}")
        print(f"Random Forest R2: {r2:.4f}")
        print(f"Best parameters: {grid_search.best_params_}")
        
        return self.models['random_forest']
    
    def train_gradient_boosting(self):
        """Train Gradient Boosting model with hyperparameter tuning"""
        print("\nTraining Gradient Boosting model...")
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.1],
            'max_depth': [3, 5, 7],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        # Create model
        gb_model = GradientBoostingRegressor(random_state=42)
        
        # Grid search
        grid_search = GridSearchCV(
            estimator=gb_model,
            param_grid=param_grid,
            cv=tscv,
            scoring='neg_mean_absolute_percentage_error',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        # Best model
        self.models['gradient_boosting'] = grid_search.best_estimator_
        self.predictions['gradient_boosting'] = self.models['gradient_boosting'].predict(self.X_test)
        
        # Calculate metrics
        mape = mean_absolute_percentage_error(self.y_test, self.predictions['gradient_boosting'])
        mse = mean_squared_error(self.y_test, self.predictions['gradient_boosting'])
        r2 = r2_score(self.y_test, self.predictions['gradient_boosting'])
        
        self.metrics['gradient_boosting'] = {
            'MAPE': mape,
            'MSE': mse,
            'R2': r2,
            'best_params': grid_search.best_params_
        }
        
        print(f"Gradient Boosting MAPE: {mape:.2%}")
        print(f"Gradient Boosting MSE: {mse:.2f}")
        print(f"Gradient Boosting R2: {r2:.4f}")
        print(f"Best parameters: {grid_search.best_params_}")
        
        return self.models['gradient_boosting']
    
    def create_ensemble(self):
        """Create ensemble model using weighted average"""
        print("\nCreating Ensemble model...")
        
        # Calculate weights based on inverse MAPE
        mape_scores = {
            'xgboost': self.metrics['xgboost']['MAPE'],
            'random_forest': self.metrics['random_forest']['MAPE'],
            'gradient_boosting': self.metrics['gradient_boosting']['MAPE']
        }
        
        # Calculate reciprocal weights
        reciprocal_weights = {k: 1/v for k, v in mape_scores.items()}
        total_weight = sum(reciprocal_weights.values())
        
        # Normalize weights
        weights = {k: v/total_weight for k, v in reciprocal_weights.items()}
        
        print(f"Ensemble weights: {weights}")
        
        # Create ensemble predictions
        self.predictions['ensemble'] = (
            weights['xgboost'] * self.predictions['xgboost'] +
            weights['random_forest'] * self.predictions['random_forest'] +
            weights['gradient_boosting'] * self.predictions['gradient_boosting']
        )
        
        # Calculate metrics
        mape = mean_absolute_percentage_error(self.y_test, self.predictions['ensemble'])
        mse = mean_squared_error(self.y_test, self.predictions['ensemble'])
        r2 = r2_score(self.y_test, self.predictions['ensemble'])
        
        self.metrics['ensemble'] = {
            'MAPE': mape,
            'MSE': mse,
            'R2': r2,
            'weights': weights
        }
        
        print(f"Ensemble MAPE: {mape:.2%}")
        print(f"Ensemble MSE: {mse:.2f}")
        print(f"Ensemble R2: {r2:.4f}")
        
        return self.predictions['ensemble']
    
    def visualize_predictions(self):
        """Visualize predictions from all models"""
        print("\nCreating prediction visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        
        test_dates = self.y_test.index
        
        # Plot 1: XGBoost
        axes[0, 0].plot(test_dates, self.y_test, label='Actual', color='gray', linewidth=2)
        axes[0, 0].plot(test_dates, self.predictions['xgboost'], label='XGBoost Predictions', 
                       color='red', linestyle='--', linewidth=2)
        axes[0, 0].set_title('XGBoost Predictions vs Actual', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Trips')
        axes[0, 0].legend()
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Random Forest
        axes[0, 1].plot(test_dates, self.y_test, label='Actual', color='gray', linewidth=2)
        axes[0, 1].plot(test_dates, self.predictions['random_forest'], label='Random Forest Predictions',
                       color='green', linestyle='--', linewidth=2)
        axes[0, 1].set_title('Random Forest Predictions vs Actual', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Trips')
        axes[0, 1].legend()
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: Gradient Boosting
        axes[1, 0].plot(test_dates, self.y_test, label='Actual', color='gray', linewidth=2)
        axes[1, 0].plot(test_dates, self.predictions['gradient_boosting'], label='Gradient Boosting Predictions',
                       color='orange', linestyle='--', linewidth=2)
        axes[1, 0].set_title('Gradient Boosting Predictions vs Actual', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel('Trips')
        axes[1, 0].legend()
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Plot 4: Ensemble
        axes[1, 1].plot(test_dates, self.y_test, label='Actual', color='gray', linewidth=2)
        axes[1, 1].plot(test_dates, self.predictions['ensemble'], label='Ensemble Predictions',
                       color='purple', linestyle='--', linewidth=2)
        axes[1, 1].set_title('Ensemble Predictions vs Actual', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Date')
        axes[1, 1].set_ylabel('Trips')
        axes[1, 1].legend()
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('e:/UFO PROJECTS/5 Project/model_predictions.png', dpi=300, bbox_inches='tight')
        print("Prediction plots saved to model_predictions.png")
        plt.close()
        
        # Combined plot
        plt.figure(figsize=(18, 8))
        plt.plot(test_dates, self.y_test, label='Actual', color='gray', linewidth=3)
        plt.plot(test_dates, self.predictions['xgboost'], label='XGBoost', 
                color='red', linestyle='--', linewidth=2, alpha=0.7)
        plt.plot(test_dates, self.predictions['random_forest'], label='Random Forest',
                color='green', linestyle='--', linewidth=2, alpha=0.7)
        plt.plot(test_dates, self.predictions['gradient_boosting'], label='Gradient Boosting',
                color='orange', linestyle='--', linewidth=2, alpha=0.7)
        plt.plot(test_dates, self.predictions['ensemble'], label='Ensemble',
                color='purple', linestyle='-', linewidth=3, alpha=0.8)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Trips', fontsize=12)
        plt.title('All Model Predictions vs Actual', fontsize=16, fontweight='bold')
        plt.legend(fontsize=10)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('e:/UFO PROJECTS/5 Project/all_predictions.png', dpi=300, bbox_inches='tight')
        print("Combined prediction plot saved to all_predictions.png")
        plt.close()
    
    def compare_models(self):
        """Compare model performance"""
        print("\n=== Model Performance Comparison ===")
        
        comparison_df = pd.DataFrame({
            'Model': ['XGBoost', 'Random Forest', 'Gradient Boosting', 'Ensemble'],
            'MAPE': [
                self.metrics['xgboost']['MAPE'],
                self.metrics['random_forest']['MAPE'],
                self.metrics['gradient_boosting']['MAPE'],
                self.metrics['ensemble']['MAPE']
            ],
            'MSE': [
                self.metrics['xgboost']['MSE'],
                self.metrics['random_forest']['MSE'],
                self.metrics['gradient_boosting']['MSE'],
                self.metrics['ensemble']['MSE']
            ],
            'R2': [
                self.metrics['xgboost']['R2'],
                self.metrics['random_forest']['R2'],
                self.metrics['gradient_boosting']['R2'],
                self.metrics['ensemble']['R2']
            ]
        })
        
        print(comparison_df.to_string(index=False))
        
        # Save comparison
        comparison_df.to_csv('e:/UFO PROJECTS/5 Project/model_comparison.csv', index=False)
        print("\nModel comparison saved to model_comparison.csv")
        
        # Visualize comparison
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # MAPE comparison
        axes[0].bar(comparison_df['Model'], comparison_df['MAPE'], color=['red', 'green', 'orange', 'purple'])
        axes[0].set_title('MAPE Comparison', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('MAPE')
        axes[0].tick_params(axis='x', rotation=45)
        
        # MSE comparison
        axes[1].bar(comparison_df['Model'], comparison_df['MSE'], color=['red', 'green', 'orange', 'purple'])
        axes[1].set_title('MSE Comparison', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('MSE')
        axes[1].tick_params(axis='x', rotation=45)
        
        # R2 comparison
        axes[2].bar(comparison_df['Model'], comparison_df['R2'], color=['red', 'green', 'orange', 'purple'])
        axes[2].set_title('R2 Score Comparison', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('R2 Score')
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('e:/UFO PROJECTS/5 Project/model_comparison.png', dpi=300, bbox_inches='tight')
        print("Model comparison plot saved to model_comparison.png")
        plt.close()
        
        return comparison_df
    
    def save_models(self):
        """Save trained models"""
        import joblib
        
        print("\nSaving trained models...")
        joblib.dump(self.models['xgboost'], 'e:/UFO PROJECTS/5 Project/xgboost_model.pkl')
        joblib.dump(self.models['random_forest'], 'e:/UFO PROJECTS/5 Project/random_forest_model.pkl')
        joblib.dump(self.models['gradient_boosting'], 'e:/UFO PROJECTS/5 Project/gradient_boosting_model.pkl')
        print("Models saved successfully!")
    
    def run_full_analysis(self):
        """Run complete analysis pipeline"""
        print("="*60)
        print("UBER TRIP ANALYSIS - MACHINE LEARNING PROJECT")
        print("Data Science Intern: Vinay Sharma")
        print("Organization: Unified Mentor")
        print("="*60)
        
        # Load and preprocess data
        self.load_data()
        self.preprocess_data()
        
        # EDA
        self.exploratory_data_analysis()
        
        # Feature engineering
        self.feature_engineering()
        
        # Split data
        self.split_data()
        
        # Train models
        self.train_xgboost()
        self.train_random_forest()
        self.train_gradient_boosting()
        
        # Create ensemble
        self.create_ensemble()
        
        # Visualizations
        self.visualize_predictions()
        
        # Compare models
        comparison = self.compare_models()
        
        # Save models
        self.save_models()
        
        print("\n" + "="*60)
        print("ANYSIS COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        return comparison

if __name__ == "__main__":
    # Run the analysis
    analyzer = UberTripAnalysis('e:/UFO PROJECTS/5 Project/Uber-Jan-Feb-FOIL.csv')
    results = analyzer.run_full_analysis()
