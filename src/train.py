"""
Model Training Module — Member 3
Responsibilities:
  - Train 4 ML models (Linear Regression, Decision Tree, Random Forest, XGBoost-style GBM)
  - K-Fold Cross Validation
  - GridSearchCV hyperparameter tuning
  - Feature importance analysis
  - Learning curve analysis
  - Save best model
DSA Concepts: Sorting (ranking models), Dictionaries (results), Lists (CV scores)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV, learning_curve
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. MODEL DEFINITIONS
# ─────────────────────────────────────────────

def get_models():
    """
    Define all candidate models.
    DSA: Dictionary mapping model names to objects.

    Returns:
        dict of model_name -> sklearn model
    """
    return {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    }


# ─────────────────────────────────────────────
# 2. CROSS VALIDATION
# ─────────────────────────────────────────────

def cross_validate_models(models, X, y, n_splits=5):
    """
    K-Fold cross validation for all models.
    DSA: List (CV scores), Sorting (ranking by R²), Dictionary (results).

    Args:
        models: dict of models
        X: Feature matrix
        y: Target vector
        n_splits: Number of folds

    Returns:
        DataFrame with CV results for all models
    """
    print(f"\n--- {n_splits}-Fold Cross Validation ---")
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    cv_results = []

    for name, model in models.items():
        # CV on multiple metrics
        r2_scores  = cross_val_score(model, X, y, cv=kfold, scoring='r2')
        mae_scores = -cross_val_score(model, X, y, cv=kfold, scoring='neg_mean_absolute_error')
        rmse_scores= np.sqrt(-cross_val_score(model, X, y, cv=kfold, scoring='neg_mean_squared_error'))

        cv_results.append({
            'Model': name,
            'CV R² Mean': round(r2_scores.mean(), 4),
            'CV R² Std': round(r2_scores.std(), 4),
            'CV MAE Mean': round(mae_scores.mean(), 3),
            'CV MAE Std': round(mae_scores.std(), 3),
            'CV RMSE Mean': round(rmse_scores.mean(), 3),
            'CV RMSE Std': round(rmse_scores.std(), 3),
        })
        print(f"  {name:<25} R²={r2_scores.mean():.4f} ± {r2_scores.std():.4f}  "
              f"MAE={mae_scores.mean():.3f} ± {mae_scores.std():.3f}")

    # DSA: Sorting results by CV R²
    cv_df = pd.DataFrame(cv_results).sort_values('CV R² Mean', ascending=False)
    return cv_df


# ─────────────────────────────────────────────
# 3. HYPERPARAMETER TUNING
# ─────────────────────────────────────────────

def tune_random_forest(X_train, y_train):
    """
    GridSearchCV hyperparameter tuning for Random Forest.

    Args:
        X_train, y_train: Training data

    Returns:
        Best tuned Random Forest model
    """
    print("\n--- Hyperparameter Tuning (Random Forest — GridSearchCV) ---")

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
    }

    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        rf, param_grid,
        cv=3, scoring='r2',
        n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)

    print(f"  Best params: {grid_search.best_params_}")
    print(f"  Best CV R²: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


def tune_gradient_boosting(X_train, y_train):
    """
    GridSearchCV tuning for Gradient Boosting.

    Returns:
        Best tuned GBM model
    """
    print("\n--- Hyperparameter Tuning (Gradient Boosting — GridSearchCV) ---")

    param_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5],
    }

    gbm = GradientBoostingRegressor(random_state=42)
    grid_search = GridSearchCV(
        gbm, param_grid,
        cv=3, scoring='r2',
        n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)

    print(f"  Best params: {grid_search.best_params_}")
    print(f"  Best CV R²: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


# ─────────────────────────────────────────────
# 4. LEARNING CURVE
# ─────────────────────────────────────────────

def plot_learning_curves(model, X, y, model_name="Model", save_plots=True, plot_dir='./plots'):
    """
    Generate learning curve for the best model.

    Args:
        model: Trained model
        X, y: Full dataset
        model_name: Display name
    """
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)

    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y,
        cv=5, scoring='r2',
        train_sizes=np.linspace(0.1, 1.0, 10),
        n_jobs=-1
    )

    train_mean = train_scores.mean(axis=1)
    train_std  = train_scores.std(axis=1)
    val_mean   = val_scores.mean(axis=1)
    val_std    = val_scores.std(axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, 'o-', color='steelblue', label='Training R²')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color='steelblue')
    plt.plot(train_sizes, val_mean, 'o-', color='tomato', label='Validation R²')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color='tomato')
    plt.title(f'Learning Curve — {model_name}')
    plt.xlabel('Training Set Size')
    plt.ylabel('R² Score')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_plots:
        path = os.path.join(plot_dir, 'learning_curve.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Learning curve saved: {path}")
    plt.close()


# ─────────────────────────────────────────────
# 5. FEATURE IMPORTANCE
# ─────────────────────────────────────────────

def plot_feature_importance(model, feature_names, save_plots=True, plot_dir='./plots'):
    """
    Plot feature importances from tree-based model.
    DSA: Sorting (ranked feature list).
    """
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)

    importances = model.feature_importances_
    # DSA: Sorting by importance
    sorted_idx = np.argsort(importances)

    plt.figure(figsize=(9, 6))
    colors = ['#e74c3c' if importances[i] == max(importances) else '#3498db' for i in sorted_idx]
    plt.barh([feature_names[i] for i in sorted_idx],
             [importances[i] for i in sorted_idx],
             color=colors, alpha=0.85, edgecolor='white')
    plt.xlabel('Importance Score')
    plt.title('Feature Importance — Best Model (Random Forest / GBM)')
    plt.tight_layout()

    if save_plots:
        path = os.path.join(plot_dir, 'feature_importance.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Feature importance plot saved: {path}")
    plt.close()

    # Print sorted — DSA: Sorting + Dictionary
    importance_dict = dict(zip(feature_names, importances))
    sorted_importance = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
    print("\n📊 Feature Importance (sorted):")
    for feat, imp in sorted_importance.items():
        bar = '█' * int(imp * 40)
        print(f"  {feat:<22} {bar} {imp:.4f}")

    return sorted_importance


# ─────────────────────────────────────────────
# 6. MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────

def train_models(filepath='./data/canteen_data.csv'):
    """
    Complete training pipeline:
    1. Load & preprocess
    2. Feature engineering
    3. Train/test split
    4. Cross validate all models
    5. Tune best 2 models
    6. Final train & save

    Returns:
        dict with all models, metrics, and metadata
    """
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.preprocess import preprocess_data
    from src.features import prepare_features_for_ml

    print("\n" + "═"*55)
    print("  MEMBER 3 — MODEL TRAINING & MACHINE LEARNING")
    print("═"*55)

    # Load & preprocess
    df = preprocess_data(filepath)
    X, y, df_feat = prepare_features_for_ml(df)

    feature_names = list(X.columns)
    print(f"\n✓ Features ({len(feature_names)}): {feature_names}")
    print(f"✓ Dataset: {X.shape[0]} samples")

    # Train / test split 80-20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"✓ Train: {len(X_train)} | Test: {len(X_test)}")

    # ── Step 1: Cross-validate all baseline models ──
    models = get_models()
    cv_results = cross_validate_models(models, X, y, n_splits=5)

    print("\n📊 Cross Validation Ranking:")
    print(cv_results[['Model', 'CV R² Mean', 'CV R² Std', 'CV MAE Mean']].to_string(index=False))

    # ── Step 2: Tune top 2 models ──
    print("\n🔧 Tuning top models...")
    tuned_rf  = tune_random_forest(X_train, y_train)
    tuned_gbm = tune_gradient_boosting(X_train, y_train)

    # ── Step 3: Train all final models on full train set ──
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    dt_model = DecisionTreeRegressor(max_depth=10, random_state=42)
    dt_model.fit(X_train, y_train)

    tuned_rf.fit(X_train, y_train)
    tuned_gbm.fit(X_train, y_train)

    # ── Step 4: Feature importance ──
    plot_feature_importance(tuned_rf, feature_names)

    # ── Step 5: Learning curve for best model ──
    plot_learning_curves(tuned_rf, X, y, model_name="Random Forest (Tuned)")

    # ── Step 6: Save models ──
    os.makedirs('./model', exist_ok=True)
    joblib.dump(lr_model,   './model/linear_regression_model.pkl')
    joblib.dump(dt_model,   './model/decision_tree_model.pkl')
    joblib.dump(tuned_rf,   './model/random_forest_model.pkl')
    joblib.dump(tuned_gbm,  './model/gradient_boosting_model.pkl')
    print("\n✓ All 4 models saved to ./model/")

    return {
        'lr_model':   lr_model,
        'dt_model':   dt_model,
        'rf_model':   tuned_rf,
        'gbm_model':  tuned_gbm,
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'feature_names': feature_names,
        'cv_results': cv_results,
        'df': df_feat
    }


def get_weekly_prediction(rf_model, feature_names):
    """
    Generate weekly average predictions using Random Forest.

    Returns:
        dict of day -> predicted wait time
    """
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    feature_idx = {f: i for i, f in enumerate(feature_names)}
    weekly_predictions = {}

    for day_num, day in enumerate(days):
        sample = np.zeros((1, len(feature_names)))
        sample[0, feature_idx['number_of_people']]  = 15
        sample[0, feature_idx['time_of_day']]        = 2
        sample[0, feature_idx['day_encoded']]         = day_num
        sample[0, feature_idx['number_of_counters']] = 3
        sample[0, feature_idx['order_type']]          = 1
        sample[0, feature_idx['is_rush_hour']]        = 1
        sample[0, feature_idx['is_weekend']]          = 1 if day_num > 4 else 0
        sample[0, feature_idx['people_per_counter']]  = 5.0
        sample[0, feature_idx['service_load']]        = 30
        sample[0, feature_idx['counter_efficiency']]  = 3 / 16
        sample[0, feature_idx['peak_combo']]          = 1 if day_num < 5 else 0

        pred = rf_model.predict(sample)[0]
        weekly_predictions[day] = max(1.0, round(pred, 2))

    return weekly_predictions


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from generate_data import generate_canteen_data
    os.makedirs('./data', exist_ok=True)
    generate_canteen_data().to_csv('./data/canteen_data.csv', index=False)

    results = train_models()

    print("\n" + "═"*40)
    print("WEEKLY LUNCH-TIME PREDICTIONS")
    print("═"*40)
    weekly = get_weekly_prediction(results['rf_model'], results['feature_names'])
    for day, pred in weekly.items():
        print(f"  {day:<12}: {pred:6.1f} min")

    print("\n✓ Training complete")
