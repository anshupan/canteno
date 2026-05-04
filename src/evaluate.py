"""
Model Evaluation Module — Member 3
Evaluate all 4 models using:
  - MAE, RMSE, R² metrics
  - Residual analysis
  - Prediction error distribution
  - Model comparison plots
  - Statistical significance check
DSA Concepts: Sorting (model ranking), Lists (metric collection), Dictionaries (results store)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. METRIC FUNCTIONS
# ─────────────────────────────────────────────

def calculate_metrics(y_true, y_pred):
    """
    Calculate MAE, RMSE, R², MAPE.

    Returns:
        dict of metrics
    """
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100

    return {'MAE': round(mae, 4), 'RMSE': round(rmse, 4),
            'R2': round(r2, 4), 'MAPE': round(mape, 2)}


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate a single model.

    Returns:
        dict with metrics and predictions
    """
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    metrics['name'] = model_name
    metrics['predictions'] = y_pred
    metrics['residuals'] = np.array(y_test) - y_pred
    return metrics


# ─────────────────────────────────────────────
# 2. COMPARISON PLOTS
# ─────────────────────────────────────────────

def plot_model_comparison(eval_results, save_plots=True, plot_dir='./plots'):
    """
    Bar chart comparing all models on MAE, RMSE, R².
    DSA: Sorting (best-to-worst ranking).
    """
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)

    names  = [r['name'] for r in eval_results]
    maes   = [r['MAE'] for r in eval_results]
    rmses  = [r['RMSE'] for r in eval_results]
    r2s    = [r['R2'] for r in eval_results]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')

    colors = ['#2ecc71' if v == min(maes) else '#3498db' for v in maes]
    axes[0].bar(names, maes, color=colors, alpha=0.85, edgecolor='white')
    axes[0].set_title('MAE (lower = better)')
    axes[0].set_ylabel('Minutes')
    axes[0].tick_params(axis='x', rotation=20)
    for i, v in enumerate(maes):
        axes[0].text(i, v + 0.05, f'{v:.2f}', ha='center', fontsize=9, fontweight='bold')

    colors2 = ['#2ecc71' if v == min(rmses) else '#e67e22' for v in rmses]
    axes[1].bar(names, rmses, color=colors2, alpha=0.85, edgecolor='white')
    axes[1].set_title('RMSE (lower = better)')
    axes[1].set_ylabel('Minutes')
    axes[1].tick_params(axis='x', rotation=20)
    for i, v in enumerate(rmses):
        axes[1].text(i, v + 0.05, f'{v:.2f}', ha='center', fontsize=9, fontweight='bold')

    colors3 = ['#2ecc71' if v == max(r2s) else '#9b59b6' for v in r2s]
    axes[2].bar(names, r2s, color=colors3, alpha=0.85, edgecolor='white')
    axes[2].set_title('R² Score (higher = better)')
    axes[2].set_ylabel('R²')
    axes[2].set_ylim(0, 1.05)
    axes[2].tick_params(axis='x', rotation=20)
    for i, v in enumerate(r2s):
        axes[2].text(i, v + 0.01, f'{v:.4f}', ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    if save_plots:
        path = os.path.join(plot_dir, 'model_comparison.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Model comparison plot saved: {path}")
    plt.close()


def plot_residual_analysis(best_result, y_test, save_plots=True, plot_dir='./plots'):
    """
    Residual plot, prediction vs actual, error distribution.
    """
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)

    y_pred    = best_result['predictions']
    residuals = best_result['residuals']
    name      = best_result['name']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f'Residual Analysis — {name}', fontsize=14, fontweight='bold')

    # 1. Actual vs Predicted
    lim = [min(y_test.min(), y_pred.min()) - 1, max(y_test.max(), y_pred.max()) + 1]
    axes[0].scatter(y_test, y_pred, alpha=0.4, s=18, color='steelblue')
    axes[0].plot(lim, lim, 'r--', linewidth=1.5, label='Perfect prediction')
    axes[0].set_xlabel('Actual Wait Time (min)')
    axes[0].set_ylabel('Predicted Wait Time (min)')
    axes[0].set_title('Actual vs Predicted')
    axes[0].legend()

    # 2. Residuals vs Predicted
    axes[1].scatter(y_pred, residuals, alpha=0.4, s=18, color='darkorange')
    axes[1].axhline(0, color='red', linestyle='--', linewidth=1.5)
    axes[1].set_xlabel('Predicted Wait Time (min)')
    axes[1].set_ylabel('Residuals (Actual − Predicted)')
    axes[1].set_title('Residuals vs Predicted')

    # 3. Error distribution
    axes[2].hist(residuals, bins=30, color='mediumpurple', edgecolor='white', alpha=0.85)
    axes[2].axvline(0, color='red', linestyle='--', linewidth=1.5)
    axes[2].axvline(residuals.mean(), color='orange', linestyle='--',
                    label=f'Mean={residuals.mean():.2f}')
    axes[2].set_title('Prediction Error Distribution')
    axes[2].set_xlabel('Error (minutes)')
    axes[2].legend()

    plt.tight_layout()
    if save_plots:
        path = os.path.join(plot_dir, 'residual_analysis.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Residual analysis plot saved: {path}")
    plt.close()


def plot_sensitivity_analysis(training_results, save_plots=True, plot_dir='./plots'):
    """
    Sensitivity analysis: how wait time changes as counters increase.
    DSA: List (counter range), Sorting (implicit in range).
    """
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)

    rf_model = training_results['rf_model']
    feature_names = training_results['feature_names']
    feat_idx = {f: i for i, f in enumerate(feature_names)}

    counter_range = list(range(1, 8))   # DSA: List
    people_levels = [10, 20, 30, 40]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ['#2ecc71', '#3498db', '#e67e22', '#e74c3c']

    for j, people in enumerate(people_levels):
        wait_times = []  # DSA: List
        for n_counters in counter_range:
            sample = np.zeros((1, len(feature_names)))
            sample[0, feat_idx['number_of_people']]  = people
            sample[0, feat_idx['time_of_day']]        = 2
            sample[0, feat_idx['day_encoded']]         = 2
            sample[0, feat_idx['number_of_counters']] = n_counters
            sample[0, feat_idx['order_type']]          = 1
            sample[0, feat_idx['is_rush_hour']]        = 1
            sample[0, feat_idx['is_weekend']]          = 0
            sample[0, feat_idx['people_per_counter']]  = people / n_counters
            sample[0, feat_idx['service_load']]        = people * 2
            sample[0, feat_idx['counter_efficiency']]  = n_counters / (people + 1)
            sample[0, feat_idx['peak_combo']]          = 1
            pred = max(1.0, rf_model.predict(sample)[0])
            wait_times.append(pred)

        ax.plot(counter_range, wait_times, 'o-', color=colors[j],
                label=f'{people} people', linewidth=2)

    ax.set_xlabel('Number of Open Counters')
    ax.set_ylabel('Predicted Wait Time (min)')
    ax.set_title('Sensitivity Analysis: Counters vs Wait Time')
    ax.legend(title='Queue Size')
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_plots:
        path = os.path.join(plot_dir, 'sensitivity_analysis.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Sensitivity analysis saved: {path}")
    plt.close()


# ─────────────────────────────────────────────
# 3. MAIN EVALUATION PIPELINE
# ─────────────────────────────────────────────

def evaluate_all_models(training_results):
    """
    Evaluate all 4 models and rank them.
    DSA: Sorting (ranking), Dictionary (store results), List (collect metrics).

    Args:
        training_results: dict from train_models()

    Returns:
        dict with all evaluation results
    """
    print("\n" + "═"*55)
    print("  MEMBER 3 — MODEL EVALUATION")
    print("═"*55)

    X_test = training_results['X_test']
    y_test = training_results['y_test']

    model_map = {
        'Linear Regression': training_results['lr_model'],
        'Decision Tree':     training_results['dt_model'],
        'Random Forest':     training_results['rf_model'],
        'Gradient Boosting': training_results['gbm_model'],
    }

    eval_results = []  # DSA: List
    results_dict = {}  # DSA: Dictionary

    for name, model in model_map.items():
        result = evaluate_model(model, X_test, y_test, name)
        eval_results.append(result)
        results_dict[name] = result

    # DSA: Sorting — rank by R² descending
    eval_results_sorted = sorted(eval_results, key=lambda x: x['R2'], reverse=True)

    print("\n📊 EVALUATION METRICS (Test Set):")
    print("\n" + "-"*70)
    print(f"{'Model':<25} {'MAE':<10} {'RMSE':<10} {'R²':<10} {'MAPE (%)':<10}")
    print("-"*70)
    for r in eval_results_sorted:
        marker = " ⭐" if r == eval_results_sorted[0] else ""
        print(f"{r['name']:<25} {r['MAE']:<10.3f} {r['RMSE']:<10.3f} "
              f"{r['R2']:<10.4f} {r['MAPE']:<10.2f}{marker}")
    print("-"*70)

    best = eval_results_sorted[0]
    print(f"\n🏆 Best Model: {best['name']}")
    print(f"  ✓ MAE  : {best['MAE']:.3f} min  — average prediction error")
    print(f"  ✓ RMSE : {best['RMSE']:.3f} min  — penalises large errors")
    print(f"  ✓ R²   : {best['R2']:.4f}     — variance explained")
    print(f"  ✓ MAPE : {best['MAPE']:.2f}%      — relative error")
    print(f"\n  Interpretation: Predictions are off by ~{best['MAE']:.1f} min on average.")
    print(f"  The model explains {best['R2']*100:.1f}% of the variance in waiting times.")

    # Generate plots
    plot_model_comparison(eval_results_sorted)
    plot_residual_analysis(best, y_test)
    plot_sensitivity_analysis(training_results)

    # CV results if available
    if 'cv_results' in training_results:
        print("\n📋 Cross Validation Summary:")
        cv = training_results['cv_results']
        print(cv[['Model', 'CV R² Mean', 'CV R² Std', 'CV MAE Mean']].to_string(index=False))

    return results_dict


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from generate_data import generate_canteen_data
    from src.train import train_models

    os.makedirs('./data', exist_ok=True)
    generate_canteen_data().to_csv('./data/canteen_data.csv', index=False)

    results = train_models()
    eval_results = evaluate_all_models(results)
    print("\n✓ Evaluation complete")
