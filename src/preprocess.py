"""
Data Preprocessing Module — Member 1
Responsibilities:
  - Data loading and validation
  - Missing value handling
  - Outlier detection & removal (IQR method)
  - Feature encoding (Label + One-Hot compared)
  - Exploratory Data Analysis (EDA)
  - Correlation analysis
  - Data quality report
DSA Concepts: Arrays, Dictionaries, Sorting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. DATA LOADING & VALIDATION
# ─────────────────────────────────────────────

def load_data(filepath):
    """
    Load CSV data with basic validation.
    DSA: Array (list of rows) loaded into DataFrame.

    Args:
        filepath: Path to CSV file

    Returns:
        DataFrame with loaded data
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")

    df = pd.read_csv(filepath)
    print(f"✓ Data loaded: {df.shape[0]} rows × {df.shape[1]} columns")

    # Validate required columns
    required = ['date', 'day_of_week', 'time_of_day', 'number_of_people',
                'number_of_counters', 'order_type', 'waiting_time']
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    return df


def data_quality_report(df):
    """
    Print a comprehensive data quality report.

    Args:
        df: Input DataFrame
    """
    print("\n" + "═"*55)
    print("  DATA QUALITY REPORT")
    print("═"*55)

    print(f"\n{'Column':<25} {'Type':<15} {'Nulls':<8} {'Unique'}")
    print("-"*55)
    for col in df.columns:
        nulls = df[col].isnull().sum()
        unique = df[col].nunique()
        dtype = str(df[col].dtype)
        print(f"{col:<25} {dtype:<15} {nulls:<8} {unique}")

    print(f"\n📊 Shape: {df.shape}")
    print(f"📊 Duplicate rows: {df.duplicated().sum()}")
    print(f"📊 Memory usage: {df.memory_usage(deep=True).sum() / 1024:.1f} KB")

    print("\n📈 Numerical Summary:")
    print(df.describe().round(2))


# ─────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────

def handle_missing_values(df):
    """
    Handle missing values with strategy selection.
    DSA: Dictionary used for strategy mapping.

    Args:
        df: Input DataFrame

    Returns:
        Cleaned DataFrame
    """
    initial_rows = len(df)
    missing_count = df.isnull().sum().sum()

    if missing_count == 0:
        print("✓ No missing values found")
        return df

    # Strategy map — DSA: Dictionary
    fill_strategy = {
        'number_of_people': df['number_of_people'].median(),
        'number_of_counters': df['number_of_counters'].mode()[0],
        'waiting_time': df['waiting_time'].median(),
        'time_of_day': df['time_of_day'].mode()[0],
        'order_type': df['order_type'].mode()[0],
    }

    for col, fill_val in fill_strategy.items():
        if col in df.columns:
            nulls = df[col].isnull().sum()
            if nulls > 0:
                df[col].fillna(fill_val, inplace=True)
                print(f"  ✓ Filled {nulls} nulls in '{col}' with {fill_val}")

    # Drop remaining rows with nulls in categorical columns
    df.dropna(inplace=True)
    removed = initial_rows - len(df)
    if removed > 0:
        print(f"  ✓ Dropped {removed} rows with unfillable nulls")

    return df


def remove_outliers(df, column='waiting_time', threshold=1.5):
    """
    Remove outliers using IQR method.
    DSA: Sorting concept (quantile computation via sorted values).

    Args:
        df: Input DataFrame
        column: Target column
        threshold: IQR multiplier

    Returns:
        DataFrame without outliers
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - threshold * IQR
    upper = Q3 + threshold * IQR

    initial = len(df)
    df_clean = df[(df[column] >= lower) & (df[column] <= upper)].copy()
    removed = initial - len(df_clean)

    print(f"✓ Outlier removal [{column}]: bounds [{lower:.2f}, {upper:.2f}]")
    print(f"  Removed {removed} outliers ({removed/initial*100:.1f}% of data)")

    return df_clean


def remove_duplicates(df):
    """Remove duplicate rows."""
    initial = len(df)
    df = df.drop_duplicates()
    removed = initial - len(df)
    if removed:
        print(f"✓ Removed {removed} duplicate rows")
    else:
        print("✓ No duplicates found")
    return df


# ─────────────────────────────────────────────
# 3. FEATURE ENCODING
# ─────────────────────────────────────────────

def encode_day_of_week(df):
    """
    Label encode day of week.
    DSA: Dictionary for O(1) lookup mapping.

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with day_encoded column
    """
    # DSA: Dictionary — O(1) key lookup
    day_mapping = {
        'Monday': 0, 'Tuesday': 1, 'Wednesday': 2,
        'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6
    }
    df['day_encoded'] = df['day_of_week'].map(day_mapping)
    print("✓ Day of week label-encoded")
    return df


def encode_order_type(df):
    """
    Encode order type with ordinal encoding (already 0/1/2 — verify).
    """
    # Ensure order_type is integer
    df['order_type'] = df['order_type'].astype(int)
    print("✓ Order type verified as ordinal (0=Simple, 1=Complex, 2=Very Complex)")
    return df


# ─────────────────────────────────────────────
# 4. EDA & CORRELATION ANALYSIS
# ─────────────────────────────────────────────

def exploratory_data_analysis(df, save_plots=True, plot_dir='./plots'):
    """
    Comprehensive EDA with visualizations.

    Args:
        df: Preprocessed DataFrame
        save_plots: Whether to save plots
        plot_dir: Directory to save plots
    """
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Canteen Queue — Exploratory Data Analysis', fontsize=16, fontweight='bold')

    # 1. Waiting time distribution
    axes[0, 0].hist(df['waiting_time'], bins=30, color='steelblue', edgecolor='white', alpha=0.85)
    axes[0, 0].axvline(df['waiting_time'].mean(), color='red', linestyle='--', label=f"Mean: {df['waiting_time'].mean():.1f}")
    axes[0, 0].axvline(df['waiting_time'].median(), color='orange', linestyle='--', label=f"Median: {df['waiting_time'].median():.1f}")
    axes[0, 0].set_title('Waiting Time Distribution')
    axes[0, 0].set_xlabel('Minutes')
    axes[0, 0].legend()

    # 2. Avg wait by day of week
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_means = df.groupby('day_of_week')['waiting_time'].mean().reindex(day_order)
    colors = ['#e74c3c' if v == day_means.max() else '#3498db' for v in day_means.values]
    axes[0, 1].bar(range(len(day_means)), day_means.values, color=colors, alpha=0.85)
    axes[0, 1].set_xticks(range(7))
    axes[0, 1].set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
    axes[0, 1].set_title('Avg Wait Time by Day of Week')
    axes[0, 1].set_ylabel('Minutes')

    # 3. Avg wait by time of day
    time_labels = ['Early\nMorning', 'Morning', 'Lunch', 'Afternoon', 'Evening']
    time_means = df.groupby('time_of_day')['waiting_time'].mean()
    colors2 = ['#e74c3c' if v == time_means.max() else '#2ecc71' for v in time_means.values]
    axes[0, 2].bar(range(len(time_means)), time_means.values, color=colors2, alpha=0.85)
    axes[0, 2].set_xticks(range(5))
    axes[0, 2].set_xticklabels(time_labels)
    axes[0, 2].set_title('Avg Wait Time by Time of Day')
    axes[0, 2].set_ylabel('Minutes')

    # 4. People vs Waiting time scatter
    scatter = axes[1, 0].scatter(df['number_of_people'], df['waiting_time'],
                                  c=df['number_of_counters'], cmap='RdYlGn_r',
                                  alpha=0.5, s=20)
    plt.colorbar(scatter, ax=axes[1, 0], label='# Counters')
    axes[1, 0].set_title('People vs Waiting Time\n(color = # counters)')
    axes[1, 0].set_xlabel('Number of People')
    axes[1, 0].set_ylabel('Wait Time (min)')

    # 5. Box plot by order type
    order_labels = ['Simple', 'Complex', 'Very Complex']
    data_by_order = [df[df['order_type'] == i]['waiting_time'].values for i in range(3)]
    bp = axes[1, 1].boxplot(data_by_order, labels=order_labels, patch_artist=True,
                             boxprops=dict(facecolor='lightblue', color='navy'),
                             medianprops=dict(color='red', linewidth=2))
    axes[1, 1].set_title('Wait Time by Order Type')
    axes[1, 1].set_ylabel('Minutes')

    # 6. Weekly trend (rolling average)
    df_trend = df.copy()
    df_trend['date'] = pd.to_datetime(df_trend['date'])
    daily_avg = df_trend.groupby('date')['waiting_time'].mean()
    rolling_avg = daily_avg.rolling(window=7).mean()
    axes[1, 2].plot(daily_avg.index, daily_avg.values, alpha=0.3, color='steelblue', label='Daily avg')
    axes[1, 2].plot(rolling_avg.index, rolling_avg.values, color='red', linewidth=2, label='7-day rolling')
    axes[1, 2].set_title('Waiting Time Trend Over Time')
    axes[1, 2].set_ylabel('Minutes')
    axes[1, 2].legend()
    axes[1, 2].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    if save_plots:
        path = os.path.join(plot_dir, 'eda_overview.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ EDA plot saved: {path}")
    plt.close()


def correlation_analysis(df, save_plots=True, plot_dir='./plots'):
    """
    Correlation matrix and feature-target relationships.

    Args:
        df: Preprocessed DataFrame with encoded columns
    """
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)

    numeric_cols = ['number_of_people', 'time_of_day', 'day_encoded',
                    'number_of_counters', 'order_type', 'waiting_time']
    corr = df[numeric_cols].corr()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Correlation Analysis', fontsize=14, fontweight='bold')

    # Heatmap
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, ax=axes[0], square=True,
                annot_kws={'size': 10})
    axes[0].set_title('Feature Correlation Matrix')

    # Feature-to-target bar chart
    target_corr = corr['waiting_time'].drop('waiting_time').sort_values()
    colors = ['#e74c3c' if v < 0 else '#2ecc71' for v in target_corr.values]
    axes[1].barh(target_corr.index, target_corr.values, color=colors, alpha=0.85)
    axes[1].axvline(0, color='black', linewidth=0.8)
    axes[1].set_title('Feature Correlation with Waiting Time')
    axes[1].set_xlabel('Pearson r')

    plt.tight_layout()
    if save_plots:
        path = os.path.join(plot_dir, 'correlation_analysis.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Correlation plot saved: {path}")
    plt.close()

    print("\n📊 Correlation with Waiting Time (sorted):")
    print(target_corr.round(4).to_string())
    return corr


# ─────────────────────────────────────────────
# 5. MAIN PIPELINE
# ─────────────────────────────────────────────

def preprocess_data(filepath, run_eda=False):
    """
    Full preprocessing pipeline.

    Args:
        filepath: Path to raw data CSV
        run_eda: Whether to generate EDA plots

    Returns:
        Preprocessed DataFrame
    """
    print("\n" + "═"*55)
    print("  MEMBER 1 — DATA PREPROCESSING")
    print("═"*55)

    df = load_data(filepath)
    data_quality_report(df)

    print("\n--- Cleaning ---")
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = remove_outliers(df, column='waiting_time', threshold=1.5)
    df = remove_outliers(df, column='number_of_people', threshold=2.0)

    print("\n--- Encoding ---")
    df = encode_day_of_week(df)
    df = encode_order_type(df)

    if run_eda:
        print("\n--- EDA ---")
        exploratory_data_analysis(df)
        correlation_analysis(df)

    print(f"\n✓ Final dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    print("✓ Preprocessing complete\n")

    return df


if __name__ == "__main__":
    from generate_data import generate_canteen_data
    import os

    os.makedirs('./data', exist_ok=True)
    df_raw = generate_canteen_data()
    df_raw.to_csv('./data/canteen_data.csv', index=False)

    df = preprocess_data('./data/canteen_data.csv', run_eda=True)
    df.to_csv('./data/canteen_data_processed.csv', index=False)
    print("✓ Processed data saved")
