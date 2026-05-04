"""
Feature Engineering & Data Mining Module — Member 2
Responsibilities:
  - Peak hour / day analysis (Sorting)
  - K-Means clustering for queue profiles
  - Association pattern mining (co-occurrence)
  - Trend analysis & seasonality
  - Recommendation engine
  - Feature engineering for ML
DSA Concepts: Sorting, Searching, Dictionaries, Lists, Graphs (adjacency)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. PEAK ANALYSIS (DSA: Sorting)
# ─────────────────────────────────────────────

TIME_MAP = {
    0: "Early Morning (6–9 AM)",
    1: "Morning (9–12 PM)",
    2: "Lunch (12–2 PM)",
    3: "Afternoon (2–5 PM)",
    4: "Evening (5–9 PM)"
}

DAY_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']


def get_peak_hours(df):
    """
    Identify peak hours — sorted by avg waiting time (DSA: Sorting).

    Returns:
        Sorted DataFrame of time periods
    """
    peak = df.groupby('time_of_day')['waiting_time'].agg(['mean', 'std', 'count']).round(2)
    peak.index = peak.index.map(TIME_MAP)
    peak.columns = ['Avg Wait (min)', 'Std Dev', 'Observations']
    return peak.sort_values('Avg Wait (min)', ascending=False)


def get_busiest_days(df):
    """
    Rank days by busyness — DSA: Sorting + Dictionary aggregation.

    Returns:
        Sorted DataFrame of days
    """
    busy = df.groupby('day_of_week').agg(
        avg_wait=('waiting_time', 'mean'),
        max_wait=('waiting_time', 'max'),
        avg_people=('number_of_people', 'mean'),
        total_records=('waiting_time', 'count')
    ).round(2)
    return busy.sort_values('avg_wait', ascending=False)


def get_daily_statistics(df):
    """
    Full daily statistics dictionary — DSA: Dictionary.

    Returns:
        dict of day -> stats dict
    """
    # DSA: Dictionary for O(1) lookup by day
    daily_stats = {}
    for day in DAY_ORDER:
        subset = df[df['day_of_week'] == day]
        if len(subset) == 0:
            continue
        daily_stats[day] = {
            'avg_waiting_time': round(subset['waiting_time'].mean(), 2),
            'median_waiting_time': round(subset['waiting_time'].median(), 2),
            'max_waiting_time': round(subset['waiting_time'].max(), 2),
            'min_waiting_time': round(subset['waiting_time'].min(), 2),
            'std_waiting_time': round(subset['waiting_time'].std(), 2),
            'total_customers': int(subset['number_of_people'].sum()),
            'avg_customers': round(subset['number_of_people'].mean(), 2),
            'count': len(subset)
        }
    return daily_stats


def get_peak_days(df, top=3):
    """Top N busiest days — DSA: Sorting + Slicing."""
    return get_busiest_days(df).head(top)


def get_low_crowd_days(df, top=3):
    """Least busy days — DSA: Sorting + Tail."""
    return get_busiest_days(df).tail(top)


# ─────────────────────────────────────────────
# 2. K-MEANS CLUSTERING (Data Mining)
# ─────────────────────────────────────────────

def cluster_queue_profiles(df, n_clusters=4, save_plots=True, plot_dir='./plots'):
    """
    Apply K-Means clustering to identify distinct queue behaviour profiles.
    DSA: List (cluster assignments), Sorting (cluster ranking).

    Args:
        df: Preprocessed DataFrame
        n_clusters: Number of clusters
        save_plots: Whether to save plot

    Returns:
        DataFrame with cluster labels and cluster summary
    """
    print("\n--- K-Means Queue Profile Clustering ---")

    cluster_features = ['number_of_people', 'time_of_day', 'number_of_counters',
                        'order_type', 'waiting_time']

    X_cluster = df[cluster_features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    # Elbow method to validate k
    inertias = []
    k_range = range(2, 8)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    # Fit final model
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df = df.copy()
    df['cluster'] = kmeans.fit_predict(X_scaled)

    # Cluster summary — DSA: Dictionary
    cluster_summary = {}
    profile_names = {0: 'Low Traffic', 1: 'Morning Rush', 2: 'Peak Lunch', 3: 'Evening Moderate'}
    
    for i in range(n_clusters):
        subset = df[df['cluster'] == i]
        cluster_summary[i] = {
            'size': len(subset),
            'avg_wait': round(subset['waiting_time'].mean(), 2),
            'avg_people': round(subset['number_of_people'].mean(), 2),
            'dominant_time': TIME_MAP[int(subset['time_of_day'].mode()[0])],
            'avg_counters': round(subset['number_of_counters'].mean(), 2),
        }

    # Sort clusters by avg wait — DSA: Sorting
    sorted_clusters = sorted(cluster_summary.items(), key=lambda x: x[1]['avg_wait'])

    print(f"\n{'Cluster':<10} {'Size':<8} {'Avg Wait':<12} {'Avg People':<13} {'Dominant Time'}")
    print("-"*65)
    for cid, stats in sorted_clusters:
        print(f"  C{cid:<8} {stats['size']:<8} {stats['avg_wait']:<12.2f} "
              f"{stats['avg_people']:<13.2f} {stats['dominant_time']}")

    # Visualize clusters
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('K-Means Queue Profile Clustering', fontsize=14, fontweight='bold')

        colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))

        # Scatter: people vs wait colored by cluster
        for c in range(n_clusters):
            mask = df['cluster'] == c
            axes[0].scatter(df[mask]['number_of_people'], df[mask]['waiting_time'],
                           label=f'C{c}', alpha=0.6, s=20, color=colors[c])
        axes[0].set_xlabel('Number of People')
        axes[0].set_ylabel('Wait Time (min)')
        axes[0].set_title('People vs Wait Time by Cluster')
        axes[0].legend()

        # Elbow curve
        axes[1].plot(list(k_range), inertias, 'bo-', linewidth=2)
        axes[1].axvline(n_clusters, color='red', linestyle='--', label=f'k={n_clusters}')
        axes[1].set_xlabel('Number of Clusters (k)')
        axes[1].set_ylabel('Inertia')
        axes[1].set_title('Elbow Method for Optimal k')
        axes[1].legend()

        # Cluster avg wait bar
        cids = [f'C{s[0]}' for s in sorted_clusters]
        waits = [s[1]['avg_wait'] for s in sorted_clusters]
        bar_colors = [colors[s[0]] for s in sorted_clusters]
        axes[2].bar(cids, waits, color=bar_colors, alpha=0.85, edgecolor='white')
        axes[2].set_title('Avg Wait Time per Cluster')
        axes[2].set_ylabel('Minutes')
        for i, v in enumerate(waits):
            axes[2].text(i, v + 0.2, f'{v:.1f}', ha='center', fontweight='bold')

        plt.tight_layout()
        path = os.path.join(plot_dir, 'clustering.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Clustering plot saved: {path}")
        plt.close()

    return df, cluster_summary


# ─────────────────────────────────────────────
# 3. ASSOCIATION PATTERN MINING
# ─────────────────────────────────────────────

def mine_association_patterns(df):
    """
    Mine co-occurrence patterns between time periods and busy days.
    Concept: simplified support/confidence analysis (Apriori-inspired).
    DSA: Nested Dictionaries, Sorting.

    Returns:
        dict of pattern -> frequency info
    """
    print("\n--- Association Pattern Mining ---")

    # Discretise waiting time
    df = df.copy()
    df['wait_level'] = pd.cut(df['waiting_time'],
                               bins=[0, 5, 10, 20, 100],
                               labels=['Low', 'Moderate', 'High', 'Very High'])

    # Co-occurrence: (time_of_day, wait_level)
    patterns = defaultdict(int)  # DSA: Dictionary
    total = len(df)

    for _, row in df.iterrows():
        time_label = TIME_MAP[row['time_of_day']]
        wait_label = row['wait_level']
        key = (time_label, str(wait_label))
        patterns[key] += 1

    # Calculate support
    pattern_df = pd.DataFrame([
        {'Pattern': f"{k[0]} → {k[1]} Wait",
         'Count': v,
         'Support (%)': round(v / total * 100, 2)}
        for k, v in patterns.items()
    ])

    # DSA: Sorting by support
    pattern_df = pattern_df.sort_values('Support (%)', ascending=False)

    print("\nTop 10 Queue Patterns:")
    print(pattern_df.head(10).to_string(index=False))

    return pattern_df


# ─────────────────────────────────────────────
# 4. TREND ANALYSIS
# ─────────────────────────────────────────────

def trend_analysis(df, save_plots=True, plot_dir='./plots'):
    """
    Weekly trend analysis and heatmap of wait times.

    Returns:
        dict with trend info
    """
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)

    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['week'] = df['date'].dt.isocalendar().week.astype(int)

    weekly = df.groupby('week')['waiting_time'].mean().round(2)
    trend_dir = 'increasing' if weekly.iloc[-1] > weekly.iloc[0] else 'decreasing'
    trend_pct = abs((weekly.iloc[-1] - weekly.iloc[0]) / weekly.iloc[0] * 100)

    # Heatmap: day × time period
    pivot = df.pivot_table(values='waiting_time', index='day_of_week',
                           columns='time_of_day', aggfunc='mean')
    pivot = pivot.reindex(DAY_ORDER)
    pivot.columns = [TIME_MAP[c] for c in pivot.columns]

    if save_plots:
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        fig.suptitle('Trend Analysis', fontsize=14, fontweight='bold')

        # Weekly trend
        axes[0].plot(weekly.index, weekly.values, 'o-', color='steelblue', linewidth=2)
        z = np.polyfit(weekly.index, weekly.values, 1)
        p = np.poly1d(z)
        axes[0].plot(weekly.index, p(weekly.index), 'r--', linewidth=1.5, label='Trend line')
        axes[0].set_title(f'Weekly Avg Wait Time ({trend_dir.title()} trend)')
        axes[0].set_xlabel('Week Number')
        axes[0].set_ylabel('Avg Wait (min)')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Heatmap
        sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd',
                    ax=axes[1], linewidths=0.5, cbar_kws={'label': 'Avg Wait (min)'})
        axes[1].set_title('Wait Time Heatmap (Day × Time Period)')
        axes[1].set_ylabel('')

        plt.tight_layout()
        path = os.path.join(plot_dir, 'trend_heatmap.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Trend/heatmap plot saved: {path}")
        plt.close()

    return {
        'weekly_trend': weekly.to_dict(),
        'trend_direction': trend_dir,
        'trend_change_pct': round(trend_pct, 1),
        'heatmap_pivot': pivot
    }


# ─────────────────────────────────────────────
# 5. RECOMMENDATIONS
# ─────────────────────────────────────────────

def get_recommendations(df):
    """
    Generate smart recommendations for customers and staff.
    DSA: List, Sorting, Searching (conditional).

    Returns:
        List of recommendation strings
    """
    recommendations = []  # DSA: List

    peak_hours = get_peak_hours(df)
    peak_time = peak_hours.index[0]
    low_time = peak_hours.index[-1]
    recommendations.append(f"🟢 Best time to visit: {low_time}")
    recommendations.append(f"🔴 Avoid visiting during: {peak_time}")

    busy = get_busiest_days(df)
    recommendations.append(f"✗  Busiest day — avoid if possible: {busy.index[0]}")
    recommendations.append(f"✓  Quietest day — best for visits: {busy.index[-1]}")

    avg_wait = df['waiting_time'].mean()
    recommendations.append(f"⏱  Average expected wait: {avg_wait:.1f} minutes")

    # Counter efficiency tip — DSA: Searching
    corr = df[['number_of_counters', 'waiting_time']].corr().iloc[0, 1]
    if corr < -0.3:
        recommendations.append("💡 Staff tip: Opening more counters significantly reduces wait time")

    # Lunch surge warning
    lunch_avg = df[df['time_of_day'] == 2]['waiting_time'].mean()
    overall_avg = df['waiting_time'].mean()
    if lunch_avg > overall_avg * 1.3:
        recommendations.append(f"⚠  Lunch period is {(lunch_avg/overall_avg - 1)*100:.0f}% busier than average — plan extra staff")

    return recommendations


# ─────────────────────────────────────────────
# 6. FEATURE ENGINEERING FOR ML
# ─────────────────────────────────────────────

def feature_engineering(df):
    """
    Create engineered features for ML.

    Args:
        df: Preprocessed DataFrame

    Returns:
        DataFrame with new features
    """
    df = df.copy()

    df['is_rush_hour'] = (df['time_of_day'] == 2).astype(int)
    df['is_weekend'] = (df['day_encoded'] >= 5).astype(int)
    df['people_per_counter'] = df['number_of_people'] / df['number_of_counters']
    df['service_load'] = df['number_of_people'] * (df['order_type'] + 1)
    df['counter_efficiency'] = df['number_of_counters'] / (df['number_of_people'] + 1)
    df['peak_combo'] = ((df['time_of_day'] == 2) & (df['day_encoded'].between(0, 4))).astype(int)

    return df


def prepare_features_for_ml(df):
    """
    Prepare final feature matrix and target vector for ML.

    Returns:
        X (features), y (target), df (with new features)
    """
    df = feature_engineering(df)

    feature_columns = [
        'number_of_people', 'time_of_day', 'day_encoded',
        'number_of_counters', 'order_type',
        'is_rush_hour', 'is_weekend',
        'people_per_counter', 'service_load',
        'counter_efficiency', 'peak_combo'
    ]

    X = df[feature_columns]
    y = df['waiting_time']

    return X, y, df


# ─────────────────────────────────────────────
# 7. VISUALISATION SUMMARY
# ─────────────────────────────────────────────

def run_data_mining(df, plot_dir='./plots'):
    """
    Run all data mining analyses.
    
    Args:
        df: Preprocessed DataFrame
        plot_dir: Directory to save plots

    Returns:
        dict of all results
    """
    print("\n" + "═"*55)
    print("  MEMBER 2 — DATA MINING & ANALYSIS")
    print("═"*55)

    print("\n📊 Peak Hours:")
    print(get_peak_hours(df).to_string())

    print("\n📅 Busiest Days:")
    print(get_busiest_days(df).to_string())

    df_clustered, cluster_summary = cluster_queue_profiles(df, plot_dir=plot_dir)
    patterns = mine_association_patterns(df)
    trend_info = trend_analysis(df, plot_dir=plot_dir)

    print(f"\n📈 Trend direction: {trend_info['trend_direction'].title()} "
          f"({trend_info['trend_change_pct']}% change)")

    print("\n💡 Recommendations:")
    for rec in get_recommendations(df):
        print(f"  {rec}")

    return {
        'peak_hours': get_peak_hours(df),
        'busy_days': get_busiest_days(df),
        'daily_stats': get_daily_statistics(df),
        'cluster_summary': cluster_summary,
        'patterns': patterns,
        'trend': trend_info,
        'recommendations': get_recommendations(df),
        'df_clustered': df_clustered
    }


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from generate_data import generate_canteen_data
    from src.preprocess import preprocess_data

    os.makedirs('./data', exist_ok=True)
    generate_canteen_data().to_csv('./data/canteen_data.csv', index=False)
    df = preprocess_data('./data/canteen_data.csv')
    run_data_mining(df)
    print("\n✓ Data mining complete")
