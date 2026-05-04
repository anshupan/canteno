"""
Streamlit Web Application — Canteen Queue Prediction System
Full-featured GUI with 5 tabs:
  1. Predict Wait Time
  2. Analytics Dashboard
  3. ML Model Comparison
  4. Queue Simulation
  5. Staff Dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os, sys, warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🍽️ Canteen Queue Prediction",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# DATA & MODEL LOADING (cached)
# ─────────────────────────────────────────────

@st.cache_data
def load_data_cached():
    from generate_data import generate_canteen_data
    from src.preprocess import preprocess_data

    os.makedirs('./data', exist_ok=True)
    if not os.path.exists('./data/canteen_data.csv'):
        df_raw = generate_canteen_data()
        df_raw.to_csv('./data/canteen_data.csv', index=False)

    return preprocess_data('./data/canteen_data.csv')


@st.cache_resource
def train_and_cache():
    from src.train import train_models
    os.makedirs('./model', exist_ok=True)
    return train_models('./data/canteen_data.csv')


@st.cache_data
def get_eval_results(_training_results):
    from src.evaluate import evaluate_all_models
    return evaluate_all_models(_training_results)


TIME_MAP = {
    0: "Early Morning (6–9 AM)",
    1: "Morning (9–12 PM)",
    2: "Lunch (12–2 PM)",
    3: "Afternoon (2–5 PM)",
    4: "Evening (5–9 PM)"
}
DAY_LIST = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("🍽️ Canteen Queue")
    st.caption("ML & Data Mining System")
    st.divider()

    st.markdown("**Navigation**")
    tab_choice = st.radio(
        "Go to",
        ["🎯 Predict Wait Time",
         "📊 Analytics Dashboard",
         "🤖 ML Model Comparison",
         "⚙️ Queue Simulation",
         "👨‍💼 Staff Dashboard"],
        label_visibility='collapsed'
    )

    st.divider()
    st.markdown("**About**")
    st.info("Master's Mini Project\nCanteen Queue Prediction\nUsing ML + DSA + Data Mining")

    train_btn = st.button("🔄 Retrain Models", use_container_width=True)
    if train_btn:
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()


# Load data
try:
    df = load_data_cached()
except Exception as e:
    st.error(f"Data error: {e}")
    st.stop()


# ═══════════════════════════════════════════════
# TAB 1 — PREDICT WAIT TIME
# ═══════════════════════════════════════════════
if tab_choice == "🎯 Predict Wait Time":
    st.title("🎯 Predict Your Queue Wait Time")
    st.markdown("Enter current canteen conditions to get an ML-powered wait time prediction.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📥 Input Conditions")
        num_people   = st.slider("👥 Number of people ahead", 1, 60, 15)
        time_of_day  = st.selectbox("🕐 Time of day", list(TIME_MAP.keys()),
                                     format_func=lambda x: TIME_MAP[x])
        day_of_week  = st.selectbox("📅 Day of week", list(range(7)),
                                     format_func=lambda x: DAY_LIST[x])
        num_counters = st.slider("🏪 Open counters", 1, 7, 3)
        order_type   = st.selectbox("🍱 Order complexity",
                                     [0, 1, 2],
                                     format_func=lambda x: ['Simple', 'Complex', 'Very Complex'][x])
        model_choice = st.selectbox("🤖 ML Model",
                                     ['Random Forest', 'Gradient Boosting',
                                      'Decision Tree', 'Linear Regression'])

        predict_btn = st.button("🔮 Predict", use_container_width=True, type="primary")

    with col2:
        st.subheader("📤 Prediction Result")

        if predict_btn:
            try:
                results = train_and_cache()
                from src.predict import predict_and_recommend
                result = predict_and_recommend(
                    num_people, time_of_day, day_of_week,
                    num_counters, order_type, model_choice
                )

                if result:
                    wait = result['predicted_time']
                    color = "🟢" if wait < 10 else ("🟡" if wait < 20 else "🔴")

                    st.metric("⏱️ Predicted Wait Time", f"{wait:.1f} minutes",
                               delta=f"{wait - df['waiting_time'].mean():.1f} vs average")
                    st.info(result['recommendation'])

                    # All model predictions
                    st.markdown("**All Model Predictions:**")
                    preds = result['all_model_predictions']
                    pred_df = pd.DataFrame(
                        [(k, f"{v:.2f} min") for k, v in preds.items()],
                        columns=['Model', 'Predicted Wait']
                    )
                    st.dataframe(pred_df, use_container_width=True, hide_index=True)

                    # Visual gauge
                    fig, ax = plt.subplots(figsize=(6, 2))
                    ax.barh(['Wait Time'], [wait], color='#e74c3c' if wait > 15 else '#f39c12' if wait > 10 else '#2ecc71',
                            height=0.4)
                    ax.axvline(df['waiting_time'].mean(), color='steelblue', linestyle='--',
                               label=f'Avg: {df["waiting_time"].mean():.1f} min')
                    ax.set_xlim(0, 40)
                    ax.set_xlabel('Minutes')
                    ax.legend()
                    ax.set_title('Your Wait vs Average')
                    st.pyplot(fig)
                    plt.close()

            except Exception as e:
                st.warning("Models not trained yet. Training now...")
                with st.spinner("Training models... (this may take ~30 seconds)"):
                    try:
                        results = train_and_cache()
                        st.success("✅ Models trained! Click Predict again.")
                    except Exception as e2:
                        st.error(f"Training error: {e2}")
        else:
            st.markdown("""
            **How it works:**
            1. Fill in current canteen conditions on the left
            2. Select your preferred ML model
            3. Click **Predict** to get your wait time

            Four ML models are available:
            - 🌲 **Random Forest** (recommended — highest accuracy)
            - 📈 **Gradient Boosting** (good accuracy, slower)
            - 🌿 **Decision Tree** (fast, interpretable)
            - 📉 **Linear Regression** (baseline)
            """)


# ═══════════════════════════════════════════════
# TAB 2 — ANALYTICS DASHBOARD
# ═══════════════════════════════════════════════
elif tab_choice == "📊 Analytics Dashboard":
    st.title("📊 Canteen Analytics Dashboard")

    from src.features import (get_peak_hours, get_busiest_days, get_daily_statistics,
                               get_recommendations, trend_analysis, mine_association_patterns)

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📊 Total Records", f"{len(df):,}")
    c2.metric("⏱️ Avg Wait", f"{df['waiting_time'].mean():.1f} min")
    c3.metric("🔺 Peak Wait", f"{df['waiting_time'].max():.1f} min")
    c4.metric("👥 Avg Queue", f"{df['number_of_people'].mean():.0f} people")

    st.divider()

    # Row 1: wait by day + time
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("⏰ Wait Time by Time Period")
        peak = get_peak_hours(df).reset_index()
        peak.columns = ['Time Period', 'Avg Wait', 'Std Dev', 'Observations']
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ['#e74c3c' if v == peak['Avg Wait'].max() else '#3498db'
                  for v in peak['Avg Wait']]
        bars = ax.barh(peak['Time Period'], peak['Avg Wait'], color=colors, alpha=0.85)
        ax.bar_label(bars, fmt='%.1f min', padding=3)
        ax.set_xlabel('Avg Wait Time (min)')
        ax.set_title('Peak Hour Analysis')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("📅 Wait Time by Day of Week")
        busy = get_busiest_days(df).reset_index()
        day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
        busy_sorted = busy.set_index('day_of_week').reindex(day_order).reset_index()
        fig, ax = plt.subplots(figsize=(7, 4))
        colors2 = ['#e74c3c' if v == busy_sorted['avg_wait'].max() else '#2ecc71'
                   if v == busy_sorted['avg_wait'].min() else '#3498db'
                   for v in busy_sorted['avg_wait']]
        ax.bar(busy_sorted['day_of_week'], busy_sorted['avg_wait'],
               color=colors2, alpha=0.85)
        ax.set_xticklabels(busy_sorted['day_of_week'], rotation=30)
        ax.set_ylabel('Avg Wait (min)')
        ax.set_title('Busiest Days Analysis')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.divider()

    # Row 2: heatmap + scatter
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("🌡️ Heatmap: Day × Time Period")
        pivot = df.pivot_table(values='waiting_time', index='day_of_week',
                               columns='time_of_day', aggfunc='mean')
        pivot = pivot.reindex(day_order)
        pivot.columns = [TIME_MAP[c] for c in pivot.columns]
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax,
                    linewidths=0.5, cbar_kws={'label': 'Avg Wait (min)'})
        ax.set_ylabel('')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col4:
        st.subheader("📈 Weekly Trend")
        df_t = df.copy()
        df_t['date'] = pd.to_datetime(df_t['date'])
        daily = df_t.groupby('date')['waiting_time'].mean()
        rolling = daily.rolling(7).mean()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(daily.index, daily.values, alpha=0.3, color='steelblue', label='Daily avg')
        ax.plot(rolling.index, rolling.values, color='red', linewidth=2, label='7-day rolling')
        ax.set_ylabel('Wait Time (min)')
        ax.set_title('Waiting Time Trend Over Time')
        ax.legend()
        ax.tick_params(axis='x', rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.divider()

    # Recommendations
    st.subheader("💡 Smart Recommendations")
    recs = get_recommendations(df)
    cols = st.columns(3)
    for i, rec in enumerate(recs):
        cols[i % 3].info(rec)

    # Association patterns
    st.subheader("🔍 Association Pattern Mining")
    patterns = mine_association_patterns(df)
    st.dataframe(patterns.head(10), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════
# TAB 3 — ML MODEL COMPARISON
# ═══════════════════════════════════════════════
elif tab_choice == "🤖 ML Model Comparison":
    st.title("🤖 ML Model Comparison & Evaluation")

    with st.spinner("Loading trained models..."):
        try:
            training_results = train_and_cache()
            eval_results = get_eval_results(training_results)
        except Exception as e:
            st.error(f"Error: {e}")
            st.info("Click **Retrain Models** in the sidebar.")
            st.stop()

    # Metrics table
    st.subheader("📊 Model Performance Metrics")

    rows = []
    for name, res in eval_results.items():
        rows.append({
            'Model': name,
            'MAE (min)': f"{res['MAE']:.3f}",
            'RMSE (min)': f"{res['RMSE']:.3f}",
            'R² Score': f"{res['R2']:.4f}",
            'MAPE (%)': f"{res['MAPE']:.2f}",
        })
    metrics_df = pd.DataFrame(rows)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    # Cross-validation results
    if 'cv_results' in training_results:
        st.subheader("🔄 5-Fold Cross Validation Results")
        cv = training_results['cv_results']
        st.dataframe(cv, use_container_width=True, hide_index=True)

    st.divider()

    # Comparison bar charts
    st.subheader("📈 Visual Comparison")
    names  = list(eval_results.keys())
    maes   = [eval_results[n]['MAE'] for n in names]
    rmses  = [eval_results[n]['RMSE'] for n in names]
    r2s    = [eval_results[n]['R2'] for n in names]

    col1, col2, col3 = st.columns(3)

    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        colors = ['#2ecc71' if v == min(maes) else '#3498db' for v in maes]
        ax.bar(names, maes, color=colors, alpha=0.85)
        ax.set_title('MAE (lower = better)')
        ax.set_ylabel('Minutes')
        ax.tick_params(axis='x', rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(5, 4))
        colors2 = ['#2ecc71' if v == min(rmses) else '#e67e22' for v in rmses]
        ax.bar(names, rmses, color=colors2, alpha=0.85)
        ax.set_title('RMSE (lower = better)')
        ax.set_ylabel('Minutes')
        ax.tick_params(axis='x', rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col3:
        fig, ax = plt.subplots(figsize=(5, 4))
        colors3 = ['#2ecc71' if v == max(r2s) else '#9b59b6' for v in r2s]
        ax.bar(names, r2s, color=colors3, alpha=0.85)
        ax.set_title('R² (higher = better)')
        ax.set_ylabel('R² Score')
        ax.set_ylim(0, 1.1)
        ax.tick_params(axis='x', rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Feature Importance
    st.subheader("🎯 Feature Importance (Random Forest)")
    rf = training_results['rf_model']
    feat_names = training_results['feature_names']
    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#e74c3c' if importances[i] == max(importances) else '#3498db'
              for i in sorted_idx]
    ax.barh([feat_names[i] for i in sorted_idx],
            [importances[i] for i in sorted_idx],
            color=colors, alpha=0.85)
    ax.set_xlabel('Importance Score')
    ax.set_title('Feature Importance Ranking')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Weekly predictions
    st.subheader("📅 Weekly Lunch-Time Predictions (Random Forest)")
    from src.train import get_weekly_prediction
    weekly = get_weekly_prediction(training_results['rf_model'], training_results['feature_names'])
    w_df = pd.DataFrame(list(weekly.items()), columns=['Day', 'Predicted Wait (min)'])
    col_a, col_b = st.columns(2)
    col_a.dataframe(w_df, use_container_width=True, hide_index=True)
    with col_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        clrs = ['#e74c3c' if v == max(weekly.values()) else
                '#2ecc71' if v == min(weekly.values()) else '#3498db'
                for v in weekly.values()]
        ax.bar(weekly.keys(), weekly.values(), color=clrs, alpha=0.85)
        ax.set_ylabel('Wait Time (min)')
        ax.set_title('Predicted Lunch-Time Wait (per day)')
        ax.tick_params(axis='x', rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ═══════════════════════════════════════════════
# TAB 4 — QUEUE SIMULATION
# ═══════════════════════════════════════════════
elif tab_choice == "⚙️ Queue Simulation":
    st.title("⚙️ Queue Simulation — DSA Concepts")
    st.markdown("""
    This simulation uses real **Data Structure & Algorithm** concepts:
    - 📦 **FIFO Queue** (`deque`) — standard customer processing
    - ⭐ **Priority Queue** (`heapq`) — VIP / express lane
    - 🔗 **Linked List** — chain of service events
    - 🕸️ **Graph** — counter network for load balancing
    - 📚 **Stack** — assignment history (undo support)
    """)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("⚙️ Simulation Parameters")
        sim_people   = st.slider("Number of customers", 10, 100, 40)
        sim_counters = st.slider("Number of counters", 1, 7, 3)
        vip_pct      = st.slider("VIP customer %", 0, 30, 10)
        run_sim      = st.button("▶️ Run Simulation", use_container_width=True, type="primary")
        run_compare  = st.button("📊 Compare All Counter Configs", use_container_width=True)

    with col2:
        st.subheader("📤 Simulation Results")

        if run_sim:
            from src.queue_simulation import CanteenQueue
            q = CanteenQueue(num_counters=sim_counters, vip_ratio=vip_pct/100)
            stats = q.simulate(num_customers=sim_people, seed=42)

            if stats:
                m1, m2, m3 = st.columns(3)
                m1.metric("Avg Wait", f"{stats['avg_waiting_time']:.2f} min")
                m2.metric("Max Wait", f"{stats['max_waiting_time']:.2f} min")
                m3.metric("Utilization", f"{stats['utilization']*100:.1f}%")

                st.info(f"VIP avg wait: **{stats['vip_avg_wait']:.2f} min** vs "
                         f"Standard: **{stats['std_avg_wait']:.2f} min**")

                # Counter distribution
                st.markdown("**Counter Load Distribution (Graph traversal):**")
                dist_df = pd.DataFrame([
                    {'Counter': f"Counter {k}", 'Customers Served': v}
                    for k, v in sorted(stats['counter_distribution'].items())
                ])
                st.dataframe(dist_df, use_container_width=True, hide_index=True)

        elif run_compare:
            from src.queue_simulation import compare_counter_configurations
            with st.spinner("Running configurations..."):
                comp = compare_counter_configurations(
                    num_people=sim_people,
                    counter_range=list(range(1, 8)),
                    save_plots=False
                )

            waits = [(k, v['avg_waiting_time'], v['utilization']*100)
                     for k, v in comp.items()]
            comp_df = pd.DataFrame(waits, columns=['Counters', 'Avg Wait (min)', 'Utilization (%)'])

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            axes[0].plot(comp_df['Counters'], comp_df['Avg Wait (min)'], 'o-', color='steelblue')
            axes[0].set_xlabel('Number of Counters')
            axes[0].set_ylabel('Avg Wait (min)')
            axes[0].set_title('Wait Time vs Counters')
            axes[0].grid(alpha=0.3)

            axes[1].plot(comp_df['Counters'], comp_df['Utilization (%)'], 'o-', color='darkorange')
            axes[1].axhline(80, color='red', linestyle='--', label='80% target')
            axes[1].set_xlabel('Number of Counters')
            axes[1].set_ylabel('Utilization (%)')
            axes[1].set_title('Counter Utilization vs Count')
            axes[1].legend()
            axes[1].grid(alpha=0.3)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            st.dataframe(comp_df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════
# TAB 5 — STAFF DASHBOARD
# ═══════════════════════════════════════════════
elif tab_choice == "👨‍💼 Staff Dashboard":
    st.title("👨‍💼 Staff Management Dashboard")

    from src.features import (get_peak_hours, get_busiest_days,
                               get_daily_statistics, get_peak_days, get_low_crowd_days)

    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Avg Wait", f"{df['waiting_time'].mean():.1f} min")
    c3.metric("Avg Counters Open", f"{df['number_of_counters'].mean():.1f}")
    c4.metric("Avg Queue Size", f"{df['number_of_people'].mean():.0f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔴 Top 3 Busiest Days")
        busy = get_peak_days(df, top=3)
        for i, (day, row) in enumerate(busy.iterrows(), 1):
            st.error(f"{i}. **{day}** — {row['avg_wait']:.1f} min avg wait "
                      f"| {row['avg_people']:.0f} avg customers")

        st.subheader("🟢 Top 3 Quietest Days")
        quiet = get_low_crowd_days(df, top=3)
        for i, (day, row) in enumerate(quiet.iterrows(), 1):
            st.success(f"{i}. **{day}** — {row['avg_wait']:.1f} min avg wait "
                        f"| {row['avg_people']:.0f} avg customers")

    with col2:
        st.subheader("⏰ Peak Hour Ranking")
        peak = get_peak_hours(df).reset_index()
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ['#e74c3c' if i == 0 else '#f39c12' if i == 1 else '#3498db'
                  for i in range(len(peak))]
        bars = ax.barh(peak.iloc[:, 0], peak['Avg Wait (min)'], color=colors, alpha=0.85)
        ax.bar_label(bars, fmt='%.1f min', padding=3)
        ax.set_xlabel('Avg Wait (min)')
        ax.set_title('Peak Hours Ranking')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.divider()

    # Full daily stats
    st.subheader("📋 Full Daily Statistics")
    daily = get_daily_statistics(df)
    rows = []
    for day in ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']:
        if day in daily:
            s = daily[day]
            rows.append({
                'Day': day,
                'Avg Wait (min)': s['avg_waiting_time'],
                'Median Wait': s['median_waiting_time'],
                'Max Wait': s['max_waiting_time'],
                'Avg Customers': s['avg_customers'],
                'Total Customers': s['total_customers'],
                'Records': s['count']
            })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Staffing recommendation
    st.subheader("💡 Staffing Recommendations")
    peak_day = get_busiest_days(df).index[0]
    peak_time = get_peak_hours(df).index[0]
    quiet_day = get_busiest_days(df).index[-1]

    st.warning(f"⚠️ Open **maximum counters** on **{peak_day}** during **{peak_time}**")
    st.success(f"✅ Reduce staffing on **{quiet_day}** — lowest queue demand")
    avg_counter_wait = df.groupby('number_of_counters')['waiting_time'].mean()
    best_counters = avg_counter_wait.idxmin()
    st.info(f"💡 Optimal counter count during lunch: **{best_counters} counters** "
             f"(avg wait: {avg_counter_wait[best_counters]:.1f} min)")
