"""
Main CLI Application — Canteen Queue Prediction System
Full command-line interface for all modules.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def print_header(title):
    print("\n" + "═"*60)
    print(f"  {title}")
    print("═"*60)


def ensure_data():
    """Generate data if not present."""
    os.makedirs('./data', exist_ok=True)
    os.makedirs('./model', exist_ok=True)
    os.makedirs('./plots', exist_ok=True)
    if not os.path.exists('./data/canteen_data.csv'):
        print("⏳ Generating data...")
        from generate_data import generate_canteen_data
        df = generate_canteen_data()
        df.to_csv('./data/canteen_data.csv', index=False)
        print(f"✓ Data generated: {len(df)} records")


def menu_main():
    print_header("🍽️  CANTEEN QUEUE PREDICTION SYSTEM")
    print("""
  MEMBER 1 — Data Preprocessing
    1. Run preprocessing & EDA

  MEMBER 2 — Data Mining & Queue Simulation
    2. View analytics & data mining
    3. Run queue simulation (DSA)

  MEMBER 3 — Machine Learning
    4. Train all 4 ML models
    5. Evaluate & compare models
    6. Predict wait time

  SYSTEM
    7. Full pipeline (all steps)
    8. About project
    9. Exit
    """)
    return input("Select (1-9): ").strip()


def run_preprocessing():
    print_header("MEMBER 1 — DATA PREPROCESSING & EDA")
    from src.preprocess import preprocess_data
    df = preprocess_data('./data/canteen_data.csv', run_eda=True)
    from src.preprocess import correlation_analysis
    correlation_analysis(df)
    df.to_csv('./data/canteen_data_processed.csv', index=False)
    print("✓ Saved to canteen_data_processed.csv")
    print("✓ EDA plots saved to ./plots/")
    input("\nPress Enter to continue...")


def run_analytics():
    print_header("MEMBER 2 — DATA MINING & ANALYSIS")
    from src.preprocess import preprocess_data
    from src.features import run_data_mining
    df = preprocess_data('./data/canteen_data.csv')
    run_data_mining(df)
    input("\nPress Enter to continue...")


def run_simulation():
    print_header("MEMBER 2 — QUEUE SIMULATION (DSA)")
    try:
        people   = int(input("Number of customers (default 40): ") or "40")
        counters = int(input("Number of counters  (default 3):  ") or "3")
    except ValueError:
        people, counters = 40, 3

    from src.queue_simulation import print_simulation_report, compare_counter_configurations
    print_simulation_report(people, counters)

    compare = input("\nRun counter configuration comparison? (y/n): ").strip().lower()
    if compare == 'y':
        compare_counter_configurations(num_people=people)
        print("✓ Comparison plot saved to ./plots/")
    input("\nPress Enter to continue...")


def run_training():
    print_header("MEMBER 3 — MODEL TRAINING")
    from src.train import train_models
    results = train_models()
    print("\n✅ All 4 models trained and saved to ./model/")

    show_weekly = input("\nShow weekly predictions? (y/n): ").strip().lower()
    if show_weekly == 'y':
        from src.train import get_weekly_prediction
        weekly = get_weekly_prediction(results['rf_model'], results['feature_names'])
        print("\n📅 Weekly Lunch-Time Predictions:")
        for day, t in weekly.items():
            bar = '█' * int(t / 2)
            print(f"  {day:<12}: {bar} {t:.1f} min")
    input("\nPress Enter to continue...")


def run_evaluation():
    print_header("MEMBER 3 — MODEL EVALUATION")
    from src.train import train_models
    from src.evaluate import evaluate_all_models
    results = train_models()
    eval_res = evaluate_all_models(results)
    print("\n✓ Evaluation plots saved to ./plots/")
    input("\nPress Enter to continue...")


def run_prediction():
    print_header("PREDICT WAIT TIME")
    try:
        print("\nEnter canteen conditions:\n")
        people = int(input("  People in queue (1-60): "))
        print("  Time: 0=Early Morning  1=Morning  2=Lunch  3=Afternoon  4=Evening")
        time_p = int(input("  Time of day (0-4): "))
        print("  Day:  0=Mon 1=Tue 2=Wed 3=Thu 4=Fri 5=Sat 6=Sun")
        day = int(input("  Day of week (0-6): "))
        counters = int(input("  Open counters (1-7): "))
        print("  Order: 0=Simple  1=Complex  2=Very Complex")
        order = int(input("  Order type (0-2): "))
        print("  Model: 1=Random Forest  2=Gradient Boosting  3=Decision Tree  4=Linear Regression")
        model_choice = int(input("  Model (1-4, default 1): ") or "1")
        model_names = {1:'Random Forest', 2:'Gradient Boosting', 3:'Decision Tree', 4:'Linear Regression'}
        model_name = model_names.get(model_choice, 'Random Forest')

        from src.predict import predict_and_recommend
        result = predict_and_recommend(people, time_p, day, counters, order, model_name)

        if result:
            print(f"\n{'='*50}")
            print(f"  ⏱  PREDICTED WAIT: {result['predicted_time']} minutes")
            print(f"{'='*50}")
            print(f"  {result['recommendation']}")
            print(f"\n  All model predictions:")
            for m, p in result['all_model_predictions'].items():
                print(f"    {m:<25}: {p:.2f} min")
        else:
            print("❌ No models found. Run option 4 to train first.")

    except (ValueError, IndexError) as e:
        print(f"❌ Invalid input: {e}")
    input("\nPress Enter to continue...")


def run_full_pipeline():
    print_header("FULL PIPELINE — ALL STEPS")
    ensure_data()
    print("\n[1/4] Preprocessing & EDA...")
    from src.preprocess import preprocess_data, exploratory_data_analysis, correlation_analysis
    df = preprocess_data('./data/canteen_data.csv')
    exploratory_data_analysis(df)
    correlation_analysis(df)

    print("\n[2/4] Data Mining & Simulation...")
    from src.features import run_data_mining
    run_data_mining(df)
    from src.queue_simulation import print_simulation_report, compare_counter_configurations
    print_simulation_report(40, 3)
    compare_counter_configurations(40)

    print("\n[3/4] Training models...")
    from src.train import train_models
    results = train_models()

    print("\n[4/4] Evaluating models...")
    from src.evaluate import evaluate_all_models
    evaluate_all_models(results)

    print("\n✅ Full pipeline complete!")
    print("   Plots saved to ./plots/")
    print("   Models saved to ./model/")
    input("\nPress Enter to continue...")


def about():
    print_header("ABOUT THIS PROJECT")
    print("""
  PROJECT: Canteen Queue Time Prediction System
  LEVEL  : Master's Mini Project

  ── MEMBER 1 — Data Preprocessing ──────────────────
  • Data loading & validation
  • Missing value handling (median/mode strategy)
  • IQR-based outlier removal
  • Feature encoding (label + ordinal)
  • Exploratory Data Analysis (6 plots)
  • Correlation matrix analysis
  DSA: Arrays (DataFrames), Dictionaries (fill strategy/encoding)

  ── MEMBER 2 — Data Mining & Queue Simulation ───────
  • Peak hour & day analysis
  • K-Means clustering (4 queue profiles)
  • Association pattern mining (Apriori-inspired)
  • Trend analysis + heatmap
  • Smart recommendation engine
  • Queue simulation: FIFO, Priority Queue, Linked List,
    Graph (counter network), Stack
  DSA: Queue (deque), Heap (heapq), Linked List,
       Graph (adjacency), Stack, Sorting, Searching

  ── MEMBER 3 — Machine Learning ─────────────────────
  • 4 models: Linear Regression, Ridge, Decision Tree,
    Random Forest, Gradient Boosting
  • 5-fold cross validation
  • GridSearchCV hyperparameter tuning (RF + GBM)
  • Feature importance analysis
  • Learning curve analysis
  • Residual analysis + error distribution
  • Sensitivity analysis (counters vs wait)
  DSA: Sorting (model ranking), Dictionaries (results),
       Lists (CV scores)

  ── TECH STACK ───────────────────────────────────────
  Python 3.x | Scikit-learn | Pandas | NumPy
  Matplotlib | Seaborn | Streamlit | Joblib

  ── METRICS ──────────────────────────────────────────
  ~600 records | 90 days | 5 time periods | 7 days/week
  MAE, RMSE, R², MAPE | Cross-validation
    """)
    input("\nPress Enter to continue...")


def main():
    ensure_data()
    while True:
        choice = menu_main()
        actions = {
            '1': run_preprocessing,
            '2': run_analytics,
            '3': run_simulation,
            '4': run_training,
            '5': run_evaluation,
            '6': run_prediction,
            '7': run_full_pipeline,
            '8': about,
        }
        if choice == '9':
            print("\n👋 Thank you for using Canteen Queue Prediction System!\n")
            break
        elif choice in actions:
            actions[choice]()
        else:
            print("❌ Invalid option. Select 1–9.")
            input("Press Enter to continue...")


if __name__ == "__main__":
    main()
