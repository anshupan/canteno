#!/usr/bin/env python3
"""
Complete System Test — Canteen Queue Prediction System
Tests all components across all 3 members' work.
Run: python test_system.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def banner(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def test_imports():
    banner("TEST 1: Imports")
    modules = ['pandas','numpy','sklearn','matplotlib','seaborn','streamlit','joblib']
    failed = []
    for m in modules:
        try:
            __import__(m)
            print(f"  ✓ {m}")
        except ImportError:
            print(f"  ✗ {m} — MISSING")
            failed.append(m)
    return len(failed) == 0, failed


def test_data_generation():
    banner("TEST 2: Data Generation")
    try:
        from generate_data import generate_canteen_data
        os.makedirs('./data', exist_ok=True)
        df = generate_canteen_data(num_days=30)
        df.to_csv('./data/canteen_data.csv', index=False)
        assert len(df) > 100, "Too few records"
        print(f"  ✓ Generated {len(df)} records")
        print(f"  ✓ Columns: {list(df.columns)}")
        return True, None
    except Exception as e:
        print(f"  ✗ {e}")
        return False, str(e)


def test_preprocessing():
    banner("TEST 3: Preprocessing (Member 1)")
    try:
        from src.preprocess import preprocess_data
        df = preprocess_data('./data/canteen_data.csv')
        assert 'day_encoded' in df.columns
        assert df.isnull().sum().sum() == 0
        print(f"  ✓ Shape: {df.shape}")
        print(f"  ✓ No nulls: confirmed")
        print(f"  ✓ day_encoded: present")
        return True, None
    except Exception as e:
        print(f"  ✗ {e}")
        return False, str(e)


def test_data_mining():
    banner("TEST 4: Data Mining (Member 2)")
    try:
        from src.preprocess import preprocess_data
        from src.features import (get_peak_hours, get_busiest_days,
                                   get_daily_statistics, get_recommendations,
                                   cluster_queue_profiles, mine_association_patterns)
        df = preprocess_data('./data/canteen_data.csv')

        peak = get_peak_hours(df)
        assert len(peak) > 0
        print(f"  ✓ Peak hours: {len(peak)} periods")

        busy = get_busiest_days(df)
        assert len(busy) > 0
        print(f"  ✓ Busiest days: {len(busy)} days")

        df_c, cluster_sum = cluster_queue_profiles(df, save_plots=False)
        assert 'cluster' in df_c.columns
        print(f"  ✓ K-Means clustering: {len(cluster_sum)} clusters")

        patterns = mine_association_patterns(df)
        assert len(patterns) > 0
        print(f"  ✓ Association patterns: {len(patterns)} found")

        recs = get_recommendations(df)
        print(f"  ✓ Recommendations: {len(recs)} generated")
        return True, None
    except Exception as e:
        print(f"  ✗ {e}")
        return False, str(e)


def test_queue_simulation():
    banner("TEST 5: Queue Simulation DSA (Member 2)")
    try:
        from src.queue_simulation import CanteenQueue, run_queue_simulation
        q = CanteenQueue(num_counters=3, vip_ratio=0.1)
        stats = q.simulate(num_customers=30, seed=42)
        assert stats['total_customers'] == 30
        assert 'vip_customers' in stats
        assert 'counter_distribution' in stats
        print(f"  ✓ FIFO + Priority Queue: {stats['total_customers']} processed")
        print(f"  ✓ VIP customers: {stats['vip_customers']}")
        print(f"  ✓ Avg wait: {stats['avg_waiting_time']:.2f} min")
        print(f"  ✓ Counter distribution (Graph): {stats['counter_distribution']}")

        # Test linked list traversal
        events = q.traverse_events()
        assert len(events) == 30
        print(f"  ✓ Linked list: {len(events)} events")

        # Test stack
        assignment = q.pop_last_assignment()
        assert assignment is not None
        print(f"  ✓ Stack (undo): popped {assignment}")
        return True, None
    except Exception as e:
        print(f"  ✗ {e}")
        return False, str(e)


def test_training():
    banner("TEST 6: ML Model Training (Member 3)")
    try:
        from src.train import train_models
        results = train_models('./data/canteen_data.csv')
        assert 'lr_model' in results
        assert 'rf_model' in results
        assert 'gbm_model' in results
        assert 'dt_model' in results
        assert 'cv_results' in results
        print(f"  ✓ 4 models trained")
        print(f"  ✓ Cross-validation: {len(results['cv_results'])} models evaluated")
        print(f"  ✓ Features: {results['feature_names']}")
        return True, results
    except Exception as e:
        print(f"  ✗ {e}")
        return False, str(e)


def test_evaluation(training_results=None):
    banner("TEST 7: Model Evaluation (Member 3)")
    try:
        if training_results is None:
            from src.train import train_models
            training_results = train_models('./data/canteen_data.csv')
        from src.evaluate import evaluate_all_models
        eval_res = evaluate_all_models(training_results)
        assert len(eval_res) == 4
        best = max(eval_res.values(), key=lambda x: x['R2'])
        print(f"  ✓ 4 models evaluated")
        print(f"  ✓ Best R²: {best['R2']:.4f}")
        print(f"  ✓ Best MAE: {best['MAE']:.3f} min")
        return True, None
    except Exception as e:
        print(f"  ✗ {e}")
        return False, str(e)


def test_prediction():
    banner("TEST 8: Prediction System")
    try:
        from src.predict import predict_and_recommend, predict_all_models
        result = predict_and_recommend(20, 2, 1, 3, 1, 'Random Forest')
        assert result is not None
        assert 'predicted_time' in result
        assert 'all_model_predictions' in result
        print(f"  ✓ Predicted wait: {result['predicted_time']} min")
        print(f"  ✓ Recommendation: {result['recommendation']}")
        print(f"  ✓ All model predictions: {len(result['all_model_predictions'])} models")
        return True, None
    except Exception as e:
        print(f"  ✗ {e}")
        return False, str(e)


def run_all_tests():
    print("\n")
    print("╔" + "═"*58 + "╗")
    print("║" + "  🍽️  CANTEEN QUEUE SYSTEM — FULL TEST SUITE  ".center(58) + "║")
    print("╚" + "═"*58 + "╝")

    results = []
    training_results = None

    tests = [
        ("Imports",           test_imports,        []),
        ("Data Generation",   test_data_generation,[]),
        ("Preprocessing",     test_preprocessing,  []),
        ("Data Mining",       test_data_mining,    []),
        ("Queue Simulation",  test_queue_simulation,[]),
        ("Model Training",    test_training,       []),
    ]

    for name, func, args in tests:
        try:
            out = func(*args)
            if isinstance(out, tuple):
                passed = out[0]
                if name == "Model Training" and passed and out[1] is not True:
                    training_results = out[1]
            else:
                passed = out
            results.append((name, passed))
        except Exception as e:
            results.append((name, False))

    # Evaluation & prediction use trained models
    for name, func in [("Evaluation", test_evaluation), ("Prediction", test_prediction)]:
        try:
            passed, _ = func(training_results) if name == "Evaluation" else func()
            results.append((name, passed))
        except Exception as e:
            results.append((name, False))

    # Summary
    banner("TEST SUMMARY")
    passed_count = sum(1 for _, p in results if p)
    total = len(results)

    for name, passed in results:
        icon = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {icon} | {name}")

    print(f"\n{'='*60}")
    print(f"  Results: {passed_count}/{total} tests passed")

    if passed_count == total:
        print("\n  ✅ ALL TESTS PASSED — System is ready!")
        print("\n  Run options:")
        print("    streamlit run app.py    → Web interface")
        print("    python main.py          → CLI interface")
    else:
        failed = total - passed_count
        print(f"\n  ⚠️  {failed} test(s) failed. Check errors above.")
    print()

    return passed_count == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
