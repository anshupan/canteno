"""
Prediction Module
Load trained models and make predictions with recommendations.
Supports all 4 trained models.
"""

import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

MODEL_FILES = {
    'Random Forest':     './model/random_forest_model.pkl',
    'Gradient Boosting': './model/gradient_boosting_model.pkl',
    'Decision Tree':     './model/decision_tree_model.pkl',
    'Linear Regression': './model/linear_regression_model.pkl',
}

TIME_NAMES = {
    0: "Early Morning (6–9 AM)",
    1: "Morning (9–12 PM)",
    2: "Lunch (12–2 PM)",
    3: "Afternoon (2–5 PM)",
    4: "Evening (5–9 PM)"
}

DAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
ORDER_NAMES = ['Simple', 'Complex', 'Very Complex']


def load_models():
    """
    Load all available trained models.

    Returns:
        dict of model_name -> loaded model (or None if not found)
    """
    loaded = {}
    for name, path in MODEL_FILES.items():
        if os.path.exists(path):
            loaded[name] = joblib.load(path)
        else:
            loaded[name] = None
    return loaded


def build_feature_vector(number_of_people, time_of_day, day_of_week,
                         number_of_counters, order_type):
    """
    Build the 11-feature input vector used during training.

    Returns:
        numpy array shape (1, 11)
    """
    is_rush_hour      = 1 if time_of_day == 2 else 0
    is_weekend        = 1 if day_of_week > 4 else 0
    people_per_counter = number_of_people / number_of_counters
    service_load      = number_of_people * (order_type + 1)
    counter_efficiency = number_of_counters / (number_of_people + 1)
    peak_combo        = 1 if (time_of_day == 2 and day_of_week < 5) else 0

    return np.array([[
        number_of_people, time_of_day, day_of_week,
        number_of_counters, order_type,
        is_rush_hour, is_weekend,
        people_per_counter, service_load,
        counter_efficiency, peak_combo
    ]])


def predict_waiting_time(number_of_people, time_of_day, day_of_week,
                         number_of_counters, order_type, model_name='Random Forest'):
    """
    Predict waiting time using specified model.

    Args:
        number_of_people: People in queue (1–60)
        time_of_day: 0–4
        day_of_week: 0–6 (Monday=0)
        number_of_counters: 1–6
        order_type: 0–2
        model_name: Model to use

    Returns:
        Predicted wait time in minutes (float)
    """
    models = load_models()
    model = models.get(model_name)

    if model is None:
        # Fallback to any available model
        for name, m in models.items():
            if m is not None:
                model = m
                model_name = name
                break

    if model is None:
        print("❌ No trained models found. Run train.py first.")
        return None

    features = build_feature_vector(number_of_people, time_of_day,
                                     day_of_week, number_of_counters, order_type)
    prediction = model.predict(features)[0]
    return max(1.0, round(float(prediction), 2))


def predict_all_models(number_of_people, time_of_day, day_of_week,
                       number_of_counters, order_type):
    """
    Get predictions from all 4 models for comparison.

    Returns:
        dict of model_name -> predicted_time
    """
    models = load_models()
    features = build_feature_vector(number_of_people, time_of_day,
                                     day_of_week, number_of_counters, order_type)
    predictions = {}
    for name, model in models.items():
        if model is not None:
            pred = model.predict(features)[0]
            predictions[name] = max(1.0, round(float(pred), 2))
    return predictions


def get_recommendation(predicted_time):
    """Generate recommendation text based on predicted wait."""
    if predicted_time < 5:
        return "✅ Very short wait — great time to visit!"
    elif predicted_time < 10:
        return "✅ Short wait — acceptable time to visit"
    elif predicted_time < 15:
        return "⚠️  Moderate wait — you may want to wait a bit"
    elif predicted_time < 20:
        return "⚠️  Long wait — consider coming back later"
    else:
        return "❌ Very long wait — come back at a quieter time"


def predict_and_recommend(number_of_people, time_of_day, day_of_week,
                          number_of_counters, order_type, model_name='Random Forest'):
    """
    Full prediction with recommendation and multi-model comparison.

    Returns:
        dict with all prediction info
    """
    predicted_time = predict_waiting_time(
        number_of_people, time_of_day, day_of_week,
        number_of_counters, order_type, model_name
    )

    if predicted_time is None:
        return None

    all_predictions = predict_all_models(
        number_of_people, time_of_day, day_of_week,
        number_of_counters, order_type
    )

    return {
        'predicted_time': predicted_time,
        'model_used': model_name,
        'recommendation': get_recommendation(predicted_time),
        'all_model_predictions': all_predictions,
        'details': {
            'number_of_people': number_of_people,
            'time_period': TIME_NAMES.get(time_of_day, 'Unknown'),
            'day': DAY_NAMES[day_of_week] if 0 <= day_of_week < 7 else 'Unknown',
            'counters': number_of_counters,
            'order_type': ORDER_NAMES[order_type] if 0 <= order_type < 3 else 'Unknown'
        }
    }


if __name__ == "__main__":
    result = predict_and_recommend(
        number_of_people=25,
        time_of_day=2,
        day_of_week=2,
        number_of_counters=3,
        order_type=1
    )

    if result:
        print(f"\n✓ Predicted wait: {result['predicted_time']} min")
        print(f"✓ {result['recommendation']}")
        print("\nAll model predictions:")
        for m, p in result['all_model_predictions'].items():
            print(f"  {m:<25}: {p:.2f} min")
