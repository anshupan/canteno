"""
Canteen Data Generator
Generates realistic synthetic data for canteen queue prediction system
~600 records across 90 days
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_canteen_data(num_days=90, seed=42):
    """
    Generate realistic canteen queue data
    
    Args:
        num_days: Number of days to simulate
        seed: Random seed for reproducibility
    
    Returns:
        DataFrame with synthetic canteen data
    """
    np.random.seed(seed)
    
    records = []
    start_date = datetime(2024, 1, 1)
    
    # Base waiting times per time period (realistic canteen patterns)
    time_base_wait = {0: 4.0, 1: 7.5, 2: 14.0, 3: 6.5, 4: 9.0}
    
    # Day multiplier (weekends quieter for university canteen)
    day_multiplier = {
        'Monday': 1.1, 'Tuesday': 1.15, 'Wednesday': 1.2,
        'Thursday': 1.1, 'Friday': 1.05, 'Saturday': 0.6, 'Sunday': 0.5
    }
    
    # People per time slot base
    people_base = {0: 8, 1: 18, 2: 35, 3: 15, 4: 22}
    
    for day_num in range(num_days):
        current_date = start_date + timedelta(days=day_num)
        day_name = current_date.strftime('%A')
        
        # Number of time slots per day (5 periods, vary slightly)
        for time_period in range(5):
            # Skip some early morning / evening slots randomly
            if time_period == 0 and np.random.rand() < 0.3:
                continue
            if time_period == 4 and np.random.rand() < 0.2:
                continue
            
            # Observations per time slot (1-3 readings)
            num_obs = np.random.randint(1, 4)
            
            for obs in range(num_obs):
                # Number of people (realistic variation)
                base_people = people_base[time_period]
                day_mult = day_multiplier[day_name]
                people = max(1, int(np.random.normal(base_people * day_mult, base_people * 0.25)))
                people = min(people, 60)
                
                # Number of counters open
                if time_period == 2:  # Lunch - most counters open
                    counters = np.random.choice([3, 4, 5], p=[0.3, 0.4, 0.3])
                elif time_period in [0, 3]:  # Off-peak
                    counters = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
                else:
                    counters = np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2])
                
                # Order type (0=simple, 1=complex, 2=very complex)
                order_type = np.random.choice([0, 1, 2], p=[0.5, 0.35, 0.15])
                
                # Calculate waiting time with realistic factors
                base_wait = time_base_wait[time_period]
                wait = base_wait * day_mult
                wait += people * 0.3           # More people = longer wait
                wait -= counters * 1.5         # More counters = shorter wait
                wait += order_type * 2.0       # Complex orders add time
                wait += np.random.normal(0, 1.5)  # Random noise
                
                # Weekly trend: slightly increasing congestion over semester
                wait += day_num * 0.02
                
                # Ensure positive and realistic
                wait = max(1.0, min(wait, 45.0))
                
                records.append({
                    'date': current_date.strftime('%Y-%m-%d'),
                    'day_of_week': day_name,
                    'time_of_day': time_period,
                    'number_of_people': people,
                    'number_of_counters': counters,
                    'order_type': order_type,
                    'waiting_time': round(wait, 2)
                })
    
    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    print("Generating canteen queue data...")
    df = generate_canteen_data(num_days=90)
    
    os.makedirs('./data', exist_ok=True)
    df.to_csv('./data/canteen_data.csv', index=False)
    
    print(f"✓ Generated {len(df)} records")
    print(f"✓ Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"✓ Avg waiting time: {df['waiting_time'].mean():.2f} min")
    print(f"✓ Saved to ./data/canteen_data.csv")
    print(df.describe())
