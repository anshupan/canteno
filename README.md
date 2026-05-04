# 🍽️ Canteen Queue Prediction System
### Master's Mini Project — 3 Member Team

---

## 📋 Project Overview

A complete ML + Data Mining + DSA system to predict canteen queue waiting times, 
discover patterns, and simulate queue operations.

---

## 👥 Team Responsibilities

### Member 1 — Data Preprocessing (`src/preprocess.py`)
- Data loading & validation
- Missing value handling (median/mode strategy — Dictionary DSA)
- IQR-based outlier removal
- Feature encoding (label encoding — Dictionary DSA)
- Exploratory Data Analysis (6-chart overview)
- Correlation matrix & feature-target analysis

### Member 2 — Data Mining & Queue Simulation (`src/features.py`, `src/queue_simulation.py`)
- Peak hour & busiest day analysis (Sorting DSA)
- **K-Means Clustering** — 4 distinct queue behaviour profiles
- **Association Pattern Mining** — Apriori-inspired co-occurrence analysis
- Trend analysis + Day×Time heatmap
- Smart recommendation engine
- **Queue Simulation** using:
  - FIFO Queue (`deque`) — standard customers
  - Priority Queue (`heapq`) — VIP / express lane
  - Linked List — service event chain
  - Graph (adjacency) — counter load balancing
  - Stack — assignment history

### Member 3 — Machine Learning (`src/train.py`, `src/evaluate.py`)
- **4 ML Models**: Linear Regression, Ridge, Decision Tree, Random Forest, Gradient Boosting
- **5-Fold Cross Validation** for robust evaluation
- **GridSearchCV** hyperparameter tuning (RF + GBM)
- Feature importance analysis (Sorting DSA)
- Learning curve analysis
- Residual analysis + error distribution
- Sensitivity analysis (counters vs wait time)
- Metrics: MAE, RMSE, R², MAPE

---

## 📁 Project Structure

```
canteen_queue_system/
├── app.py                  # Streamlit web app (5 tabs)
├── main.py                 # CLI interface
├── generate_data.py        # Synthetic data generator (~600 records)
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── preprocess.py       # Member 1
│   ├── features.py         # Member 2 (data mining)
│   ├── queue_simulation.py # Member 2 (DSA simulation)
│   ├── train.py            # Member 3 (ML training)
│   ├── evaluate.py         # Member 3 (evaluation)
│   └── predict.py          # Prediction interface
├── data/                   # Auto-generated
├── model/                  # Saved models (auto-generated)
└── plots/                  # Output plots (auto-generated)
```

---

## 🚀 Setup & Running

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Streamlit Web App (recommended)
```bash
streamlit run app.py
```

### 3. Run CLI Interface
```bash
python main.py
```

### 4. Run individual modules
```bash
python src/preprocess.py      # Member 1 — EDA
python src/features.py        # Member 2 — Data mining
python src/queue_simulation.py # Member 2 — DSA simulation
python src/train.py           # Member 3 — Train models
python src/evaluate.py        # Member 3 — Evaluate models
```

---

## 📊 Features

| Feature | Details |
|---|---|
| Dataset | ~600 synthetic records, 90 days |
| ML Models | Linear Regression, Ridge, Decision Tree, Random Forest, Gradient Boosting |
| Validation | 5-Fold Cross Validation + GridSearchCV |
| Metrics | MAE, RMSE, R², MAPE |
| Clustering | K-Means (4 queue profiles) |
| Pattern Mining | Association rules (support/confidence) |
| DSA Simulation | FIFO, Priority Queue, Linked List, Graph, Stack |
| Plots | 10+ auto-generated visualizations |
| Interface | Streamlit web app + CLI |

---

## 🔬 DSA Concepts Used

| Concept | Where Used |
|---|---|
| Arrays / Lists | Feature vectors, CV score lists |
| Dictionaries | Day encoding, model results, strategy maps |
| Sorting | Peak ranking, model comparison, feature importance |
| Searching | Pattern mining, counter selection (graph BFS) |
| Queue (FIFO) | Standard customer queue (`deque`) |
| Priority Queue | VIP customers (`heapq`) |
| Linked List | Service event chain |
| Graph | Counter network (adjacency list, load balancing) |
| Stack | Assignment history (undo support) |

---

## 📈 Sample Results

- **Best Model**: Random Forest (tuned via GridSearchCV)
- **Avg MAE**: ~2–3 minutes
- **R² Score**: ~0.85–0.92
- **Peak Time**: Lunch (12–2 PM)
- **Busiest Day**: Wednesday/Thursday
- **Optimal Counters**: 3–4 during lunch

---

## 🛠️ Tech Stack

- **Python 3.x**
- **Scikit-learn** — ML models, CV, GridSearch
- **Pandas & NumPy** — Data processing
- **Matplotlib & Seaborn** — Visualizations
- **Streamlit** — Web interface
- **Joblib** — Model persistence
