# 🏈 NFL Player Performance Predictor

An interactive **Streamlit dashboard** that predicts an NFL player's next-game fantasy score using **Gradient Boosted Trees (XGBoost)** trained on 2019–2024 weekly stats from `nfl_data_py`.

---

## 🚀 Features
- Predict player fantasy points from game stats (passing, rushing, receiving, etc.)
- View feature importance & actual vs predicted plots
- Built-in Help & Guide page
- Modern dark theme with responsive design

---

## 🧠 Model
- **Algorithm:** XGBoost Regressor (Gradient Boosted Trees)
- **Training Data:** 2019–2024 NFL Weekly Stats
- **Target:** Next week’s fantasy points (PPR)

---

## 🧰 Tech Stack
- Python 3.10+
- Streamlit
- XGBoost
- Pandas, NumPy, Seaborn, Matplotlib
- nfl_data_py

---

## 📦 Installation
```bash
git clone https://github.com/<your-username>/nfl-performance-predictor.git
cd nfl-performance-predictor
pip install -r requirements.txt
streamlit run app.py
ß