import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# PAGE CONFIG + THEME
# =========================
st.set_page_config(
    page_title="NFL Player Performance Dashboard",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS (white headings, teal/blue accents) ---
st.markdown("""
<style>
    /* Background */
    .stApp {
        background-color: #111418;
        color: #e2e2e2;
        font-family: 'Inter', sans-serif;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1a1d21;
    }

    /* Headings */
    h1, h2, h3, h4 {
        color: #ffffff !important;
    }

    /* Buttons */
    div.stButton > button {
        background: linear-gradient(90deg, #00bfa5, #2196f3);
        color: white;
        font-weight: 600;
        border-radius: 8px;
        transition: 0.3s ease;
        border: none;
    }
    div.stButton > button:hover {
        transform: scale(1.05);
        background: linear-gradient(90deg, #26c6da, #42a5f5);
        color: white;
    }

    /* Metric styling */
    div[data-testid="stMetricValue"] {
        color: #26c6da !important;
        font-size: 34px !important;
        font-weight: 700;
        text-shadow: 0px 0px 8px #26c6da66;
    }

    /* Expander headers */
    div.streamlit-expanderHeader {
        background-color: #20252b;
        color: #26c6da;
        font-weight: 600;
        border-radius: 6px;
    }

    /* Table & Chart Styling */
    table { color: #ddd !important; }
    hr { border: 1px solid #2a2f36; }
</style>
""", unsafe_allow_html=True)


# =========================
# LOAD MODEL & DATA
# =========================
try:
    with open("nfl_gbt_model.pkl","rb") as f:
        model = pickle.load(f)
    with open("nfl_columns.pkl","rb") as f:
        columns = pickle.load(f)
    results = pd.read_csv("results.csv")
    X_test = pd.read_csv("X_test.csv")
except FileNotFoundError:
    st.error("🚨 Model files not found. Please train and save the model before running the app.")
    st.stop()


# =========================
# SIDEBAR
# =========================
st.sidebar.image("https://upload.wikimedia.org/wikipedia/en/a/a2/National_Football_League_logo.svg", width=130)
st.sidebar.markdown("<h3 style='color:#ffffff;'>🏈 NFL Dashboard</h3>", unsafe_allow_html=True)
page = st.sidebar.radio("Navigate", ["📊 Predict", "📈 Insights", "❓ Help & Guide"])


# =========================
# HELP PAGE
# =========================
if page == "❓ Help & Guide":
    st.title("ℹ️ Help & Guide")
    st.markdown("""
    ### 🎯 Purpose
    Predict a player's **next-game fantasy points** using past weekly stats.
    Model: **XGBoost (Gradient Boosted Trees)** trained on 2019–2024 NFL data.

    ### 📘 Field Definitions
    | Field | Description |
    |--------|-------------|
    | **Passing Yards** | Yards gained by throwing the ball |
    | **Rushing Yards** | Yards gained by running |
    | **Receiving Yards** | Yards gained from catches |
    | **Passing TDs** | Touchdowns thrown |
    | **Rushing TDs** | Touchdowns scored by running |
    | **Receiving TDs** | Touchdowns scored by catching |
    | **Interceptions** | Passes intercepted by defense |
    | **Fumbles** | Times player lost control of the ball |
    | **Position** | QB = Quarterback, RB = Running Back, WR = Wide Receiver, TE = Tight End |

    ### ⚙️ How to Use
    1. Go to **📊 Predict** tab
    2. Enter player stats + position
    3. Click **🚀 Predict Fantasy Points**
    4. Explore results and **📈 Insights**

    ### 💬 Tips
    - Start with realistic stats: QBs ~250 yds, 2 TDs; RBs ~80 yds, 1 TD.
    - Use Insights to understand feature influence.
    """)
    st.success("You're all set! Move to the 📊 Predict tab to start experimenting ⚡")


# =========================
# PREDICT PAGE
# =========================
elif page == "📊 Predict":
    st.title("🎯 Predict Player Fantasy Points")
    st.caption("Enter player stats to predict next-game fantasy performance.")

    col1, col2 = st.columns(2)
    with col1:
        passing_yards = st.number_input("Passing Yards", 0, 600, 250)
        rushing_yards = st.number_input("Rushing Yards", 0, 300, 40)
        receiving_yards = st.number_input("Receiving Yards", 0, 300, 50)
        interceptions = st.slider("Interceptions", 0, 5, 0)
    with col2:
        passing_tds = st.slider("Passing TDs", 0, 6, 1)
        rushing_tds = st.slider("Rushing TDs", 0, 6, 0)
        receiving_tds = st.slider("Receiving TDs", 0, 6, 1)
        fumbles = st.slider("Fumbles", 0, 5, 0)

    position = st.selectbox("Position", ["QB", "RB", "WR", "TE"])

    # Prepare input
    input_dict = {
        "season":2024, "week":5,
        "passing_yards":passing_yards, "rushing_yards":rushing_yards,
        "receiving_yards":receiving_yards, "passing_tds":passing_tds,
        "rushing_tds":rushing_tds, "receiving_tds":receiving_tds,
        "interceptions":interceptions, "fumbles":fumbles,
        "fantasy_points_ppr":0
    }
    for pos in ["QB", "RB", "WR", "TE"]:
        input_dict[f"position_{pos}"] = 1 if pos == position else 0
    for col in columns:
        if col not in input_dict:
            input_dict[col] = 0
    row = pd.DataFrame([input_dict])[columns]

    st.markdown("---")

    predict_col, help_col = st.columns([3,1])
    with predict_col:
        if st.button("🚀 Predict Fantasy Points"):
            pred = model.predict(row)[0]
            st.balloons()
            st.metric(label="Predicted Fantasy Points 🏆", value=f"{pred:.2f}")
    with help_col:
        with st.expander("🆘 Quick Help"):
            st.markdown("""
            - **Passing Yards:** yards thrown
            - **Rushing Yards:** yards gained
            - **Receiving TDs:** touchdowns from catches
            - **Turnovers:** interceptions/fumbles
            - *(See full Guide tab for more)*
            """)


# =========================
# INSIGHTS PAGE
# =========================
elif page == "📈 Insights":
    st.title("📊 Model Insights & Performance")
    col1, col2 = st.columns(2)

    # Feature Importance
    with col1:
        st.subheader("🏅 Feature Importance")
        try:
            importance = pd.DataFrame({
                "feature": columns,
                "importance": model.feature_importances_
            }).sort_values("importance", ascending=False).head(10)

            fig, ax = plt.subplots(figsize=(6,4))
            sns.barplot(y="feature", x="importance", data=importance, ax=ax, palette="crest")
            ax.set_title("Top 10 Predictive Features", fontsize=13, color="white")
            ax.set_xlabel("Importance Score")
            ax.set_ylabel("Feature")
            st.pyplot(fig)
        except AttributeError:
            st.warning("⚠️ Feature importance unavailable for this model type.")

    # Actual vs Predicted
    with col2:
        st.subheader("⚡ Actual vs Predicted Fantasy Points")
        fig2, ax2 = plt.subplots(figsize=(6,4))
        sns.scatterplot(x="y_test", y="y_pred", data=results, alpha=0.5, color="#26c6da")
        ax2.plot([results.y_test.min(), results.y_test.max()],
                 [results.y_test.min(), results.y_test.max()],
                 '--', color='#42a5f5', lw=2)
        ax2.set_xlabel("Actual")
        ax2.set_ylabel("Predicted")
        ax2.set_title("Model Accuracy", fontsize=13, color="white")
        st.pyplot(fig2)

    st.info("""
    🧩 **Interpretation**
    - **Passing Yards**, **Touchdowns**, and **Rushing Yards** are the strongest predictors.
    - Model captures realistic patterns; underpredicts rare breakout games.
    """)

st.markdown("---")
st.caption("✨ Built by Sphoorthy Selvaraj | University at Buffalo | MS CS 2025 · Powered by XGBoost + Streamlit")
