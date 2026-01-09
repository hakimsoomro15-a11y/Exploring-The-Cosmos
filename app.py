# ==========================================================
# 🌌 EXPLORING THE COSMOS
# Full Professional Data Science Web Application
# ==========================================================

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# ==========================================================
# ⚙️ PAGE CONFIGURATION
# ==========================================================
st.set_page_config(
    page_title="Exploring the Cosmos",
    page_icon="🌌",
    layout="wide"
)

# ==========================================================
# 🎨 COSMIC THEME & STYLING
# ==========================================================
st.markdown("""
<style>
body {
    background-image: url("https://images.unsplash.com/photo-1446776811953-b23d57bd21aa");
    background-size: cover;
}
.main {
    background-color: rgba(0, 0, 0, 0.80);
    padding: 20px;
}
h1, h2, h3 {
    color: #00d4ff;
}
.stButton>button {
    background-color: #00d4ff;
    color: black;
    border-radius: 12px;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# 🌠 APP HEADER
# ==========================================================
st.title("🌌 Exploring the Cosmos")
st.subheader("Asteroid Hazard • Exoplanet Detection • Galaxy Classification")

st.markdown("""
**Exploring the Cosmos** is a machine learning based astronomy application  
that analyzes real space datasets using data science techniques.
""")

# ==========================================================
# 📌 SIDEBAR NAVIGATION
# ==========================================================
menu = st.sidebar.radio(
    "🛰 Select Analysis Module",
    ["Asteroid Hazard Analysis", "Exoplanet Prediction", "Galaxy Classification"]
)

# ==========================================================
# 🪨 ASTEROID HAZARD ANALYSIS
# ==========================================================
if menu == "Asteroid Hazard Analysis":

    st.header("🪨 Asteroid Hazard Prediction")

    df = pd.read_csv("data/neo.csv")

    features = [
        'absolute_magnitude',
        'estimated_diameter_min',
        'estimated_diameter_max',
        'relative_velocity',
        'miss_distance'
    ]

    X = df[features]
    y = df['is_hazardous']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=120, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    st.success(f"🎯 Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    st.text("Classification Report")
    st.text(classification_report(y_test, y_pred))

    fig, ax = plt.subplots()
    sns.countplot(x=y, palette="rocket", ax=ax)
    ax.set_title("Asteroid Hazard Distribution")
    st.pyplot(fig)

# ==========================================================
# 🪐 EXOPLANET PREDICTION
# ==========================================================
elif menu == "Exoplanet Prediction":

    st.header("🪐 Exoplanet Detection")

    df = pd.read_csv("data/kepler.csv")
    df = df[df['koi_disposition'].isin(['CONFIRMED', 'FALSE POSITIVE'])]

    df['koi_disposition'] = df['koi_disposition'].map({
        'CONFIRMED': 1,
        'FALSE POSITIVE': 0
    })

    features = [
        'koi_period',
        'koi_duration',
        'koi_depth',
        'koi_prad',
        'koi_teq'
    ]

    X = df[features]
    y = df['koi_disposition']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    st.success(f"🎯 Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    st.text("Classification Report")
    st.text(classification_report(y_test, y_pred))

    fig, ax = plt.subplots()
    sns.histplot(df['koi_prad'], bins=30, kde=True, color="cyan", ax=ax)
    ax.set_title("Exoplanet Radius Distribution")
    st.pyplot(fig)

# ==========================================================
# 🌌 GALAXY CLASSIFICATION
# ==========================================================
else:

    st.header("🌌 Galaxy Classification")

    df = pd.read_csv("data/sdss.csv")

    features = ['u', 'g', 'r', 'i', 'z']
    X = df[features]
    y = df['class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    st.success(f"🎯 Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    st.text("Classification Report")
    st.text(classification_report(y_test, y_pred))

    fig, ax = plt.subplots()
    sns.countplot(x=y, palette="viridis", ax=ax)
    ax.set_title("Galaxy Class Distribution")
    st.pyplot(fig)

# ==========================================================
# 🚀 FOOTER
# ==========================================================
st.markdown("""
---
🛰 **Exploring the Cosmos**  
Machine Learning • Data Science • Astronomy  
""")
