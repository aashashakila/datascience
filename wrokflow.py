# app.py
# END-TO-END DATA SCIENCE WORKFLOW USING STREAMLIT

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

st.title("End-to-End Data Science Workflow App")

# -------------------------------
# 1. DATA LOADING
# -------------------------------
st.header("1. Upload Dataset")
file = st.file_uploader("/content/marks.txt", type=["csv"])

if file is not None:
    df = pd.read_csv(file)

    # -------------------------------
    # 2. DATA EXPLORATION (EDA)
    # -------------------------------
    st.header("2. Exploratory Data Analysis")
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Info")
    st.write(df.shape)
    st.write(df.dtypes)

    st.subheader("Statistical Summary")
    st.write(df.describe())

    # -------------------------------
    # 3. DATA CLEANING
    # -------------------------------
    st.header("3. Data Cleaning")

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    df = df.dropna()
    st.success("Missing values removed")

    # -------------------------------
    # 4. FEATURE & TARGET SELECTION
    # -------------------------------
    st.header("4. Feature Selection")

    target = st.selectbox("Select Target Column", df.columns)
    features = st.multiselect(
        "Select Feature Columns",
        [col for col in df.columns if col != target]
    )

    if len(features) > 0:
        X = df[features]
        y = df[target]

        # -------------------------------
        # 5. TRAIN-TEST SPLIT
        # -------------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # -------------------------------
        # 6. MODEL TRAINING
        # -------------------------------
        st.header("5. Model Training")

        model = LinearRegression()
        model.fit(X_train, y_train)
        st.success("Model trained successfully")

        # -------------------------------
        # 7. MODEL EVALUATION
        # -------------------------------
        st.header("6. Model Evaluation")

        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        st.write("Mean Squared Error:", mse)
        st.write("R2 Score:", r2)

        # -------------------------------
        # 8. PREDICTION (DEPLOYMENT)
        # -------------------------------
        st.header("7. Make Prediction")

        user_input = []
        for col in features:
            val = st.number_input(f"Enter {col}")
            user_input.append(val)

        if st.button("Predict"):
            result = model.predict([user_input])
            st.success(f"Prediction Output: {result[0]}")

else:
    st.info("Please upload a CSV file to continue")
