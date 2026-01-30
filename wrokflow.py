import pandas as pd

df = pd.read_csv("data.csv")
df.head()
df.shape
df.info()
df.describe()
df.isnull().sum()

df = df.dropna()   # simple method
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['category'] = le.fit_transform(df['category'])
X = df.drop("target", axis=1)
y = df["target"]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
from sklearn.metrics import mean_squared_error, r2_score

y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Dummy training (example)
X = np.array([[1,2],[2,3],[3,4],[4,5]])
y = np.array([10,20,30,40])

model = LinearRegression()
model.fit(X, y)

st.title("Data Science Prediction App")

a = st.number_input("Enter Feature 1")
b = st.number_input("Enter Feature 2")

if st.button("Predict"):
    result = model.predict([[a, b]])
    st.success(f"Prediction Output: {result[0]}")
