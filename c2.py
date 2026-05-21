import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="CO2 Emission Predictor", page_icon="🚗")

st.title("🚗 CO2 Emission Prediction App")

# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("co2_emission.csv")

df = load_data()

st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# -------------------------------
# Features & Target
# -------------------------------
X = df[["Engine_Size", "Vehicle_Weight", "Fuel_Consumption"]]
y = df["CO2_Emission"]

# -------------------------------
# Train Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Model Training
# -------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

st.write("### 📈 Model R² Score:", round(accuracy, 3))

# -------------------------------
# Visualization
# -------------------------------
st.subheader("📊 Engine Size vs CO2 Emission")

fig, ax = plt.subplots()
ax.scatter(df["Engine_Size"], df["CO2_Emission"])
ax.set_xlabel("Engine Size")
ax.set_ylabel("CO2 Emission")
ax.set_title("Engine Size vs CO2")

st.pyplot(fig)

# -------------------------------
# User Input Section
# -------------------------------
st.subheader("🔍 Predict CO2 Emission")

engine = st.number_input("Engine Size")
weight = st.number_input("Vehicle Weight")
fuel = st.number_input("Fuel Consumption")

if st.button("Predict CO2"):
    input_data = pd.DataFrame(
        [[engine, weight, fuel]],
        columns=["Engine_Size", "Vehicle_Weight", "Fuel_Consumption"]
    )
    
    prediction = model.predict(input_data)
    st.success(f"Estimated CO2 Emission: {round(prediction[0],2)} g/km")



    st.markdown(
    """
    <style>
    .stApp {
        background-image: url("https://img.freepik.com/free-vector/global-carbon-emission-vector-with-globe-background_53876-112085.jpg");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }
    </style>
    """,
    unsafe_allow_html=True
)