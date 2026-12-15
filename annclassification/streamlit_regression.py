
import streamlit as st
import numpy as np
import pickle
import tensorflow as tf

# Page configuration
st.set_page_config(
    page_title="Salary Prediction",
    page_icon="💰",
    layout="centered"
)

st.title("ANN Salary Prediction")
st.write("Predict salary using an Artificial Neural Network.")

# Load trained model and scaler
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("regression_model.h5")

    with open("regression_scaler.pkl", "rb") as file:
        scaler = pickle.load(file)

    return model, scaler

try:
    model, scaler = load_model()

    st.subheader("Enter Employee Details")

    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    experience = st.number_input(
        "Years of Experience",
        min_value=0,
        max_value=60,
        value=5
    )

    # Predict
    if st.button("Predict Salary"):
        input_data = np.array([[age, experience]])

        scaled_data = scaler.transform(input_data)

        prediction = model.predict(scaled_data, verbose=0)

        salary = float(prediction[0][0])

        st.success(f"Predicted Salary: ₹{salary:,.2f}")

except Exception as e:
    st.error(f"Unable to load regression model: {e}")
    st.info(
        "Check that regression_model.h5 and "
        "regression_scaler.pkl exist in this folder."
    )
