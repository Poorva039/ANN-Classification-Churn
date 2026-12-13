
import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Display title first
st.title('Customer Churn Prediction')

# Load model and preprocessing objects
try:
    model = tf.keras.models.load_model(BASE_DIR / 'model.h5')

    with open(BASE_DIR / 'label_encoder_gender.pkl', 'rb') as file:
        label_encoder_gender = pickle.load(file)

    with open(BASE_DIR / 'onehot_encoder_geo.pkl', 'rb') as file:
        onehot_encoder_geo = pickle.load(file)

    with open(BASE_DIR / 'scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)

    st.success("Model and preprocessing files loaded successfully!")

except Exception as e:
    st.error("Error loading model or preprocessing files:")
    st.exception(e)
    st.stop()


# User input
geography = st.selectbox(
    'Geography',
    onehot_encoder_geo.categories_[0]
)

gender = st.selectbox(
    'Gender',
    label_encoder_gender.classes_
)

age = st.slider('Age', 18, 92)
balance = st.number_input('Balance', min_value=0.0)
credit_score = st.number_input('Credit Score', min_value=0)
estimated_salary = st.number_input('Estimated Salary', min_value=0.0)
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])


# Prediction button
if st.button('Predict Churn'):

    input_data = pd.DataFrame({
        'CreditScore': [credit_score],
        'Gender': [label_encoder_gender.transform([gender])[0]],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_of_products],
        'HasCrCard': [has_cr_card],
        'IsActiveMember': [is_active_member],
        'EstimatedSalary': [estimated_salary]
    })

    # One-hot encoding Geography
    geo_encoded = onehot_encoder_geo.transform(
        [[geography]]
    ).toarray()

    geo_encoded_df = pd.DataFrame(
        geo_encoded,
        columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
    )

    # Combine features
    input_data = pd.concat(
        [input_data.reset_index(drop=True), geo_encoded_df],
        axis=1
    )

    try:
        # Match training feature order if available
        if hasattr(scaler, 'feature_names_in_'):
            input_data = input_data.reindex(
                columns=scaler.feature_names_in_,
                fill_value=0
            )

        # Scale input
        input_data_scaled = scaler.transform(input_data)

        # Predict
        prediction = model.predict(input_data_scaled)
        prediction_proba = prediction[0][0]

        st.subheader('Prediction Result')

        st.write(f'Churn Probability: {prediction_proba:.2%}')

        if prediction_proba > 0.5:
            st.error('The customer is likely to churn.')
        else:
            st.success('The customer is not likely to churn.')

    except Exception as e:
        st.error("Error during prediction:")
        st.exception(e)
