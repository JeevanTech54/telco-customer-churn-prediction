import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load('model.pkl')

st.set_page_config(page_title='Telco Churn Predictor', page_icon='📉', layout='centered')

st.title('📉 Telco Customer Churn Prediction')
st.markdown('Enter customer details and predict churn probability.')

# Input fields
gender = st.selectbox('Gender', ['Male', 'Female'])
senior = st.selectbox('Senior Citizen', [0, 1])
partner = st.selectbox('Partner', ['Yes', 'No'])
dependents = st.selectbox('Dependents', ['Yes', 'No'])
tenure = st.slider('Tenure (Months)', 1, 72, 12)
phone_service = st.selectbox('Phone Service', ['Yes', 'No'])
multiple_lines = st.selectbox('Multiple Lines', ['Yes', 'No', 'No phone service'])
internet_service = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
online_security = st.selectbox('Online Security', ['Yes', 'No', 'No internet service'])
online_backup = st.selectbox('Online Backup', ['Yes', 'No', 'No internet service'])
device_protection = st.selectbox('Device Protection', ['Yes', 'No', 'No internet service'])
tech_support = st.selectbox('Tech Support', ['Yes', 'No', 'No internet service'])
streaming_tv = st.selectbox('Streaming TV', ['Yes', 'No', 'No internet service'])
streaming_movies = st.selectbox('Streaming Movies', ['Yes', 'No', 'No internet service'])
contract = st.selectbox('Contract', ['Month-to-month', 'One year', 'Two year'])
paperless = st.selectbox('Paperless Billing', ['Yes', 'No'])
payment_method = st.selectbox(
    'Payment Method',
    ['Electronic check', 'Mailed check',
     'Bank transfer (automatic)', 'Credit card (automatic)']
)
monthly_charges = st.number_input('Monthly Charges', 18.0, 120.0, 70.0)
total_charges = st.number_input('Total Charges', 18.0, 9000.0, 1000.0)

# Prediction
if st.button('Predict Churn'):

    input_df = pd.DataFrame({
        'gender': [gender],
        'SeniorCitizen': [senior],
        'Partner': [partner],
        'Dependents': [dependents],
        'tenure': [tenure],
        'PhoneService': [phone_service],
        'MultipleLines': [multiple_lines],
        'InternetService': [internet_service],
        'OnlineSecurity': [online_security],
        'OnlineBackup': [online_backup],
        'DeviceProtection': [device_protection],
        'TechSupport': [tech_support],
        'StreamingTV': [streaming_tv],
        'StreamingMovies': [streaming_movies],
        'Contract': [contract],
        'PaperlessBilling': [paperless],
        'PaymentMethod': [payment_method],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges]
    })

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0, 1]

    st.subheader('Prediction Result')

    if prediction == 1:
        st.error(f'⚠️ Customer is likely to churn (Probability: {probability:.2%})')
    else:
        st.success(f'✅ Customer is likely to stay (Probability of churn: {probability:.2%})')