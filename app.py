import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

# MEMUAT MODEL DAN OBJECT PRE-PROCESSING

# Batas BMI (dari training set)
LOWER_BOUND_BMI = 21.234750000000002 
UPPER_BOUND_BMI = 40.61724999999999 

FEATURE_COLS = [
    'age', 'children', 'bmi_clean', 'sex_male', 
    'smoker_yes', 'region_northwest', 'region_southeast', 'region_southwest'
]

@st.cache_resource
def load_model():
    model = joblib.load('insurance_model.pkl')
    return model

model = load_model()

# DESAIN ANTARMUKA STREAMLIT
st.title("💰 Prediksi Biaya Asuransi Kesehatan")
st.markdown("Aplikasi berbasis Machine Learning untuk memprediksi biaya asuransi menggunakan **RandomForestRegressor**.")

# Input dari User
st.header("Masukkan Data Anda")

col1, col2 = st.columns(2)
age = col1.slider("Usia (Age)", 18, 65, 30)
bmi = col2.number_input("Indeks Massa Tubuh (BMI)", 15.0, 55.0, 25.0, step=0.1)

col3, col4 = st.columns(2)
children = col3.selectbox("Jumlah Anak (Children)", (0, 1, 2, 3, 4, 5))
sex = col4.selectbox("Jenis Kelamin (Sex)", ('female', 'male'))

col5, col6 = st.columns(2)
smoker = col5.selectbox("Status Perokok (Smoker)", ('no', 'yes'))
region = col6.selectbox("Wilayah (Region)", ('northeast', 'northwest', 'southeast', 'southwest'))


# LOGIKA PREDIKSI
if st.button("Hitung Prediksi Biaya"):
    
    data_input = pd.DataFrame({
        'age': [age],
        'bmi': [bmi],
        'children': [children],
        'sex': [sex],
        'smoker': [smoker],
        'region': [region]
    })

    # Preprocessing Data Input
    
    # a. BMI Cleaning (Clamping)
    data_input['bmi_clean'] = np.clip(data_input['bmi'], LOWER_BOUND_BMI, UPPER_BOUND_BMI)
    data_input = data_input.drop('bmi', axis=1)
    
    # b. One-Hot Encoding (OHE)
    data_input_encoded = pd.get_dummies(data_input, columns=['sex', 'smoker', 'region'], drop_first=True)
    
    # c. Penyesuaian Kolom
    final_input = pd.DataFrame(0, index=[0], columns=FEATURE_COLS)
    for col in data_input_encoded.columns:
        if col in FEATURE_COLS:
            final_input[col] = data_input_encoded[col]

    # Prediksi
    # Prediksi dilakukan pada data log-transformed, seperti saat training
    prediction_log = model.predict(final_input)
    
    # Invers transform (expm1) untuk mendapatkan nilai asli
    prediction = np.expm1(prediction_log)[0] 
    
    # Tampilkan Hasil
    st.success(f"**Hasil Prediksi Biaya Asuransi Anda adalah:**")
    st.balloons()
    st.metric("Biaya Asuransi (Charges)", f"${prediction:,.2f}")
    st.caption("Prediksi ini adalah estimasi dan dapat bervariasi.")