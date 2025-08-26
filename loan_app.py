import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------
# Load saved objects
# ---------------------------
with open("loan_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# LabelEncoders
with open("le_gender.pkl", "rb") as file:
    le_gender = pickle.load(file)
with open("le_married.pkl", "rb") as file:
    le_married = pickle.load(file)
with open("le_education.pkl", "rb") as file:
    le_education = pickle.load(file)
with open("le_selfemployed.pkl", "rb") as file:
    le_selfemployed = pickle.load(file)

# ---------------------------
# App Layout
# ---------------------------
st.set_page_config(page_title="Loan Prediction App", page_icon="🏦", layout="wide")

st.title("🏦 Loan Prediction App")
st.write("A simple ML-powered app to predict whether a loan will be approved.")

# Tabs
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Insights", "ℹ️ About"])

# ---------------------------
# Tab 1: Prediction
# ---------------------------
with tab1:
    st.sidebar.header("Applicant Details")

    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    married = st.sidebar.selectbox("Married", ["Yes", "No"])
    dependents = st.sidebar.number_input("Number of Dependents", min_value=0, max_value=5, value=0)
    education = st.sidebar.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.sidebar.selectbox("Self Employed", ["Yes", "No"])
    applicant_income = st.sidebar.number_input("Applicant Income", min_value=0, value=5000)
    coapplicant_income = st.sidebar.number_input("Coapplicant Income", min_value=0, value=0)
    loan_amount = st.sidebar.number_input("Loan Amount", min_value=0, value=100)
    loan_term = st.sidebar.number_input("Loan Term (in months)", min_value=12, value=360)
    credit_history = st.sidebar.selectbox("Credit History", [1, 0])
    property_area = st.sidebar.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    # Encode categorical values
    gender_encoded = le_gender.transform([gender])[0]
    married_encoded = le_married.transform([married])[0]
    education_encoded = le_education.transform([education])[0]
    self_employed_encoded = le_selfemployed.transform([self_employed])[0]

    # One-hot encoding for Property_Area
    if property_area == "Urban":
        property_area_1, property_area_2 = 0, 0
    elif property_area == "Semiurban":
        property_area_1, property_area_2 = 1, 0
    else:  # Rural
        property_area_1, property_area_2 = 0, 1

    # Combine features
    input_features = np.array([[
        gender_encoded,
        married_encoded,
        dependents,
        education_encoded,
        self_employed_encoded,
        applicant_income,
        coapplicant_income,
        loan_amount,
        loan_term,
        credit_history,
        property_area_1,
        property_area_2
    ]])

    # Scale numeric features
    input_features[:, 5:9] = scaler.transform(input_features[:, 5:9])

    # Prediction
    if st.button("Predict Loan Status"):
        prediction = model.predict(input_features)[0]
        probability = model.predict_proba(input_features)[0][prediction]

        result = "✅ Loan Approved" if prediction == 1 else "❌ Loan Not Approved"
        color = "green" if prediction == 1 else "red"

        st.markdown(
            f"""
            <div style="padding:20px;border-radius:10px;background-color:#f9f9f9;
                        border:2px solid {color};text-align:center">
                <h2 style="color:{color}">{result}</h2>
                <h4>Confidence: {probability*100:.2f}%</h4>
            </div>
            """, unsafe_allow_html=True
        )

# ---------------------------
# Tab 2: Insights
# ---------------------------
with tab2:
    st.subheader("📊 Feature Importance (Logistic Regression Coefficients)")
    feature_names = [
        "Gender", "Married", "Dependents", "Education", "Self_Employed",
        "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
        "Credit_History", "Property_Area_1", "Property_Area_2"
    ]
    coefficients = model.coef_[0]

    coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients
    }).sort_values(by="Coefficient", key=abs, ascending=False)

    st.dataframe(coef_df, use_container_width=True)

    # Plot bar chart
    fig, ax = plt.subplots(figsize=(8,5))
    coef_df.plot(kind="bar", x="Feature", y="Coefficient", ax=ax, legend=False, color="teal")
    plt.title("Feature Importance (Coefficients)")
    st.pyplot(fig)

# ---------------------------
# Tab 3: About
# ---------------------------
with tab3:
    st.markdown("""
    ### ℹ️ About this App
    - **Dataset**: Loan Prediction Dataset  
    - **Model Used**: Logistic Regression  
    - **Preprocessing**: Handling missing values, Label Encoding, One-Hot Encoding, Feature Scaling  
    - **Features Used**:  
      - Gender, Married, Dependents, Education, Self_Employed  
      - ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term  
      - Credit_History, Property_Area (encoded)  
    
    ✅ Built with **Streamlit** and **Scikit-learn**
    """)
