# 🏦 Loan Prediction App

A machine learning web application built with **Streamlit** to predict **loan approval status** based on applicant details.  
This project was developed as part of my internship to demonstrate end-to-end ML model training, deployment, and UI integration.

---

## ✨ Features
- Predicts **Loan Approval** (Approved / Not Approved).  
- User-friendly **Streamlit interface** with sidebar input fields.  
- Uses **Logistic Regression** trained on the Loan Prediction dataset.  
- Encodes categorical data (Gender, Married, Education, Employment, Property Area).  
- Standardizes numerical features (Income, Loan Amount, Loan Term).  
- Displays results with color-coded outputs ✅ ❌.  

---

## 🛠 Tech Stack
- **Python**  
- **Streamlit** (Web App Framework)  
- **Scikit-learn** (ML model, preprocessing)  
- **Pandas, NumPy** (Data Handling)  
- **Pickle** (Model & Encoder Serialization)  

---

## 📂 Dataset
- Dataset used: **Loan Prediction Dataset** (`train.csv`, `test.csv`).  
- Contains applicant details such as income, credit history, education, property area, etc.  
- Target variable: **Loan Status** (Approved = 1, Not Approved = 0).  

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/loan-prediction-app.git
cd loan-prediction-app
2️⃣ Create Virtual Environment (optional but recommended)
python -m venv venv
venv\Scripts\activate   # On Windows
source venv/bin/activate   # On Mac/Linux
3️⃣ Install Requirements
pip install -r requirements.txt
4️⃣ Run the App
streamlit run loan_app.py
📁 Project Structure
├── loan_app.py              # Main Streamlit application
├── loan_model.pkl           # Trained ML model (Logistic Regression)
├── scaler.pkl               # Scaler for numeric features
├── le_gender.pkl            # LabelEncoder for Gender
├── le_married.pkl           # LabelEncoder for Married
├── le_education.pkl         # LabelEncoder for Education
├── le_selfemployed.pkl      # LabelEncoder for Self Employed
├── le_propertyarea.pkl      # LabelEncoder for Property Area
├── train.csv                # Training dataset
├── test.csv                 # Test dataset
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation 

🔮 Future Enhancements
Add support for multiple ML models (Random Forest, XGBoost, Neural Networks).

Deploy the app on Streamlit Cloud / Heroku / AWS.

Show feature importance / SHAP values for explainability.

Add charts/graphs for insights on loan approval trends.

Author
Sowmiya Muthukrishnan
-GitHub: [![GitHub](https://img.shields.io/badge/GitHub-Sowmiyazz-black?logo=github)](https://github.com/Sowmiyazz)
-LinkedIn: [![LinkedIn](https://img.shields.io/badge/LinkedIn-Sowmiya-blue?logo=linkedin)](https://www.linkedin.com/in/Sowmiya/)
- Email: sowmiyamuthukrishnan22@gmail.com