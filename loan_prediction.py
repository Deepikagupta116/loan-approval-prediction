import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import warnings
warnings.filterwarnings("ignore")

# ✅ Load Dataset
df = pd.read_csv(r"C:\Users\Deepika\OneDrive\Pictures\Desktop\loan approval prediction\Finance.csv")

# ✅ Data Preprocessing
df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)
df['Married'].fillna(df['Married'].mode()[0], inplace=True)
df['Dependents'].fillna(df['Dependents'].mode()[0], inplace=True)
df['Self_Employed'].fillna(df['Self_Employed'].mode()[0], inplace=True)
df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].median(), inplace=True)
df['Credit_History'].fillna(df['Credit_History'].mode()[0], inplace=True)

# ✅ Encode categorical values
df.replace({
    "Loan_Status": {"N": 0, "Y": 1},
    "Gender": {"Male": 1, "Female": 0},
    "Married": {"Yes": 1, "No": 0},
    "Education": {"Graduate": 1, "Not Graduate": 0},
    "Self_Employed": {"Yes": 1, "No": 0}
}, inplace=True)

# ✅ Add Total Income feature
df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]

# ✅ Train-Test Split
def train_test_split_and_features(df):
    y = df['Loan_Status']
    x = df.drop(['Loan_Status', 'Loan_ID'], axis=1)
    x = pd.get_dummies(data=x, columns=["Property_Area", "Dependents"])
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
    features = list(x.columns)
    return x_train, x_test, y_train, y_test, features

x_train, x_test, y_train, y_test, features = train_test_split_and_features(df)

# ✅ Train Model
def fit_and_evaluate_model(x_train, x_test, y_train, y_test):
    random_forest = RandomForestClassifier(
        random_state=0,
        max_depth=5,
        min_samples_split=2,
        max_features=0.8,
        max_samples=0.8
    )
    model = random_forest.fit(x_train, y_train)
    return model

model = fit_and_evaluate_model(x_train, x_test, y_train, y_test)

# ✅ Streamlit Web Interface
st.title("🏦 Loan Approval Prediction")

st.subheader("Enter Loan Application Details")

gender = st.radio("Gender", ["Male", "Female"])
married = st.radio("Married", ["Yes", "No"])
dependents = st.selectbox("Number of Dependents", ["0", "1", "2", "3+"])
education = st.radio("Education", ["Graduate", "Not Graduate"])
self_employed = st.radio("Self Employed", ["Yes", "No"])
applicant_income = st.number_input("Applicant Income", min_value=0)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
loan_term = st.number_input("Loan Amount Term (in days)", min_value=0)
credit_history = st.radio("Credit History", ["1", "0"])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# ✅ Convert user input to DataFrame
total_income = applicant_income + coapplicant_income
user_data = {
    "Gender": 1 if gender == "Male" else 0,
    "Married": 1 if married == "Yes" else 0,
    "Dependents": dependents,
    "Education": 1 if education == "Graduate" else 0,
    "Self_Employed": 1 if self_employed == "Yes" else 0,
    "ApplicantIncome": applicant_income,
    "CoapplicantIncome": coapplicant_income,
    "TotalIncome": total_income,
    "LoanAmount": loan_amount,
    "Loan_Amount_Term": loan_term,
    "Credit_History": int(credit_history),
    "Property_Area": property_area
}

user_df = pd.DataFrame([user_data])

# ✅ Apply same encoding as training data
user_df.replace({
    "Property_Area": {"Urban": "Property_Area_Urban", 
                      "Semiurban": "Property_Area_Semiurban",
                      "Rural": "Property_Area_Rural"},
    "Dependents": {"0": "Dependents_0", "1": "Dependents_1", 
                   "2": "Dependents_2", "3+": "Dependents_3+"}
}, inplace=True)

user_df = pd.get_dummies(user_df)

# Ensure user_df has same columns as training features
for col in features:
    if col not in user_df.columns:
        user_df[col] = 0
user_df = user_df[features]

# ✅ Predict Loan Approval
if st.button("Predict Loan Approval"):
    prediction = model.predict(user_df)[0]
    probability = model.predict_proba(user_df)[0]

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.success("✅ Loan Approved!")
    else:
        st.error("❌ Loan Not Approved.")

    st.write(f"📊 **Approval Probability:** {probability[1] * 100:.2f}%")

# Optional: Load custom CSS
def load_css(file_name):
    try:
        with open(file_name, "r") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass

load_css("style.css")
