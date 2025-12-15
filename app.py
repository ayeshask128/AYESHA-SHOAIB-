import streamlit as st
import joblib
import pandas as pd

# Load your trained model
model = joblib.load("salary_prediction_model.pkl")

st.title("Salary Prediction System")

# User inputs (replace these with your actual features)
experience = st.number_input("Years of Experience")
education = st.number_input("Education Level (Encoded)")
job_role = st.number_input("Job Role (Encoded)")
location = st.number_input("Location (Encoded)")
skills = st.number_input("Skills (Encoded)")
certifications = st.number_input("Certifications (Encoded)")
department = st.number_input("Department (Encoded)")
projects = st.number_input("Number of Projects")
bonus = st.number_input("Bonus (Encoded)")
overtime = st.number_input("Overtime Hours")

# Combine all features into a DataFrame (keeps feature names)
input_data = pd.DataFrame([{
    "experience": experience,
    "education": education,
    "job_role": job_role,
    "location": location,
    "skills": skills,
    "certifications": certifications,
    "department": department,
    "projects": projects,
    "bonus": bonus,
    "overtime": overtime
}])

# Predict button
if st.button("Predict Salary"):
    salary = model.predict(input_data)  # Keep column names for safety
    st.success(f"Predicted Salary: ${salary[0]:,.0f}")
