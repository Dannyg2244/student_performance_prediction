import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Performance Predictor", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("student_performance_model.joblib")

model = load_model()

st.title("Student Performance Predictor")
st.write("Enter the student's academic, demographic, and study details to predict Pass/Fail outcome.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=15, max_value=40, value=20)
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        parent_education = st.selectbox(
            "Parent Highest Education",
            ["High School", "Diploma", "Bachelor's", "Master's", "Doctorate"]
        )
        internet_access = st.selectbox("Home Internet Access", ["Yes", "No"])
        previous_gpa = st.number_input("Previous GPA (0–10 scale)", min_value=0.0, max_value=10.0, value=6.95, step=0.05)
        previous_backlogs = st.number_input("Previous Backlogs", min_value=0, max_value=10, value=0)

    with col2:
        study_hours_per_day = st.number_input("Study Hours per Day", min_value=0.0, max_value=16.0, value=3.0, step=0.1)
        attendance_percentage = st.slider("Attendance Percentage (%)", min_value=0.0, max_value=100.0, value=80.0, step=0.5)
        sleep_hours_per_day = st.number_input("Sleep Hours per Day", min_value=2.0, max_value=14.0, value=7.4, step=0.1)
        extracurricular_hours = st.number_input("Extracurricular Hours", min_value=0.0, max_value=30.0, value=3.5, step=0.5)

    st.subheader("Coursework & Exam Scores (0–100)")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        assignment_score = st.number_input("Assignment", min_value=0.0, max_value=100.0, value=68.0, step=0.5)
    with s2:
        quiz_score = st.number_input("Quiz", min_value=0.0, max_value=100.0, value=62.0, step=0.5)
    with s3:
        midterm_score = st.number_input("Midterm", min_value=0.0, max_value=100.0, value=65.0, step=0.5)
    with s4:
        final_exam_score = st.number_input("Final Exam", min_value=0.0, max_value=100.0, value=58.0, step=0.5)

    submitted = st.form_submit_button("Predict Outcome")

if submitted:
    # 1. Apply the exact same fixed ordinal mappings from training
    edu_order = {
        "High School": 0,
        "Diploma": 1,
        "Bachelor's": 2,
        "Master's": 3,
        "Doctorate": 4
    }

    # 2. Apply the exact same feature engineering
    pre_final_score = (assignment_score + quiz_score + midterm_score) / 3.0

    input_df = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "study_hours_per_day": study_hours_per_day,
        "attendance_percentage": attendance_percentage,
        "sleep_hours_per_day": sleep_hours_per_day,
        "previous_gpa": previous_gpa,
        "previous_backlogs": previous_backlogs,
        "internet_access": 1 if internet_access == "Yes" else 0,
        "extracurricular_hours": extracurricular_hours,
        "parent_education": edu_order[parent_education],
        "final_exam_score": final_exam_score,
        "pre_final_score": pre_final_score
    }])

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    pass_prob = probabilities[1] * 100
    fail_prob = probabilities[0] * 100

    st.divider()
    if prediction == 1:
        st.success(f"Prediction: **PASS** (Confidence: {pass_prob:.1f}%)")
    else:
        st.error(f"Prediction: **FAIL / AT RISK** (Risk Probability: {fail_prob:.1f}%)")

    st.caption(f"Computed Pre-Final Coursework Average: {pre_final_score:.2f} / 100")