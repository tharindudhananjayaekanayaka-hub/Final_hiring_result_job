import utils.session
import streamlit as st
import pandas as pd
import joblib

# Set page configuration
st.set_page_config(page_title="Hiring Prediction System", layout="wide")

# Task 1.1: Load the COMPLETE pipeline safely
@st.cache_resource
def load_model():
    # This must be the 'Full Pipeline' file saved using the code above
    return joblib.load("Final_hiring_result.joblib")

try:
    model = load_model()
except Exception as e:
    st.error("Model file not found or incompatible. Please ensure you saved the 'full_pipeline' as instructed.")
    st.stop()

# Task 1.2: Display Title
st.title("🎓 Job Placement Prediction System")
st.markdown("Enter candidate details below to predict placement results.")

# Task 1.3: User-friendly input widgets
st.header("Candidate Information")
col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["M", "F"])
    ssc_p = st.number_input("SSC (10th) %", 0.0, 100.0, 67.0)
    ssc_b = st.selectbox("SSC Board", ["Central", "Others"])
    hsc_p = st.number_input("HSC (12th) %", 0.0, 100.0, 66.0)
    hsc_b = st.selectbox("HSC Board", ["Central", "Others"])
    hsc_s = st.selectbox("HSC Subject", ["Commerce", "Science", "Arts"])

with col2:
    degree_p = st.number_input("Degree %", 0.0, 100.0, 66.0)
    u_degree = st.selectbox("Undergrad Degree", ["Sci&Tech", "Comm&Mgmt", "Others"])
    work_ex = st.selectbox("Work Experience", ["No", "Yes"])
    etest_p = st.number_input("Emp. Test %", 0.0, 100.0, 72.0)
    special = st.selectbox("MBA Specialisation", ["Mkt&HR", "Mkt&Fin"])
    mba_p = st.number_input("MBA %", 0.0, 100.0, 62.0)

with col3:
    years_exp = st.number_input("Years of Experience", 0, 10, 1)
    skills = st.slider("Skills Match %", 0, 100, 75)
    certs = st.number_input("Certifications", 0, 10, 1)
    internship = st.selectbox("Internship", ["No", "Yes"])
    interview = st.number_input("Interview Score", 0.0, 100.0, 70.0)
    tier = st.selectbox("Company Tier", ["High", "Mid", "Low"])
    comp = st.selectbox("Competition", ["High", "Medium", "Low"])

# Task 1.4 & 1.5: Predict and Process
if st.button("Predict"):
    # Create DataFrame with exact column names as seen in your notebook
    input_df = pd.DataFrame({
        'gender': [gender],
        'ssc_percentage': [ssc_p],
        'ssc_board': [ssc_b],
        'hsc_percentage': [hsc_p],
        'hsc_board': [hsc_b],
        'hsc_subject': [hsc_s],
        'degree_percentage': [degree_p],
        'undergrad_degree': [u_degree],
        'work_experience': [work_ex],
        'emp_test_percentage': [etest_p],
        'specialisation': [special],
        'mba_percent': [mba_p],
        'years_experience': [years_exp],
        'skills_match_percent': [skills],
        'num_certifications': [certs],
        'internship_completed': [1 if internship == "Yes" else 0],
        'interview_score': [interview],
        'company_tier': [tier],
        'job_competition_level': [comp]
    })

    # Task 1.6: Result Display
    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0]
    
    # Assuming classes are ordered as they were in training (usually Alphabetical)
    # Check model.classes_ to be sure. Usually: 0: Not Placed, 1: Placed
    confidence = max(prob) * 100
    
    st.divider()
    if prediction == "Placed":
        st.success(f"### Result: **{prediction}**")
    else:
        st.error(f"### Result: **{prediction}**")
    
    st.write(f"**Confidence:** {confidence:.2f}%")