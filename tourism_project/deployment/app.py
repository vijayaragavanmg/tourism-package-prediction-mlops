import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
model = joblib.load(model_path)

st.title("Wellness Tourism Package Purchase Prediction")
st.write("""
This application predicts whether a customer is likely to purchase the Wellness Tourism Package
offered by "Visit with Us". Enter the customer details and interaction data below to get a prediction.
""")

st.subheader("Customer Details")
age                  = st.number_input("Age", 18, 100, 35)
type_of_contact      = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
city_tier            = st.selectbox("City Tier", [1, 2, 3])
occupation           = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
gender               = st.selectbox("Gender", ["Male", "Female"])
num_person_visiting  = st.number_input("Number of Persons Visiting", 1, 10, 2)
preferred_star       = st.selectbox("Preferred Property Star", [3, 4, 5])
marital_status       = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
num_trips            = st.number_input("Average Number of Trips per Year", 0, 50, 3)
passport             = st.selectbox("Has Passport?", ["Yes", "No"])
own_car              = st.selectbox("Owns a Car?", ["Yes", "No"])
num_children         = st.number_input("Number of Children Visiting (below 5)", 0, 10, 0)
designation          = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
monthly_income       = st.number_input("Monthly Income", 0.0, 1000000.0, 22000.0, 500.0)

st.subheader("Customer Interaction Data")
pitch_satisfaction   = st.slider("Pitch Satisfaction Score", 1, 5, 3)
product_pitched      = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
num_followups        = st.number_input("Number of Follow-ups", 0, 10, 3)
duration_of_pitch    = st.number_input("Duration of Pitch (minutes)", 0, 180, 15)

# Save the inputs into a dataframe with the same columns used in training
input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_person_visiting,
    "NumberOfFollowups": num_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": preferred_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_satisfaction,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": num_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

classification_threshold = 0.45   # same threshold used during training

if st.button("Predict Purchase"):
    probability = model.predict_proba(input_data)[0, 1]
    prediction = int(probability >= classification_threshold)
    result = "Will Purchase the Package" if prediction == 1 else "Will Not Purchase the Package"
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}** (purchase probability: {probability:.1%})")
