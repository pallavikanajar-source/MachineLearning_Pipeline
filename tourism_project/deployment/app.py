import streamlit as st
import pandas as pd
import joblib
import os


# Load the model locally
#model_path = os.path.join(os.path.dirname(__file__), "best_tourism_prediction_model_v1.joblib")
model_path = "tourism_project/deployment/best_tourism_prediction_model_v1.joblib"
model = joblib.load(model_path)

# Extract trained model and classification threshold
#model = model_artifact["model"]
#classification_threshold = model_artifact["threshold"]
st.write("Saved model class:", model.__class__.__name__)
st.write("Loaded model type:", type(model))
st.write("Has predict method:", hasattr(model, "predict"))
st.write("Has predict_proba:", hasattr(model, "predict_proba"))

if isinstance(model, dict):
    st.write("Dictionary keys:", list(model.keys()))

    for key, value in model.items():
        st.write(
            f"Key: {key} | "
            f"Type: {type(value).__name__} | "
            f"Has predict: {hasattr(value, 'predict')} | "
            f"Has predict_proba: {hasattr(value, 'predict_proba')}"
        )

# Streamlit UI for Tourism Package Prediction
st.title("Tourism Package Prediction App")
st.write("""
This application predicts the likelihood of purchasing the Wellness Tourism Package
by a customer based on several parameters.

Please enter the data below to get a prediction.
""")

# User input
Age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=20
)

number_of_person = st.number_input(
    "Number of Person Visiting",
    min_value=1,
    max_value=5,
    value=1
)

number_of_trip = st.number_input(
    "Number of Trips",
    min_value=1,
    max_value=30,
    value=1
)

contact_type = st.selectbox(
    "Type of Contact",
    ["Company Invited", "Self Enquiry"]
)

Tier = st.selectbox(
    "City Tier",
    ["1", "2", "3"]
)

Occupation = st.selectbox(
    "Customer Occupation",
    ["Salaried", "Free Lancer", "Large Business", "Small Business"]
)

Gender = st.selectbox(
    "Customer Gender",
    ["Male", "Female"]
)

MaritalStatus = st.selectbox(
    "Customer Marital Status",
    ["Married", "Single", "Divorced", "Unmarried"]
)

property_rating = st.selectbox(
    "Preferred Hotel Rating",
    ["3", "4", "5"]
)

car = st.selectbox(
    "Car Owner",
    ["0", "1"]
)

income = st.number_input(
    "Monthly Income",
    min_value=1000,
    max_value=100000,
    value=1000
)

designation = st.selectbox(
    "Designation",
    ["AVP", "Manager", "Executive", "Senior Manager", "VP"]
)

passport = st.selectbox(
    "Passport",
    ["0", "1"]
)

childvisit = st.number_input(
    "Number of Children Visiting",
    min_value=0,
    max_value=5,
    value=0
)

# Assemble input into DataFrame
input_data = pd.DataFrame([{
    'Age': Age,
    'TypeofContact': contact_type,
    'CityTier': int(Tier),
    'Occupation': Occupation,
    'Gender': Gender,
    'NumberOfPersonVisiting': number_of_person,
    'PreferredPropertyStar': int(property_rating),
    'MaritalStatus': MaritalStatus,
    'NumberOfTrips': number_of_trip,
    'Passport': int(passport),
    'OwnCar': int(car),
    'NumberOfChildrenVisiting': childvisit,
    'Designation': designation,
    'MonthlyIncome': income
}])



# Prediction
if st.button("Predict Tourism Package"):

    # Calculate probability of customer purchasing package
    st.write("Input type:", type(input_data))
    st.write("Input shape:", input_data.shape)
    st.write("Input columns:", input_data.columns.tolist())
    st.write(input_data)

    # Classification threshold used during model evaluation
    classification_threshold = 0.45

    # Probability of customer purchasing the package (Class 1)
    purchase_probability = model.predict_proba(input_data)[:, 1][0]

    # Apply the same threshold used during model evaluation
    prediction = int(purchase_probability >= classification_threshold)

    result = (
        "Tourism Package Purchased"
        if prediction == 1
        else "Not Purchased"
    )

    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}**")
