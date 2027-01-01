
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Student Intelligence System",
    page_icon="🎓",
    layout="wide"
)

# Load model and dataset
@st.cache_resource
def load_model():
    return joblib.load("models/student_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("data/raw/student-mat.csv", sep=";")

model = load_model()
df = load_data()

# Dashboard heading
st.title("🎓 Student Intelligence System")
st.write("Analyze student performance and predict final grades.")

st.divider()

# Analytics section
st.header("📊 Student Analytics")

col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(df))
col2.metric("Average Final Grade", round(df["G3"].mean(), 2))
col3.metric("Highest Final Grade", df["G3"].max())

# Grade distribution
st.subheader("Final Grade Distribution")
st.bar_chart(df["G3"].value_counts().sort_index())

st.divider()

# Prediction section
st.header("🤖 Predict Student Final Grade")

st.write("Enter the student's academic information below.")

col1, col2 = st.columns(2)

with col1:
    studytime = st.selectbox(
        "Weekly Study Time",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "Less than 2 hours",
            2: "2 to 5 hours",
            3: "5 to 10 hours",
            4: "More than 10 hours"
        }[x]
    )

    failures = st.number_input(
        "Previous Failures",
        min_value=0,
        max_value=10,
        value=0
    )

    absences = st.number_input(
        "Number of Absences",
        min_value=0,
        max_value=100,
        value=4
    )

with col2:
    g1 = st.slider("First Period Grade (G1)", 0, 20, 12)
    g2 = st.slider("Second Period Grade (G2)", 0, 20, 13)

# Prediction button
if st.button("Predict Final Grade", type="primary"):

    student = pd.DataFrame([{
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "G1": g1,
        "G2": g2
    }])

    prediction = model.predict(student)[0]

    st.success("Prediction completed!")

    st.metric(
        "Predicted Final Grade",
        f"{prediction:.2f} / 20"
    )

    st.info(
        "This is an estimated grade from a machine learning model, "
        "not a guaranteed exam result."
    )

st.divider()

st.caption("Student Intelligence System | Built with Python, Scikit-learn and Streamlit")
