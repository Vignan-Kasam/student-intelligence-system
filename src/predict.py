
import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/student_model.pkl")

# New student's information
student = pd.DataFrame([{
    "studytime": 2,
    "failures": 0,
    "absences": 4,
    "G1": 12,
    "G2": 13
}])

# Predict final grade
prediction = model.predict(student)

print("Predicted Final Grade:", round(prediction[0], 2))
