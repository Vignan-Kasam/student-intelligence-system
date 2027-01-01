
import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/student-mat.csv", sep=";")

# 1. Dataset overview
print("Dataset Shape:", df.shape)

# 2. Missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# 3. Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 4. Final grade statistics
print("\nFinal Grade Statistics:")
print(df["G3"].describe())

# 5. Average final grade
print("\nAverage Final Grade:")
print(df["G3"].mean())

# 6. Students who scored zero
print("\nStudents with zero final grade:")
print((df["G3"] == 0).sum())

# 7. First five student records
print("\nFirst Five Records:")
print(df.head())
