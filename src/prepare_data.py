
import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/student-mat.csv", sep=";")

# Select important features
features = ["studytime", "failures", "absences", "G1", "G2"]

# Input data
X = df[features]

# Target data
y = df["G3"]

# Display input data
print("Features:")
print(X.head())

# Display target data
print("\nTarget:")
print(y.head())

# Check dimensions
print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# Check missing values
print("\nMissing Values:")
print(X.isnull().sum())
print("Target missing values:", y.isnull().sum())

# Save prepared dataset
X.to_csv("data/processed/features.csv", index=False)
y.to_csv("data/processed/target.csv", index=False)

print("\nData preparation completed!")
