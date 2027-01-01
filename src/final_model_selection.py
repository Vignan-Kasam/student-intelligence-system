
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Load data
X = pd.read_csv("data/processed/features.csv")
y = pd.read_csv("data/processed/target.csv").squeeze()

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Define models
models = {
    "Linear Regression": LinearRegression(),

    "Default Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "Tuned Decision Tree": DecisionTreeRegressor(
        max_depth=4,
        min_samples_leaf=1,
        random_state=42
    )
}

# Compare using 5-fold cross-validation
results = {}

print("CROSS VALIDATION RESULTS")

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="neg_mean_absolute_error"
    )

    mean_mae = -scores.mean()

    results[name] = mean_mae

    print(name, ":", round(mean_mae, 3))

# Select model with lowest cross-validation MAE
best_name = min(results, key=results.get)
best_model = models[best_name]

print("\nSelected Model:", best_name)

# Train selected model on all training data
best_model.fit(X_train, y_train)

# Save final model
os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/student_model.pkl")

print("\nFinal model saved successfully!")
