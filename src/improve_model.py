
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load data
X = pd.read_csv("data/processed/features.csv")
y = pd.read_csv("data/processed/target.csv").squeeze()

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Decision Tree
tree = DecisionTreeRegressor(random_state=42)

# Settings to experiment with
parameters = {
    "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
    "min_samples_leaf": [1, 2, 4, 6]
}

# Find the best settings using cross-validation
grid = GridSearchCV(
    estimator=tree,
    param_grid=parameters,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

grid.fit(X_train, y_train)

# Get best model
best_model = grid.best_estimator_

# Test the improved model
predictions = best_model.predict(X_test)

print("Best Parameters:", grid.best_params_)

print("\nImproved Model Results:")
print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Save improved model
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/student_model.pkl")

print("\nImproved model saved successfully!")
