
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv(
    r"C:\Users\yashw\Downloads\customer_churn.csv.csv"
)

# Select only 6 properties
features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "Contract",
    "InternetService",
    "TechSupport"
]

X = df[features]
y = df["Churn"].map({"No": 0, "Yes": 1})

# Categorical and numerical columns
categorical = ["Contract", "InternetService", "TechSupport"]
numerical = ["SeniorCitizen", "tenure", "MonthlyCharges"]

# Convert categorical values into numbers
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", "passthrough", numerical)
])

# Create model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))

# Save model
joblib.dump(model, "simple_churn_model.pkl")

print("Model saved successfully!")
