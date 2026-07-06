import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
# Load dataset
data = pd.read_csv("heart.csv")
# Split features and target
X = data.drop("target", axis=1)
y = data["target"]
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Initialize model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
# Train model
model.fit(X_train, y_train)
# Save trained model
joblib.dump(model, "model.pkl")
print("Model trained and saved successfully")
# Evaluate model
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
# Patient input
print("\n--- Enter Patient Details ---")
age = float(input("Age: "))
sex = float(input("Sex (1 = Male, 0 = Female): "))
cp = float(input("Chest Pain Type (0-3): "))
trestbps = float(input("Resting Blood Pressure: "))
chol = float(input("Cholesterol: "))
fbs = float(input("Fasting Blood Sugar (1 = True, 0 = False): "))
restecg = float(input("Rest ECG (0-2): "))
thalach = float(input("Max Heart Rate: "))
exang = float(input("Exercise Induced Angina (1 = Yes, 0 = No): "))
oldpeak = float(input("Oldpeak: "))
slope = float(input("Slope (0-2): "))
ca = float(input("Number of Major Vessels (0-4): "))
thal = float(input("Thal (0 = Normal, 1 = Fixed, 2 = Reversible): "))
patient_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                          thalach, exang, oldpeak, slope, ca, thal]])
# Prediction
prediction = model.predict(patient_data)
probability = model.predict_proba(patient_data)
risk_percentage = probability[0][1] * 100
if prediction[0] == 1:
    print("\nResult: Heart Disease Detected")
    print(f"Risk Percentage: {risk_percentage:.2f} %")
else:
    print("\nResult: No Heart Disease")
    print(f"Risk Percentage: {risk_percentage:.2f} %")