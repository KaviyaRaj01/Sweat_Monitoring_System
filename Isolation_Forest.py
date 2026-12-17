
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# 1. Load Dataset
df = pd.read_csv("sweat_monitoring_dataset.csv")

# 2. Select Features
FEATURES = ["Glucose", "Sodium", "pH"]

# 3. Separate Normal and Anomaly Records
normal_data = df[df["Classification"] == "Normal"].copy()
anomaly_data = df[df["Classification"] != "Normal"].copy()

# 4. Split Normal Data into Training and Testing
normal_train, normal_test = train_test_split(
    normal_data,
    test_size=0.20,
    random_state=42
)

# 5. Prepare Training Data (Normal Only)
X_train = normal_train[FEATURES]

# 6. Prepare Testing Data (Normal + Anomalies)
test_data = pd.concat(
    [normal_test, anomaly_data],
    ignore_index=True
)

X_test = test_data[FEATURES]

# Ground Truth: 0 = Normal, 1 = Anomaly
y_test = (
    test_data["Classification"] != "Normal"
).astype(int)

# 7. Feature Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 8. Initialize Isolation Forest
model = IsolationForest(
    n_estimators=300,
    max_samples="auto",
    contamination=0.20,
    max_features=1.0,
    random_state=42
)

# 9. Train Model Using Normal Data Only
model.fit(X_train_scaled)

# 10. Predict Anomalies
predictions = model.predict(X_test_scaled)

# Convert Predictions:
#  1 = Normal
# -1 = Anomaly
# Final labels: 0 = Normal, 1 = Anomaly
y_pred = (predictions == -1).astype(int)

# 11. Model Evaluation
print("\n========== ISOLATION FOREST RESULTS ==========")

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Anomaly"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 12. Save Trained Model and Scaler
joblib.dump(model, "isolation_forest.pkl")
joblib.dump(scaler, "isolation_scaler.pkl")

print("\nModel and Scaler Saved Successfully!")

# 13. Test with a New Sweat Reading
new_reading = pd.DataFrame(
    [[95, 140, 6.5]],
    columns=FEATURES
)

new_reading_scaled = scaler.transform(new_reading)

new_prediction = model.predict(new_reading_scaled)

print("\n========== NEW SWEAT READING ==========")

if new_prediction[0] == -1:
    print("Anomaly Detected!")
else:
    print("Normal Reading")
