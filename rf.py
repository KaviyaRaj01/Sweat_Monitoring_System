
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# 1. Load Dataset
df = pd.read_csv(r"C:\Users\Risho\Downloads\sweat_monitoring_dataset.csv")

# 2. Select Features
FEATURES = ["Glucose", "Sodium", "pH"]

# 3. Define Target Columns
TARGETS = [
    "Glucose_Status",
    "Sodium_Status",
    "pH_Status",
    "Classification"
]

# 4. Separate Input and Output
X = df[FEATURES]

# 5. Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 6. Train and Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    df[TARGETS],
    test_size=0.20,
    random_state=42
)

# 7. Train Separate Random Forest Models
models = {}

for target in TARGETS:

    print("\n==========", target, "==========")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=4,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=42,
        class_weight="balanced"
    )

    # Train Model
    model.fit(
        X_train,
        y_train[target]
    )

    # Predict
    y_pred = model.predict(X_test)

    # Evaluation
    print("\nAccuracy:")
    print(accuracy_score(y_test[target], y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test[target],
            y_pred,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test[target], y_pred))

    models[target] = model

# 8. Save Models and Scaler
joblib.dump(models, "random_forest_models.pkl")
joblib.dump(scaler, "random_forest_scaler.pkl")

print("\nAll Random Forest Models Saved Successfully!")

# 9. Test with New Sweat Reading

new_reading = pd.DataFrame(
    [[0.19, 50, 6.5]],
    columns=FEATURES
)

new_reading_scaled = scaler.transform(new_reading)

print("\n========== NEW SWEAT READING ==========")

predicted_results = {}

for target, model in models.items():

    prediction = model.predict(new_reading_scaled)[0]

    predicted_results[target] = prediction

    print(target, ":", prediction)

# 10. Display Overall Result

print("\n========== FINAL CLASSIFICATION ==========")

print(
    "Overall Result:",
    predicted_results["Classification"]
)