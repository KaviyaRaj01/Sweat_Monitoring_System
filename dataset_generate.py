
import numpy as np
import pandas as pd

# ==========================================
# 1. DATASET CONFIGURATION
# ==========================================

np.random.seed(42)

TOTAL_RECORDS = 10000

# Simulated normal operating bands
NORMAL_RANGES = {
    "Glucose": (0.06, 0.20),  # mmol/L
    "Sodium": (20.0, 80.0),   # mmol/L
    "pH": (4.5, 6.8)          # pH units
}

# Wider sweat measurement ranges used for simulation
OUTER_RANGES = {
    "Glucose": (0.01, 0.30),
    "Sodium": (10.0, 100.0),
    "pH": (3.0, 8.0)
}

# Dataset class distribution
CLASS_COUNTS = {
    "Normal": 4000,
    "Single Deviation": 3000,
    "Multiple Deviations": 3000
}

PARAMETERS = ["Glucose", "Sodium", "pH"]


# ==========================================
# 2. GENERATE A NORMAL VALUE
# ==========================================

def generate_normal(parameter):
    low, high = NORMAL_RANGES[parameter]
    return np.random.uniform(low, high)


# ==========================================
# 3. GENERATE A DEVIATING VALUE
# ==========================================

def generate_deviation(parameter):

    normal_low, normal_high = NORMAL_RANGES[parameter]
    outer_low, outer_high = OUTER_RANGES[parameter]

    # Randomly generate either a low or high deviation
    if np.random.choice(["Low", "High"]) == "Low":
        return np.random.uniform(outer_low, normal_low)

    else:
        return np.random.uniform(normal_high, outer_high)


# ==========================================
# 4. GENERATE ONE RECORD
# ==========================================

def generate_record(classification):

    values = {}
    abnormal_parameters = []

    # Decide how many parameters should deviate
    if classification == "Normal":
        abnormal_count = 0

    elif classification == "Single Deviation":
        abnormal_count = 1

    else:
        abnormal_count = np.random.choice([2, 3])

    # Randomly choose which parameters deviate
    if abnormal_count > 0:
        abnormal_parameters = list(
            np.random.choice(
                PARAMETERS,
                size=abnormal_count,
                replace=False
            )
        )

    # Generate all three readings
    for parameter in PARAMETERS:

        if parameter in abnormal_parameters:
            values[parameter] = generate_deviation(parameter)
        else:
            values[parameter] = generate_normal(parameter)

    # Determine individual parameter status
    statuses = {}

    for parameter in PARAMETERS:

        low, high = NORMAL_RANGES[parameter]
        value = values[parameter]

        if value < low:
            statuses[parameter + "_Status"] = "Low"

        elif value > high:
            statuses[parameter + "_Status"] = "High"

        else:
            statuses[parameter + "_Status"] = "Normal"

    # Count deviations
    actual_abnormal_count = sum(
        1 for parameter in PARAMETERS
        if statuses[parameter + "_Status"] != "Normal"
    )

    # Create output row
    record = {
        "Glucose": round(values["Glucose"], 4),
        "Sodium": round(values["Sodium"], 2),
        "pH": round(values["pH"], 2),

        "Glucose_Status": statuses["Glucose_Status"],
        "Sodium_Status": statuses["Sodium_Status"],
        "pH_Status": statuses["pH_Status"],

        "Abnormal_Count": actual_abnormal_count,
        "Classification": classification
    }

    return record


# ==========================================
# 5. GENERATE COMPLETE DATASET
# ==========================================

records = []

for classification, count in CLASS_COUNTS.items():

    for _ in range(count):

        record = generate_record(classification)
        records.append(record)


# Convert records into DataFrame
df = pd.DataFrame(records)


# ==========================================
# 6. SHUFFLE DATASET
# ==========================================

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Add record ID
df.insert(
    0,
    "Record_ID",
    range(1, len(df) + 1)
)


# ==========================================
# 7. SAVE DATASET
# ==========================================

df.to_csv(
    "sweat_monitoring_dataset.csv",
    index=False
)

print("Dataset generated successfully!")
print("Total records:", len(df))

print("\nClass distribution:")
print(df["Classification"].value_counts())

print("\nFirst 10 records:")
print(df.head(10))

print("\nDataset information:")
print(df.info())

print("\nStatistical summary:")
print(df[PARAMETERS].describe())

print("\nSaved as sweat_monitoring_dataset.csv")
