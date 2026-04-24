import os
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import SelectKBest, f_classif
import joblib

dataset_path = r"D:\Dataset\archive\raw_csv"

dataframes = []

# ==========================
# LOAD DATA
# ==========================
for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith(".csv"):

            file_path = os.path.join(root, file)

            try:
                df = pd.read_csv(file_path)

                # safer label extraction
                parts = file.replace(".csv", "").split("_")
                if len(parts) >= 2:
                    label = "_".join(parts[1:])
                else:
                    label = "unknown"

                df["label"] = label
                dataframes.append(df)

                print("Loaded:", file)

            except Exception as e:
                print("Error loading:", file, e)

# ==========================
# MERGE
# ==========================
data = pd.concat(dataframes, ignore_index=True)
print("\nOriginal Shape:", data.shape)

# ==========================
# CLEANING
# ==========================
data.drop_duplicates(inplace=True)
data.dropna(inplace=True)
print("After Cleaning:", data.shape)

# ==========================
# SPLIT
# ==========================
X = data.drop("label", axis=1)
y = data["label"]

# ==========================
# ENCODE LABELS
# ==========================
le = LabelEncoder()
y_encoded = le.fit_transform(y)

os.makedirs(r"D:\Dataset\archive\models", exist_ok=True)
joblib.dump(le, r"D:\Dataset\archive\models\label_encoder.pkl")


# ==========================
# FEATURE SELECTION (TOP 10)
# ==========================
selector = SelectKBest(score_func=f_classif, k=10)
X_selected = selector.fit_transform(X, y_encoded)

joblib.dump(selector, r"D:\Dataset\archive\models\feature_selector.pkl")

print("Feature selection done (Top 10)")

# ==========================
# APPLY SMOTE
# ==========================
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_selected, y_encoded)

print("Before SMOTE:", X.shape)
print("After SMOTE:", X_resampled.shape)

# ==========================
# SCALING (AFTER SMOTE)
# ==========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_resampled)

joblib.dump(scaler, r"D:\Dataset\archive\models\scaler_1.pkl")

print("Scaling completed")

# ==========================
# SAVE
# ==========================
processed_data = pd.DataFrame(X_scaled)
processed_data["label"] = y_resampled

save_path = r"D:\Dataset\archive\output\preprocessed_dataset.csv"
processed_data.to_csv(save_path, index=False)

print("\nPreprocessed dataset saved at:")
print(save_path)