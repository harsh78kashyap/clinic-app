import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
import joblib
import shap

print("🔬 Generating balanced and realistic patient data...")

# Create a block of healthy patients
np.random.seed(42)
num_healthy = 1800
healthy_data = {
    'heart_rate': np.random.normal(75, 10, num_healthy),
    'systolic_bp': np.random.normal(120, 15, num_healthy),
    'respiratory_rate': np.random.normal(16, 3, num_healthy),
    'spo2': np.random.normal(98, 1.5, num_healthy),
    'lactate': np.random.lognormal(0.1, 0.4, num_healthy),
    'age': np.random.randint(20, 90, num_healthy),
    'deteriorated': 0
}
df_healthy = pd.DataFrame(healthy_data)

# Create a block of high-risk patients
num_high_risk = 200
high_risk_data = {
    'heart_rate': np.random.normal(110, 15, num_high_risk),
    'systolic_bp': np.random.normal(90, 10, num_high_risk),
    'respiratory_rate': np.random.normal(25, 5, num_high_risk),
    'spo2': np.random.normal(91, 2, num_high_risk),
    'lactate': np.random.lognormal(1.0, 0.5, num_high_risk),
    'age': np.random.randint(40, 95, num_high_risk),
    'deteriorated': 1
}
df_high_risk = pd.DataFrame(high_risk_data)

# Combine the dataframes and shuffle them
df = pd.concat([df_healthy, df_high_risk]).sample(frac=1).reset_index(drop=True)

print("Class distribution in new dataset:\n", df['deteriorated'].value_counts())
print("-" * 30)

print("⚙️ Preprocessing data...")
X = df.drop('deteriorated', axis=1)
y = df['deteriorated']
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# NOTE: SMOTE might not be necessary with better data, but we keep it for robustness
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print("🧠 Finding best model parameters with GridSearchCV...")
param_grid = {'C': [1, 10, 100], 'gamma': [0.1, 0.01], 'kernel': ['rbf']}
grid_search = GridSearchCV(SVC(probability=True, random_state=42), param_grid, refit=True, verbose=0, cv=3)
grid_search.fit(X_train_resampled, y_train_resampled)
best_model = grid_search.best_estimator_
print(f"🏆 Best parameters found: {grid_search.best_params_}")

print("💾 Saving artifacts...")
joblib.dump(best_model, 'patient_deterioration_model.joblib')
joblib.dump(scaler, 'scaler.joblib')
print("✅ Training complete. All files saved successfully!")