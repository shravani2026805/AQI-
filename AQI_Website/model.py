import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

# Load dataset (replace with your CSV path or use provided AI-generated dataset)
data = pd.read_csv("aqi_dataset_ai_generated.csv")

# Features and target
X = data[['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']]
y = data['AQI']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Save model and scaler
current_dir = os.path.dirname(os.path.abspath(__file__))
joblib.dump(model, os.path.join(current_dir, "model.pkl"))
joblib.dump(scaler, os.path.join(current_dir, "scaler.pkl"))

print("Model and scaler saved successfully!")