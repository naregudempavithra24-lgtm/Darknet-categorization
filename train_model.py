import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# Features based on CIC-Darknet2020
FEATURES = [
    'Idle Max', 'Idle Min', 'Idle Mean', 'Idle Std',
    'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
    'Fwd Packet Length Max', 'Fwd Packet Length Min'
]

def generate_synthetic_data(n_samples=2000):
    """
    Generates synthetic network traffic data for demonstration.
    Normal traffic: shorter idle times, lower packet lengths.
    Darknet traffic: erratic idle times, higher volume/lengths for specific flags.
    """
    np.random.seed(42)
    
    # Generate Normal Traffic (0)
    normal_data = {
        'Idle Max': np.random.uniform(1000, 5000, n_samples // 2),
        'Idle Min': np.random.uniform(500, 2000, n_samples // 2),
        'Idle Mean': np.random.uniform(800, 3000, n_samples // 2),
        'Idle Std': np.random.uniform(100, 1000, n_samples // 2),
        'Flow Duration': np.random.uniform(10000, 50000, n_samples // 2),
        'Total Fwd Packets': np.random.randint(1, 20, n_samples // 2),
        'Total Backward Packets': np.random.randint(1, 15, n_samples // 2),
        'Total Length of Fwd Packets': np.random.uniform(500, 2000, n_samples // 2),
        'Total Length of Bwd Packets': np.random.uniform(300, 1500, n_samples // 2),
        'Fwd Packet Length Max': np.random.uniform(50, 500, n_samples // 2),
        'Fwd Packet Length Min': np.random.uniform(40, 60, n_samples // 2),
        'Label': 0 # Normal
    }
    
    # Generate Darknet Traffic (1)
    darknet_data = {
        'Idle Max': np.random.uniform(10000, 50000, n_samples // 2),
        'Idle Min': np.random.uniform(2000, 10000, n_samples // 2),
        'Idle Mean': np.random.uniform(5000, 25000, n_samples // 2),
        'Idle Std': np.random.uniform(2000, 8000, n_samples // 2),
        'Flow Duration': np.random.uniform(100000, 500000, n_samples // 2),
        'Total Fwd Packets': np.random.randint(20, 100, n_samples // 2),
        'Total Backward Packets': np.random.randint(15, 80, n_samples // 2),
        'Total Length of Fwd Packets': np.random.uniform(5000, 20000, n_samples // 2),
        'Total Length of Bwd Packets': np.random.uniform(3000, 15000, n_samples // 2),
        'Fwd Packet Length Max': np.random.uniform(1000, 5000, n_samples // 2),
        'Fwd Packet Length Min': np.random.uniform(0, 100, n_samples // 2),
        'Label': 1 # Darknet
    }
    
    df_normal = pd.DataFrame(normal_data)
    df_darknet = pd.DataFrame(darknet_data)
    
    df = pd.concat([df_normal, df_darknet]).sample(frac=1).reset_index(drop=True)
    return df

def train_model():
    print("Generating synthetic data...")
    df = generate_synthetic_data()
    
    X = df[FEATURES]
    y = df['Label']
    
    print("Splitting and scaling data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Saving model and scaler...")
    joblib.dump(model, 'darknet_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    # Save a sample CSV for testing in the UI
    df.head(20).to_csv('sample_traffic.csv', index=False)
    print("Files saved: darknet_model.pkl, scaler.pkl, sample_traffic.csv")

if __name__ == "__main__":
    train_model()
