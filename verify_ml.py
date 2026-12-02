import joblib
import pandas as pd
import numpy as np

def test_prediction():
    print("Testing ML Prediction Logic...")
    model = joblib.load('darknet_model.pkl')
    scaler = joblib.load('scaler.pkl')
    
    # Test with a known "Normal" like sample (low values)
    normal_sample = np.array([[1000, 500, 800, 100, 10000, 5, 4, 600, 400, 100, 50]])
    normal_scaled = scaler.transform(normal_sample)
    normal_pred = model.predict(normal_scaled)
    
    # Test with a known "Darknet" like sample (high values)
    darknet_sample = np.array([[40000, 8000, 20000, 5000, 400000, 80, 70, 15000, 10000, 4000, 50]])
    darknet_scaled = scaler.transform(darknet_sample)
    darknet_pred = model.predict(darknet_scaled)
    
    print(f"Normal Sample Prediction: {'Darknet' if normal_pred[0] == 1 else 'Normal'}")
    print(f"Darknet Sample Prediction: {'Darknet' if darknet_pred[0] == 1 else 'Normal'}")
    
    assert normal_pred[0] == 0
    assert darknet_pred[0] == 1
    print("Test Passed!")

if __name__ == "__main__":
    test_prediction()
