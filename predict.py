import joblib
import numpy as np

def predict_heart_disease():
    # Load the saved model
    try:
        model = joblib.load('heart_disease_model.pkl')
    except:
        print("Error: Model file not found. Run train_model.py first.")
        return

    print("--- Heart Disease Prediction ---")
    print("Please enter the patient details:")
    
    # Features required: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
    # Note: For this example, I'm using a sample list. 
    # In a real app, you'd use input() for each value.
    
    # Example: A 55-year-old male with chest pain type 0, etc.
    sample_patient = [55, 1, 0, 140, 217, 0, 1, 111, 1, 5.6, 0, 0, 3]
    
    # Convert to numpy array and reshape for prediction
    patient_data = np.array(sample_patient).reshape(1, -1)
    
    prediction = model.predict(patient_data)
    probability = model.predict_proba(patient_data)
    
    if prediction[0] == 1:
        print("\nRESULT: High Risk of Heart Disease")
    else:
        print("\nRESULT: Low Risk of Heart Disease")
        
    print(f"Confidence Level: {np.max(probability) * 100:.2f}%")

if __name__ == "__main__":
    predict_heart_disease()