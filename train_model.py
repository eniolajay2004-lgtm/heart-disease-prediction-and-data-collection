import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def run_analysis_and_training():
    # 1. Load Data
    df = pd.read_csv('heart.csv')
    
    # 2. Basic Analysis
    print("--- Data Info ---")
    print(df.info())
    print("\n--- Target Distribution (0=No Disease, 1=Disease) ---")
    print(df['target'].value_counts())
    
    # 3. Prepare Data
    X = df.drop('target', axis=1) # Features
    y = df['target']             # Target
    
    # Split: 80% Training, 20% Testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Train Model
    print("\nTraining the model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 5. Evaluate Model
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    
    # 6. Save the Model to a file
    joblib.dump(model, 'heart_disease_model.pkl')
    print("\nModel saved as 'heart_disease_model.pkl'")

if __name__ == "__main__":
    run_analysis_and_training()