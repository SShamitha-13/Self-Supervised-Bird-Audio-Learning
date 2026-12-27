import os
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# Load extracted data
X = np.load("processed_data/features.npy")
y = np.load("processed_data/labels.npy")

print("Features:", X.shape)
print("Labels:", y.shape)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining recordings:", len(X_train))
print("Testing recordings:", len(X_test))

# Create multi-label model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", OneVsRestClassifier(
        LogisticRegression(max_iter=1000)
    ))
])

# Train
print("\nTraining started...")
model.fit(X_train, y_train)

print("Training completed!")

# Predict
predictions = model.predict(X_test)

# Evaluate
print("\nSubset accuracy:",
      accuracy_score(y_test, predictions))

bird_names = [
    "Rose-ringed Parakeet",
    "House Crow",
    "Indian Peafowl",
    "Indian Grey Hornbill",
    "Laughing Dove",
    "Aseel Rooster",
    "Indian Cuckoo",
    "Common Myna",
    "Asian Koel",
    "Red-vented Bulbul"
]

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=bird_names,
    zero_division=0
))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/bird_detection_model.pkl")

print("\nModel saved successfully!")