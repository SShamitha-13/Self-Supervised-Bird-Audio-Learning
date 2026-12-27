import os
import librosa
import numpy as np
import joblib

model = joblib.load("models/bird_detection_model.pkl")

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

# Find a test audio file
dataset_path = "datasets/MixedBirdSoundsDataset-master"
filename = "0.0_2.15a.wav"

audio_path = None

for folder in ["Dataset_part1", "Dataset_part2", "Dataset_part3"]:
    for root, dirs, files in os.walk(
        os.path.join(dataset_path, folder)
    ):
        if filename in files:
            audio_path = os.path.join(root, filename)
            break
    if audio_path:
        break

if audio_path is None:
    print("Audio file not found!")
    exit()

# Extract features
audio, sr = librosa.load(audio_path, sr=16000, mono=True)

mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sr,
    n_mfcc=20
)

features = np.concatenate([
    np.mean(mfcc, axis=1),
    np.std(mfcc, axis=1)
])

features = features.reshape(1, -1)

# Predict bird species
probabilities = model.predict_proba(features)[0]

print("\nDetected birds:\n")

found = False

for name, probability in zip(bird_names, probabilities):
    if probability >= 0.65:
        print(f"{name}: {probability * 100:.2f}%")
        found = True

if not found:
    print("No bird detected above the threshold.")