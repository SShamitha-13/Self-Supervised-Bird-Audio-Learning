import os
import librosa
import numpy as np
import pandas as pd

dataset_path = "datasets/MixedBirdSoundsDataset-master"
csv_path = os.path.join(dataset_path, "labels.csv")

df = pd.read_csv(csv_path)

def extract_features(filepath):
    audio, sr = librosa.load(filepath, sr=16000, mono=True)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=20
    )

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1)
    ])

    return features

# Test only 5 recordings
for i in range(5):
    filename = df.iloc[i]["file"]

    filepath = None

    for folder in ["Dataset_part1", "Dataset_part2", "Dataset_part3"]:
        for root, dirs, files in os.walk(
            os.path.join(dataset_path, folder)
        ):
            if filename in files:
                filepath = os.path.join(root, filename)
                break

        if filepath:
            break

    if filepath:
        features = extract_features(filepath)
        print(filename, "Feature shape:", features.shape)
    else:
        print("File not found:", filename)

print("\nFeature extraction test completed!")