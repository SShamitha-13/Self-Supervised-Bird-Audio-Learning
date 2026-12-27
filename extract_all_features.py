import os
import numpy as np
import pandas as pd
import librosa

dataset_path = "datasets/MixedBirdSoundsDataset-master"
csv_path = os.path.join(dataset_path, "labels.csv")

df = pd.read_csv(csv_path)

audio_folders = ["Dataset_part1", "Dataset_part2", "Dataset_part3"]

# Create a filename-to-path lookup
audio_paths = {}

for folder in audio_folders:
    folder_path = os.path.join(dataset_path, folder)

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(".wav"):
                audio_paths[file] = os.path.join(root, file)

all_features = []
all_labels = []

batch_size = 100
failed_files = []

print("Starting feature extraction...")

for start in range(0, len(df), batch_size):

    batch = df.iloc[start:start + batch_size]

    for _, row in batch.iterrows():

        filename = row["file"]
        filepath = audio_paths.get(filename)

        if filepath is None:
            failed_files.append(filename)
            continue

        try:
            audio, sr = librosa.load(
                filepath,
                sr=16000,
                mono=True
            )

            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=20
            )

            features = np.concatenate([
                np.mean(mfcc, axis=1),
                np.std(mfcc, axis=1)
            ])

            all_features.append(features)

            labels = row[
                [f"class {i}" for i in range(10)]
            ].to_numpy(dtype=np.float32)

            all_labels.append(labels)

        except Exception as e:
            failed_files.append(filename)
            print("Error:", filename, e)

    print(
        f"Processed {min(start + batch_size, len(df))}"
        f" / {len(df)} recordings"
    )

# Save results
os.makedirs("processed_data", exist_ok=True)

np.save(
    "processed_data/features.npy",
    np.array(all_features, dtype=np.float32)
)

np.save(
    "processed_data/labels.npy",
    np.array(all_labels, dtype=np.float32)
)

print("\nFeature extraction completed!")
print("Successful recordings:", len(all_features))
print("Failed recordings:", len(failed_files))
print("Feature shape:", np.array(all_features).shape)
print("Label shape:", np.array(all_labels).shape)