import os
import pandas as pd

dataset_path = "datasets/MixedBirdSoundsDataset-master"
csv_path = os.path.join(dataset_path, "labels.csv")

# Load labels
df = pd.read_csv(csv_path)

print("Dataset loaded successfully!")
print("Total recordings:", len(df))
print("\nBird label counts:")

for i in range(10):
    print(f"Class {i}: {df[f'class {i}'].sum()} recordings")

# Check audio files
audio_folders = ["Dataset_part1", "Dataset_part2", "Dataset_part3"]

audio_count = 0

for folder in audio_folders:
    folder_path = os.path.join(dataset_path, folder)

    for root, dirs, files in os.walk(folder_path):
        audio_count += sum(
            1 for file in files if file.lower().endswith(".wav")
        )

print("\nTotal WAV audio files:", audio_count)
print("Total labelled recordings:", len(df))

if audio_count == len(df):
    print("\nDataset preparation check PASSED!")
else:
    print("\nPlease check the dataset files.")