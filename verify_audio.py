
import os
import pandas as pd

dataset_path = "datasets/MixedBirdSoundsDataset-master"

labels = pd.read_csv(os.path.join(dataset_path, "labels.csv"))

audio_files = set()

for folder in ["Dataset_part1", "Dataset_part2", "Dataset_part3"]:
    folder_path = os.path.join(dataset_path, folder)

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(".wav"):
                audio_files.add(file)

csv_files = set(labels["file"])

matched = csv_files.intersection(audio_files)
missing = csv_files - audio_files

print("Total recordings in CSV:", len(csv_files))
print("Total WAV files found:", len(audio_files))
print("Matching recordings:", len(matched))
print("Missing recordings:", len(missing))

if missing:
    print("\nFirst 10 missing files:")
    print(list(missing)[:10])
else:
    print("\nAll CSV recordings have matching audio files!")
