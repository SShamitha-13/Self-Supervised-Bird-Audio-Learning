
import os
import pandas as pd

dataset_path = "datasets/MixedBirdSoundsDataset-master"

labels = pd.read_csv(
    os.path.join(dataset_path, "labels.csv")
)

print("Total labelled recordings:", len(labels))
print("\nColumns:")
print(labels.columns.tolist())

print("\nFirst 5 recordings:")
print(labels.head())

print("\nNumber of recordings per bird class:")
print(labels.iloc[:, 1:11].sum())
