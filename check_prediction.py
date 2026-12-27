import pandas as pd

df = pd.read_csv(
    "datasets/MixedBirdSoundsDataset-master/labels.csv"
)

filename = "0.0_2.15a.wav"

row = df[df["file"] == filename].iloc[0]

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

print("Actual birds in the recording:\n")

for i, name in enumerate(bird_names):
    if row[f"class {i}"] == 1:
        print(name)