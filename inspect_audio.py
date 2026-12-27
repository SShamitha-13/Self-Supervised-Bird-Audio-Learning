
import os
import wave

dataset_path = "datasets/MixedBirdSoundsDataset-master"

count = 0
for folder in ["Dataset_part1", "Dataset_part2", "Dataset_part3"]:
    folder_path = os.path.join(dataset_path, folder)

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(".wav"):
                filepath = os.path.join(root, file)

                try:
                    with wave.open(filepath, "rb") as audio:
                        sample_rate = audio.getframerate()
                        channels = audio.getnchannels()
                        frames = audio.getnframes()
                        duration = frames / sample_rate

                    print("File:", file)
                    print("Sample rate:", sample_rate, "Hz")
                    print("Channels:", channels)
                    print("Duration:", round(duration, 2), "seconds")
                    print("-" * 40)

                    count += 1

                    if count == 5:
                        break

                except Exception as e:
                    print("Error:", file, e)

        if count == 5:
            break

    if count == 5:
        break
