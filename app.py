
from flask import Flask, render_template, request
import os
import tempfile
import librosa
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("models/bird_detection_model.pkl")

# Bird information
bird_info = {
    "Rose-ringed Parakeet": {
        "scientific": "Psittacula krameri",
        "image": "parakeet",
        "description": "A colourful green parrot known for its curved red beak and long tail.",
        "habitat": "Woodlands, gardens, parks and urban areas.",
        "diet": "Fruits, seeds, nuts and flowers."
    },
    "House Crow": {
        "scientific": "Corvus splendens",
        "image": "crow",
        "description": "A highly intelligent black and grey bird commonly found near human settlements.",
        "habitat": "Cities, villages, farms and coastal areas.",
        "diet": "Insects, food scraps, fruits and small animals."
    },
    "Indian Peafowl": {
        "scientific": "Pavo cristatus",
        "image": "peafowl",
        "description": "A beautiful bird famous for the male's colourful feathers and spectacular display.",
        "habitat": "Forests, grasslands and agricultural areas.",
        "diet": "Seeds, insects, fruits and small reptiles."
    },
    "Indian Grey Hornbill": {
        "scientific": "Ocyceros birostris",
        "image": "hornbill",
        "description": "A grey bird with a distinctive curved beak and casque.",
        "habitat": "Woodlands, forests and urban green spaces.",
        "diet": "Fruits, insects and small animals."
    },
    "Laughing Dove": {
        "scientific": "Spilopelia senegalensis",
        "image": "dove",
        "description": "A small brownish dove recognised by its soft, repetitive cooing call.",
        "habitat": "Gardens, open areas and agricultural land.",
        "diet": "Seeds, grains and small plant materials."
    },
    "Aseel Rooster": {
        "scientific": "Gallus gallus domesticus",
        "image": "rooster",
        "description": "A traditional Indian domestic chicken breed known for its strong build.",
        "habitat": "Domestic farms and rural environments.",
        "diet": "Grains, seeds, insects and plant materials."
    },
    "Indian Cuckoo": {
        "scientific": "Cuculus micropterus",
        "image": "cuckoo",
        "description": "A woodland bird recognised for its distinctive repeated calling sound.",
        "habitat": "Forests, wooded areas and gardens.",
        "diet": "Caterpillars, insects and other small invertebrates."
    },
    "Common Myna": {
        "scientific": "Acridotheres tristis",
        "image": "myna",
        "description": "A brown bird with a black head, yellow eye patch and yellow legs.",
        "habitat": "Cities, gardens, farmland and open areas.",
        "diet": "Insects, fruits, seeds and food scraps."
    },
    "Asian Koel": {
        "scientific": "Eudynamys scolopaceus",
        "image": "koel",
        "description": "A bird famous for its loud, melodious call. The male is glossy black with red eyes.",
        "habitat": "Gardens, forests and tree-covered urban areas.",
        "diet": "Fruits, berries and insects."
    },
    "Red-vented Bulbul": {
        "scientific": "Pycnonotus cafer",
        "image": "bulbul",
        "description": "A small bird with a dark crest and a distinctive red patch beneath its tail.",
        "habitat": "Gardens, scrublands, forests and urban areas.",
        "diet": "Fruits, berries, nectar and insects."
    }
}

bird_names = list(bird_info.keys())


def get_bird_details(bird_name, score):
    info = bird_info[bird_name]

    image_folder = os.path.join(
        app.static_folder, "images", "birds"
    )

    image_name = info["image"]

    image_file = None

    for extension in [".jpg", ".jpeg", ".png"]:
        candidate = os.path.join(
            image_folder, image_name + extension
        )

        if os.path.exists(candidate):
            image_file = image_name + extension
            break

    return {
        "name": bird_name,
        "scientific": info["scientific"],
        "description": info["description"],
        "habitat": info["habitat"],
        "diet": info["diet"],
        "image": image_file,
        "confidence": round(float(score) * 100, 2)
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/identify", methods=["GET", "POST"])
def identify():

    main_bird = None
    other_birds = []
    error = None

    if request.method == "POST":

        audio_file = request.files.get("audio")

        if not audio_file or audio_file.filename == "":
            error = "Please select an audio file."

        elif not audio_file.filename.lower().endswith(
            (".wav", ".mp3", ".flac", ".ogg", ".m4a")
        ):
            error = "Please upload a supported audio file."

        else:
            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=os.path.splitext(audio_file.filename)[1]
                ) as temp:

                    audio_file.save(temp.name)
                    temp_path = temp.name

                audio, sr = librosa.load(
                    temp_path,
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

                features = features.reshape(1, -1)

                scores = model.predict_proba(features)[0]

                best_index = np.argmax(scores)
                best_score = scores[best_index]

                threshold = 0.65

                if best_score >= threshold:

                    main_bird = get_bird_details(
                        bird_names[best_index],
                        best_score
                    )

                    for i, score in enumerate(scores):

                        if i != best_index and score >= threshold:

                            other_birds.append(
                                get_bird_details(
                                    bird_names[i],
                                    score
                                )
                            )

                    other_birds.sort(
                        key=lambda bird: bird["confidence"],
                        reverse=True
                    )

                else:
                    error = (
                        "No confident bird identification found. "
                        "Try another recording."
                    )

            except Exception as e:
                error = f"Audio processing failed: {str(e)}"

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    return render_template(
        "identify.html",
        main_bird=main_bird,
        other_birds=other_birds,
        error=error
    )


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)
