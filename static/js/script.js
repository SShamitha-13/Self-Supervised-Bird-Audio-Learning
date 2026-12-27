
document.addEventListener("DOMContentLoaded", function () {

    const audioInput = document.getElementById("audioInput");
    const fileName = document.getElementById("fileName");

    const audioPreview = document.getElementById("audioPreview");
    const audioPlayer = document.getElementById("audioPlayer");

    const uploadForm = document.getElementById("uploadForm");
    const identifyButton = document.getElementById("identifyButton");

    const buttonText = document.getElementById("buttonText");
    const loadingText = document.getElementById("loadingText");

    let audioURL = null;

    // These elements exist only on the identification page.
    if (!audioInput || !uploadForm) {
        return;
    }

    // Show selected filename and audio preview.
    audioInput.addEventListener("change", function () {

        const file = audioInput.files[0];

        if (!file) {
            fileName.textContent =
                "Click here to browse your audio file";

            audioPreview.classList.add("hidden");
            return;
        }

        fileName.textContent = file.name;

        if (audioURL) {
            URL.revokeObjectURL(audioURL);
        }

        audioURL = URL.createObjectURL(file);

        audioPlayer.src = audioURL;
        audioPreview.classList.remove("hidden");

    });


    // Loading state during model prediction.
    uploadForm.addEventListener("submit", function (event) {

        if (!audioInput.files.length) {
            event.preventDefault();
            alert("Please select an audio recording.");
            return;
        }

        identifyButton.disabled = true;

        buttonText.classList.add("hidden");
        loadingText.classList.remove("hidden");

    });


    // Scroll to the result or error after analysis.
    const results = document.querySelector(".results-section");
    const error = document.querySelector(".error-message");

    if (results || error) {

        const target = results || error;

        setTimeout(function () {
            target.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });
        }, 300);

    }

});
