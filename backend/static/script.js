async function detectImage() {

    const input = document.getElementById("imageInput");
    const status = document.getElementById("status");
    const result = document.getElementById("result");
    const details = document.getElementById("details");

    if (!input.files.length) {
        alert("Please select an image first.");
        return;
    }

    const formData = new FormData();

    formData.append("image", input.files[0]);

    status.innerText = "Detecting PPE... Please wait.";

    result.innerHTML = "";
    details.innerHTML = "";

    try {

        const response = await fetch("/detect", {
            method: "POST",
            body: formData,
            credentials: "same-origin"
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "Detection failed.");
        }

        status.innerText = "Detection completed successfully!";

        result.innerHTML = `
            <img
                src="data:image/jpeg;base64,${data.image}"
                alt="PPE Detection Result"
            >
        `;

        details.innerHTML = `
            <h3>Total Detections: ${data.total_detections}</h3>
        `;

        if (data.detections.length === 0) {

            details.innerHTML += `
                <p>No PPE objects detected.</p>
            `;

        }

        data.detections.forEach((item, index) => {

            details.innerHTML += `
                <div class="detection">
                    ${index + 1}.
                    <strong>${item.class}</strong>
                    — ${item.confidence}% confidence
                </div>
            `;

        });

    } catch (error) {

        status.innerText = "Detection failed!";

        result.innerText = error.message;

    }

}


document.getElementById("imageInput").addEventListener(
    "change",
    function(event) {

        const file = event.target.files[0];

        if (!file) return;

        const preview = document.getElementById("preview");

        preview.innerHTML = `
            <img
                src="${URL.createObjectURL(file)}"
                alt="Uploaded image preview"
            >
        `;

    }
);