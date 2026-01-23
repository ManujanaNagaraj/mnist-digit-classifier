document.addEventListener('DOMContentLoaded', () => {
    const predictBtn = document.getElementById('predictBtn');
    const imageInput = document.getElementById('imageInput');
    const imagePreview = document.getElementById('imagePreview');
    const predictionOutput = document.getElementById('predictionOutput');
    const confidenceText = document.getElementById('confidenceText');

    // Handle Image Preview
    imageInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = (event) => {
                imagePreview.innerHTML = `<img src="${event.target.result}" style="max-width: 100%; max-height: 150px; border-radius: 8px;">`;
                predictBtn.disabled = false;
            };
            reader.readAsDataURL(file);
        }
    });

    predictBtn.addEventListener('click', () => {
        // Simulating ML Processing
        predictionOutput.textContent = '...';
        confidenceText.textContent = 'Analyzing pixels...';
        predictBtn.disabled = true;

        setTimeout(() => {
            // Generate a random mock digit for demo purposes
            const mockDigit = Math.floor(Math.random() * 10);
            predictionOutput.textContent = mockDigit;

            // Randomly generate a "confidence" score between 85% and 99%
            const confidence = (Math.random() * (0.99 - 0.85) + 0.85).toFixed(4);
            confidenceText.textContent = `Confidence Score: ${(confidence * 100).toFixed(2)}%`;

            predictBtn.disabled = false;
        }, 1200);
    });
});
