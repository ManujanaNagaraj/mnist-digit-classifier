document.addEventListener('DOMContentLoaded', () => {
    const predictBtn = document.getElementById('predictBtn');
    const digitInput = document.getElementById('digitInput');
    const predictionOutput = document.getElementById('predictionOutput');
    const confidenceText = document.getElementById('confidenceText');

    predictBtn.addEventListener('click', () => {
        const inputVal = digitInput.value;

        // Basic validation
        if (inputVal === '' || inputVal < 0 || inputVal > 9) {
            alert('Please enter a valid digit between 0 and 9');
            return;
        }

        // Simulating ML Processing
        predictionOutput.textContent = '...';
        confidenceText.textContent = '';
        predictBtn.disabled = true;

        setTimeout(() => {
            // In this mock version, we "predict" exactly what the user entered
            // to simulate a perfect model for the demo UI.
            predictionOutput.textContent = inputVal;
            
            // Randomly generate a "confidence" score between 85% and 99%
            const confidence = (Math.random() * (0.99 - 0.85) + 0.85).toFixed(4);
            confidenceText.textContent = `Confidence: ${(confidence * 100).toFixed(2)}%`;
            
            predictBtn.disabled = false;
        }, 600);
    });

    // Allow Enter key to trigger prediction
    digitInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            predictBtn.click();
        }
    });
});
