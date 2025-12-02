let collecting = false;
let collectedData = [];

const video = document.getElementById("camera");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const labelInput = document.getElementById("labelInput");

// ==== Camera Setup ====
async function startCamera() {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
}
startCamera();

// ==== MediaPipe Hands ====
const hands = new Hands({
    locateFile: (file) =>
        `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
});

hands.setOptions({
    maxNumHands: 1,
    modelComplexity: 1,
    minDetectionConfidence: 0.7,
    minTrackingConfidence: 0.7,
});

hands.onResults(onResults);

const cameraFeed = new Camera(video, {
    onFrame: async () => {
        await hands.send({ image: video });
    },
    width: 640,
    height: 480
});
cameraFeed.start();

// ==== Result Handler ====
function onResults(results) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!results.multiHandLandmarks) {
        statusEl.textContent = "No hand detected";
        return;
    }

    const landmarks = results.multiHandLandmarks[0];

    drawConnectors(ctx, landmarks, HAND_CONNECTIONS, {
        color: "#00FF00",
        lineWidth: 4,
    });

    drawLandmarks(ctx, landmarks, {
        color: "#FF0000",
        lineWidth: 2,
    });

    if (collecting) {
        const label = labelInput.value.trim();
        if (!label) {
            alert("Enter label first");
            collecting = false;
            return;
        }

        let row = [label];
        landmarks.forEach((lm) => {
            row.push(lm.x.toFixed(4), lm.y.toFixed(4), lm.z.toFixed(4));
        });

        collectedData.push(row);
        statusEl.textContent = `Collecting ${label} | Total: ${collectedData.length}`;
    }
}

// ==== Buttons ====
document.getElementById("startBtn").onclick = () => {
    if (!labelInput.value.trim()) {
        alert("Enter label first");
        return;
    }
    collectedData = [];
    collecting = true;
    statusEl.textContent = "Collecting…";
};

document.getElementById("stopBtn").onclick = () => {
    collecting = false;
    statusEl.textContent = "Stopped.";
};

document.getElementById("downloadBtn").onclick = () => {
    let csv = "label";
    for (let i = 1; i <= 21; i++) csv += `,x${i},y${i},z${i}`;
    csv += "\n";

    collectedData.forEach((row) => {
        csv += row.join(",") + "\n";
    });

    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);

    const a = document.createElement("a");
    a.href = url;
    a.download = "isl_landmark_data.csv";
    a.click();
};
