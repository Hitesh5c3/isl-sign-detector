// app.js — main app wiring for MediaPipe Hands + TFJS predictor
// Assumes predict_landmarks.js provided loadLandmarkModel/loadScaler/predictLandmarkVector

const video = document.getElementById("camera");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const cameraStatus = document.getElementById("cameraStatus");
const detectionText = document.getElementById("detectionText");
const predictionText = document.getElementById("predictionText");

let modelReady = false;

// Initialize media & models then start camera
(async function init() {
  try {
    cameraStatus.textContent = "requesting camera permission…";
    await startCamera(); // tries to get webcam

    // Load model + scaler (if present)
    try {
      await loadLandmarkModel(); // from predict_landmarks.js
      await loadScaler();        // optional, may warn if not present
      modelReady = true;
      predictionText.textContent = "Model loaded ✅";
    } catch (e) {
      modelReady = false;
      predictionText.textContent = "Model failed to load — predictions disabled";
      console.warn("Model load error:", e);
    }

    // Start MediaPipe Hands after camera ready & models attempted
    startHands();
    cameraStatus.textContent = "camera started";
  } catch (err) {
    cameraStatus.textContent = "camera permission denied or error";
    console.error("Camera init error:", err);
  }
})();

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  video.srcObject = stream;
  // Wait until video metadata loaded so width/height are available
  await new Promise(resolve => {
    video.onloadedmetadata = () => {
      // set actual canvas size
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      resolve();
    };
  });
}

// Create and configure MediaPipe Hands
function startHands() {
  const hands = new Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
  });

  hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 1,
    minDetectionConfidence: 0.6,
    minTrackingConfidence: 0.6
  });

  hands.onResults(async (results) => {
    // draw camera frame (clear canvas)
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!results.multiHandLandmarks || results.multiHandLandmarks.length === 0) {
      detectionText.textContent = "No hands detected";
      // keep previous predictionText as-is
      return;
    }

    const count = results.multiHandLandmarks.length;
    detectionText.textContent = `${count} Hand(s) detected`;

    // process each detected hand
    for (let index = 0; index < results.multiHandLandmarks.length; index++) {
      const landmarks = results.multiHandLandmarks[index];

      // choose color per hand
      const colors = ["#00FF00", "#00AAFF"];
      const handColor = colors[index % colors.length];

      // draw connectors + landmarks
      drawConnectors(ctx, landmarks, HAND_CONNECTIONS, { color: handColor, lineWidth: 3 });
      drawLandmarks(ctx, landmarks, { color: "#FF0000", lineWidth: 2 });

      // compute bounding box in pixels
      const xs = landmarks.map(p => p.x * canvas.width);
      const ys = landmarks.map(p => p.y * canvas.height);
      const minX = Math.min(...xs);
      const minY = Math.min(...ys);
      const maxX = Math.max(...xs);
      const maxY = Math.max(...ys);
      const width = maxX - minX;
      const height = maxY - minY;

      // draw rectangle and handedness if available
      ctx.strokeStyle = handColor;
      ctx.lineWidth = 2;
      ctx.strokeRect(minX - 8, minY - 8, width + 16, height + 16);

      const handedness = (results.multiHandedness && results.multiHandedness[index] && results.multiHandedness[index].label) || "";
      if (handedness) {
        ctx.fillStyle = handColor;
        ctx.font = "18px Arial";
        ctx.fillText(`${handedness} Hand`, minX - 8, Math.max(20, minY - 12));
      }

      // prepare feature vector
      const flat = [];
      landmarks.forEach(p => flat.push(p.x, p.y, p.z));

      // If model is loaded, predict — otherwise skip
      if (modelReady) {
        try {
          const result = await predictLandmarkVector(flat);
          if (result) {
            predictionText.textContent = `${result.label} (${(result.confidence * 100).toFixed(1)}%)`;
            // draw label on canvas
            ctx.fillStyle = "yellow";
            ctx.font = "28px Arial";
            // clamp text position inside canvas
            const tx = Math.max(8, Math.min(canvas.width - 120, minX));
            const ty = Math.max(28, minY - 20);
            ctx.fillText(result.label, tx, ty);
          } else {
            predictionText.textContent = "Prediction failed";
          }
        } catch (err) {
          console.error("Prediction error:", err);
          predictionText.textContent = "Prediction error";
        }
      } else {
        predictionText.textContent = "Model not loaded — no prediction";
      }
    } // end for each hand
  }); // end onResults

  // start camera feed into hands
  const cameraFeed = new Camera(video, {
    onFrame: async () => {
      await hands.send({ image: video });
    },
    width: canvas.width,
    height: canvas.height
  });
  cameraFeed.start();
}
