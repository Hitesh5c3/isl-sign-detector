// ============================================================
// predict_landmarks.js
// Loads TFJS model and predicts ISL gesture from 21 landmarks.
// Exposes: loadLandmarkModel(), loadScaler(), predictLandmarkVector()
// ============================================================

let landmarkModel = null;
let labelList = null;
let scaler = null;

// Load TFJS model directory: expects model/model_landmarks/model.json
async function loadLandmarkModel(modelPath = "model/model_landmarks/model.json") {
  console.log("Loading landmark model from:", modelPath);
  try {
    landmarkModel = await tf.loadLayersModel(modelPath);
    // Warm up (optional)
    try {
      const warm = tf.zeros([1, landmarkModel.inputs[0].shape[1] || 63]);
      const _ = landmarkModel.predict(warm);
      warm.dispose();
      if (_ && _.dispose) _.dispose();
    } catch (e) { /* ignore warm errors */ }

    // Load labels.json (same folder)
    try {
      const folder = modelPath.replace(/model.json$/, "");
      const labelResp = await fetch(folder + "labels.json");
      if (labelResp.ok) {
        labelList = await labelResp.json();
        console.log("Loaded labels:", labelList);
      } else {
        console.warn("labels.json not found at", folder + "labels.json");
      }
    } catch (e) {
      console.warn("Failed to load labels.json:", e);
    }

    console.log("Landmark model loaded.");
    return true;
  } catch (err) {
    console.error("Failed to load landmark model:", err);
    landmarkModel = null;
    throw err;
  }
}

// Optional scaler (mean/std) for normalization
async function loadScaler(scalerPath = "model/model_landmarks/scaler.json") {
  try {
    const resp = await fetch(scalerPath);
    if (!resp.ok) {
      console.warn("Scaler file not found at", scalerPath);
      scaler = null;
      return false;
    }
    scaler = await resp.json();
    console.log("Loaded scaler (mean/std).");
    return true;
  } catch (e) {
    console.warn("Scaler not found or failed to load:", e);
    scaler = null;
    return false;
  }
}

// Normalize numeric array
function normalizeFeatures(arr) {
  const x = arr.map(Number);
  if (scaler && scaler.mean && scaler.std && scaler.mean.length === x.length) {
    const mean = scaler.mean;
    const std = scaler.std;
    return x.map((v, i) => (v - mean[i]) / (std[i] || 1));
  }

  // fallback: z-score on whole vector
  const mean = x.reduce((a, b) => a + b, 0) / x.length;
  const variance = x.reduce((s, v) => s + (v - mean) ** 2, 0) / x.length;
  const std = Math.sqrt(variance) || 1;
  return x.map(v => (v - mean) / std);
}

// Predict from landmark vector [x1,y1,z1, ... x21,y21,z21]
async function predictLandmarkVector(rawVector) {
  if (!landmarkModel) {
    console.error("Model not loaded");
    return null;
  }

  try {
    const xNorm = normalizeFeatures(rawVector);
    const input = tf.tensor2d([xNorm]); // shape [1, N]

    const preds = landmarkModel.predict(input);
    // preds could be tensor or array of tensors
    let scores;
    if (Array.isArray(preds)) {
      // handle array case
      scores = await preds[0].data();
      preds.forEach(p => p.dispose && p.dispose());
    } else {
      scores = await preds.data();
      preds.dispose();
    }

    input.dispose();

    // find max
    let maxIndex = 0;
    let maxScore = scores[0] ?? 0;
    for (let i = 1; i < scores.length; i++) {
      if (scores[i] > maxScore) {
        maxScore = scores[i];
        maxIndex = i;
      }
    }

    const label = labelList && labelList[maxIndex] ? labelList[maxIndex] : String(maxIndex);

    return { label, confidence: maxScore, scores };
  } catch (err) {
    console.error("Prediction error:", err);
    return null;
  }
}

// Export to global scope (already in browser global)
window.loadLandmarkModel = loadLandmarkModel;
window.loadScaler = loadScaler;
window.predictLandmarkVector = predictLandmarkVector;
