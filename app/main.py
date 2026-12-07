from fastapi import FastAPI, UploadFile, File
import io
import os
import numpy as np
import onnxruntime as ort
from PIL import Image

app = FastAPI(title="QLB Tree Health Classifier - DinoV2")

MODEL_DIR = os.getenv("MODEL_DIR", "models")
BACKBONE_PATH = os.getenv("BACKBONE_PATH", os.path.join(MODEL_DIR, "dinov2_int8.onnx"))
HEAD_PATH = os.getenv("HEAD_PATH", os.path.join(MODEL_DIR, "head.npz"))

# imagenet mean/std, not included in onnx wts
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

session = ort.InferenceSession(BACKBONE_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

_head = np.load(HEAD_PATH)
W, B = _head["w"], _head["b"]


def extract_dinov2_features(pil_image: Image.Image) -> np.ndarray:
    img_resized = pil_image.convert("RGB").resize((224, 224))
    x = (np.asarray(img_resized, dtype=np.float32) / 255.0 - MEAN) / STD
    x = x.transpose(2, 0, 1)[None]
    return session.run(None, {input_name: x})[0]


def predict_score(features: np.ndarray) -> float:
    logit = features @ W + B
    return float((1.0 / (1.0 + np.exp(-logit)))[0, 0])


@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        features = extract_dinov2_features(image)
        prediction = predict_score(features)

        if prediction >= 0.5:
            label = "INFESTED"
            confidence = prediction * 100
        else:
            label = "HEALTHY"
            confidence = (1 - prediction) * 100

        return {
            "status": "success",
            "label": label,
            "confidence": round(confidence, 2),
            "raw_score": prediction
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}