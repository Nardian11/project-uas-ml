import os
import time
import pickle
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from svm_core import (
    BinarySVM_SMO,
    MultiClassSVM_DAG,
    ManualStandardScaler,
    extract_features_25d_from_bytes,
)

app = FastAPI(title="Klasifikasi 6 Jenis Buah - Full DAGSVM 25D")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "BinarySVM_SMO":
            return BinarySVM_SMO
        if name == "MultiClassSVM_DAG":
            return MultiClassSVM_DAG
        if name == "ManualStandardScaler":
            return ManualStandardScaler
        return super().find_class(module, name)


MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

with open(MODEL_PATH, "rb") as f:
    pkg = CustomUnpickler(f).load()

model = pkg["model"]
class_names = pkg.get("classes", ["Apple", "Banana", "Guava", "Lime", "Orange", "Pomegranate"])
scaler = pkg.get("scaler", None)
mean_25 = pkg.get("mean", None)
std_25 = pkg.get("std", None)


@app.get("/")
def health_check():
    return {
        "status": "OK",
        "classes": class_names,
    }


@app.post("/predict")
async def predict_fruit(file: UploadFile = File(...)):
    try:
        t0 = time.perf_counter()
        image_bytes = await file.read()

        features = extract_features_25d_from_bytes(image_bytes)

        if scaler is not None:
            features_norm = scaler.transform(features)
        else:
            features_norm = (features - mean_25) / std_25

        pred_idx, confidence = model.predict_dag(features_norm)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "predicted_class": class_names[pred_idx],
            "confidence": round(confidence * 100.0, 2),
            "inference_time_ms": round(elapsed_ms, 2),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))