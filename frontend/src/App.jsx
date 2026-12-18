import { useState, useRef, useEffect } from "react";
import "./App.css";

const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");
const API_URL = `${API_BASE_URL}/predict`;

export default function App() {
  const [activeTab, setActiveTab] = useState("upload"); // "upload" | "camera"
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  // State & Ref untuk Kamera
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const [cameraActive, setCameraActive] = useState(false);

  useEffect(() => {
    if (activeTab !== "camera") {
      stopCamera();
    }
    return () => stopCamera();
  }, [activeTab]);

  const startCamera = async () => {
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setCameraActive(true);
    } catch (err) {
      setError("Gagal mengakses kamera. Pastikan izin kamera di browser aktif.");
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setCameraActive(false);
  };

  const processFile = (selected) => {
    if (!selected) return;
    if (!selected.type.startsWith("image/")) {
      setError("Format file harus berupa gambar (JPG / PNG / WEBP).");
      return;
    }
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError("");
  };

  const handleFileChange = (e) => {
    processFile(e.target.files[0]);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const droppedFile = e.dataTransfer.files[0];
    processFile(droppedFile);
  };

  const sendToApi = async (imageBlob, filename = "fruit.jpg") => {
    setLoading(true);
    setError("");
    const formData = new FormData();
    formData.append("file", imageBlob, filename);

    try {
      const res = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal memproses gambar.");
      setResult(data);
    } catch (err) {
      setError(err.message || "Tidak dapat terhubung ke server FastAPI.");
    } finally {
      setLoading(false);
    }
  };

  const handleUploadPredict = () => {
    if (!file) return;
    sendToApi(file, file.name);
  };

  const handleCaptureAndPredict = () => {
    if (!videoRef.current || !canvasRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;

    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        setPreview(URL.createObjectURL(blob));
        sendToApi(blob, "camera_capture.jpg");
      },
      "image/jpeg",
      0.92
    );
  };

  return (
    <div className="container">
      <header className="header">
        <h1>Klasifikasi 6 Jenis Buah</h1>
        <p>Full DAGSVM • 25 Fitur Spasial</p>
      </header>

      {/* Navigasi 2 Menu */}
      <div className="tabs">
        <button
          className={`tab-btn ${activeTab === "upload" ? "active" : ""}`}
          onClick={() => setActiveTab("upload")}
        >
          1. Unggah File
        </button>
        <button
          className={`tab-btn ${activeTab === "camera" ? "active" : ""}`}
          onClick={() => setActiveTab("camera")}
        >
          2. Kamera Langsung
        </button>
      </div>

      <div className="grid">
        {/* Panel Kiri: Input */}
        <section className="card">
          {activeTab === "upload" ? (
            <>
              <h2>Unggah Foto Buah</h2>
              <label
                className={`upload-box ${isDragging ? "dragging" : ""}`}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
              >
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  hidden
                />
                {preview ? (
                  <img src={preview} alt="Preview" className="media-preview" />
                ) : (
                  <span>
                    {isDragging
                      ? "Lepaskan gambar di sini..."
                      : "Tarik & jatuhkan foto ke sini, atau klik untuk memilih"}
                  </span>
                )}
              </label>
              <button
                className="btn-primary"
                onClick={handleUploadPredict}
                disabled={!file || loading}
              >
                {loading ? "Memproses..." : "Prediksi Buah"}
              </button>
            </>
          ) : (
            <>
              <h2>Ambil dari Kamera</h2>
              <div className="camera-box">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  className="media-preview"
                  style={{ display: cameraActive ? "block" : "none" }}
                />
                {!cameraActive && <span>Kamera belum aktif</span>}
                <canvas ref={canvasRef} hidden />
              </div>

              <div className="btn-row">
                {!cameraActive ? (
                  <button className="btn-secondary" onClick={startCamera}>
                    Aktifkan Kamera
                  </button>
                ) : (
                  <>
                    <button
                      className="btn-primary"
                      onClick={handleCaptureAndPredict}
                      disabled={loading}
                    >
                      {loading ? "Memproses..." : "Ambil Foto & Prediksi"}
                    </button>
                    <button className="btn-outline" onClick={stopCamera}>
                      Matikan
                    </button>
                  </>
                )}
              </div>
            </>
          )}

          {error && <p className="error-msg">{error}</p>}
        </section>

        {/* Panel Kanan: Hasil Prediksi Utama */}
        <section className="card result-card">
          <h2>Hasil Prediksi</h2>

          {!result ? (
            <p className="placeholder">
              Unggah gambar atau ambil foto dari kamera untuk melihat hasil prediksi.
            </p>
          ) : (
            <div className="result-main">
              <span className="result-label">Prediksi Buah</span>
              <div className="result-fruit">{result.predicted_class}</div>
              <div className="confidence-wrap">
                <div className="confidence-bar">
                  <div
                    className="confidence-fill"
                    style={{ width: `${result.confidence}%` }}
                  />
                </div>
                <span className="confidence-text">{result.confidence}%</span>
              </div>
              <span className="inference-meta">
                Waktu komputasi: {result.inference_time_ms} ms
              </span>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}