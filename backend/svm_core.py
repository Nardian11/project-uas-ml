import cv2
import numpy as np

IMG_SIZE = (128, 128)


class ManualStandardScaler:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0) + 1e-8
        return self

    def transform(self, X):
        mean = getattr(self, "mean_", getattr(self, "mean", 0.0))
        std = getattr(self, "std_", getattr(self, "std", 1.0))
        return (X - mean) / std


class BinarySVM_SMO:
    def __init__(self, C=10.0, gamma="scale", tol=1e-3, max_iter=30000):
        self.C = C
        self.gamma = gamma
        self.tol = tol
        self.max_iter = max_iter

    def _rbf_kernel(self, X1, X2):
        X1_sq = np.sum(X1 ** 2, axis=1, keepdims=True)
        X2_sq = np.sum(X2 ** 2, axis=1)
        sq_dist = np.maximum(X1_sq + X2_sq - 2.0 * np.dot(X1, X2.T), 0.0)
        return np.exp(-self.gamma_ * sq_dist)

    def decision_function(self, X):
        K = self._rbf_kernel(X, self.sv_X_)
        return np.dot(K, self.sv_alpha_ * self.sv_y_) + self.b_


class MultiClassSVM_DAG:
    def __init__(self, C=10.0, gamma="scale", tol=1e-3, max_iter=30000):
        self.C = C
        self.gamma = gamma
        self.tol = tol
        self.max_iter = max_iter

    def predict_dag(self, x_single):
        x_2d = np.atleast_2d(x_single)
        candidates = list(self.classes_)
        last_score = 0.0

        while len(candidates) > 1:
            c1, c2 = int(candidates[0]), int(candidates[-1])
            score = float(self.models_[(c1, c2)].decision_function(x_2d)[0])
            last_score = score

            if score >= 0.0:
                candidates.pop(-1)
            else:
                candidates.pop(0)

        pred_idx = int(candidates[0])
        last_margin = abs(last_score)
        confidence = float(1.0 / (1.0 + np.exp(-last_margin)))
        return pred_idx, confidence


def _compute_hsv_moments(hsv: np.ndarray) -> list:
    moments = []
    for ch_idx in range(3):
        ch = hsv[:, :, ch_idx].astype(np.float64)
        mean_val = float(np.mean(ch))
        std_val = float(np.std(ch))
        skew_val = float(np.mean(((ch - mean_val) / (std_val + 1e-12)) ** 3))
        moments.extend([mean_val, std_val, skew_val])
    return moments


def _compute_glcm_5_numpy(gray: np.ndarray) -> list:
    """GLCM 32-level (4 sudut simetris, jarak 1) dengan NumPy murni."""
    gray_q = (gray // 8).astype(np.int32)
    levels = 32
    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
    i_idx, j_idx = np.ogrid[0:levels, 0:levels]
    diff = i_idx - j_idx
    diff_sq = diff ** 2
    diff_abs = np.abs(diff)

    contrasts, dissimilarities, homogeneities, energies, correlations = [], [], [], [], []

    for dr, dc in offsets:
        r_start_a = max(0, -dr)
        r_end_a = gray_q.shape[0] - max(0, dr)
        c_start_a = max(0, -dc)
        c_end_a = gray_q.shape[1] - max(0, dc)

        a = gray_q[r_start_a:r_end_a, c_start_a:c_end_a]
        b = gray_q[r_start_a + dr:r_end_a + dr, c_start_a + dc:c_end_a + dc]

        flat_idx = a.ravel() * levels + b.ravel()
        counts = np.bincount(flat_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        P = counts + counts.T
        total = P.sum()
        if total > 0:
            P /= total

        contrasts.append(np.sum(P * diff_sq))
        dissimilarities.append(np.sum(P * diff_abs))
        homogeneities.append(np.sum(P / (1.0 + diff_sq)))
        energies.append(np.sqrt(np.sum(P ** 2)))

        mu_i = np.sum(P * i_idx)
        mu_j = np.sum(P * j_idx)
        sig_i = np.sqrt(np.sum(P * ((i_idx - mu_i) ** 2)))
        sig_j = np.sqrt(np.sum(P * ((j_idx - mu_j) ** 2)))
        if sig_i * sig_j > 1e-12:
            corr = np.sum(P * (i_idx - mu_i) * (j_idx - mu_j)) / (sig_i * sig_j)
        else:
            corr = 1.0
        correlations.append(corr)

    return [
        float(np.mean(contrasts)),
        float(np.mean(dissimilarities)),
        float(np.mean(homogeneities)),
        float(np.mean(energies)),
        float(np.mean(correlations)),
    ]


def _compute_lbp_10_numpy(gray: np.ndarray) -> list:
    """Uniform LBP (P=8, R=1) dengan interpolasi bilinear menggunakan NumPy murni."""
    img_f = gray.astype(np.float64)
    H, W = img_f.shape
    pad = np.pad(img_f, 1, mode="constant", constant_values=0.0)

    bits = np.zeros((8, H, W), dtype=np.uint8)
    for p in range(8):
        rr = -np.round(np.sin(2.0 * np.pi * p / 8.0), 5)
        cc = np.round(np.cos(2.0 * np.pi * p / 8.0), 5)

        r0, r1 = int(np.floor(rr)), int(np.ceil(rr))
        c0, c1 = int(np.floor(cc)), int(np.ceil(cc))
        wr, wc = rr - r0, cc - c0

        val = (
            (1.0 - wr) * (1.0 - wc) * pad[1 + r0 : 1 + r0 + H, 1 + c0 : 1 + c0 + W]
            + (1.0 - wr) * wc * pad[1 + r0 : 1 + r0 + H, 1 + c1 : 1 + c1 + W]
            + wr * (1.0 - wc) * pad[1 + r1 : 1 + r1 + H, 1 + c0 : 1 + c0 + W]
            + wr * wc * pad[1 + r1 : 1 + r1 + H, 1 + c1 : 1 + c1 + W]
        )
        bits[p] = (val >= img_f).astype(np.uint8)

    changes = np.sum(bits != np.roll(bits, -1, axis=0), axis=0)
    lbp = np.where(changes <= 2, np.sum(bits, axis=0), 9)

    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
    hist = hist.astype(np.float64)
    hist /= (hist.sum() + 1e-12)
    return hist.tolist()


def extract_features_25d_from_bytes(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File yang diunggah bukan gambar valid.")

    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hsv_mom = _compute_hsv_moments(hsv)
    glcm_5 = _compute_glcm_5_numpy(gray)
    lbp_10 = _compute_lbp_10_numpy(gray)

    m = cv2.moments(gray)
    hu = cv2.HuMoments(m).flatten()
    hu_1 = [float(-np.sign(hu[0]) * np.log10(np.abs(hu[0]) + 1e-12))]

    return np.array(hsv_mom + glcm_5 + lbp_10 + hu_1, dtype=np.float64)