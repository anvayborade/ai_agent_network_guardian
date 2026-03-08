from __future__ import annotations
import numpy as np
import pywt
from scipy.stats import entropy


RAW_FEATURES = [
    'utilization',
    'cpu',
    'temperature',
    'route_flaps',
    'latency',
    'packet_loss',
    'throughput',
]

ENGINEERED_FEATURES = [
    'mean',
    'std',
    'slope',
    'min',
    'max',
    'change_rate',
    'fft_dominant_frequency',
    'spectral_entropy',
    'wavelet_detail_energy_1',
    'wavelet_detail_energy_2',
    'wavelet_detail_energy_3',
]


def _safe_slope(x: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    idx = np.arange(len(x))
    coef = np.polyfit(idx, x, deg=1)
    return float(coef[0])


def _fft_features(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 4:
        return 0.0, 0.0
    centered = x - x.mean()
    spec = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(centered), d=1.0)
    if len(spec) <= 1:
        return 0.0, 0.0
    dom_idx = int(np.argmax(spec[1:]) + 1)
    dom_freq = float(freqs[dom_idx])
    prob = spec / (spec.sum() + 1e-8)
    spec_entropy = float(entropy(prob + 1e-12))
    return dom_freq, spec_entropy


def _wavelet_features(x: np.ndarray, wavelet: str = 'db2', levels: int = 3) -> list[float]:
    x = np.asarray(x, dtype=float)
    max_level = pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len)
    levels = min(levels, max_level) if max_level > 0 else 1
    coeffs = pywt.wavedec(x, wavelet, level=levels)
    detail_coeffs = coeffs[1:]
    energies = [float(np.sum(np.square(c))) for c in detail_coeffs]
    while len(energies) < 3:
        energies.append(0.0)
    return energies[:3]


def extract_window_features(window: np.ndarray) -> np.ndarray:
    # window shape: [window_size, num_raw_features]
    # returns engineered features flattened per raw feature
    feats = []
    for col in range(window.shape[1]):
        x = window[:, col]
        mean = float(np.mean(x))
        std = float(np.std(x))
        slope = _safe_slope(x)
        xmin = float(np.min(x))
        xmax = float(np.max(x))
        change_rate = float(np.mean(np.abs(np.diff(x)))) if len(x) > 1 else 0.0
        dom_freq, spec_entropy = _fft_features(x)
        wav = _wavelet_features(x)
        feats.extend([mean, std, slope, xmin, xmax, change_rate, dom_freq, spec_entropy, *wav])
    return np.asarray(feats, dtype=np.float32)


def make_windows(node_series: np.ndarray, labels: np.ndarray, window_size: int):
    # node_series: [T, N, F]
    # labels: [T, N]
    # Returns arrays for TCN training across all nodes.
    T, N, F = node_series.shape
    raw_windows, engineered, y, meta = [], [], [], []
    for node_id in range(N):
        for t in range(window_size - 1, T):
            window = node_series[t - window_size + 1 : t + 1, node_id, :]
            raw_windows.append(window.astype(np.float32))
            engineered.append(extract_window_features(window))
            y.append(int(labels[t, node_id]))
            meta.append((int(t), int(node_id)))
    return (
        np.stack(raw_windows).astype(np.float32),
        np.stack(engineered).astype(np.float32),
        np.asarray(y, dtype=np.int64),
        meta,
    )
