"""The few signal-processing routines Studio needs, in plain NumPy.

Tempo and beat tracking follow the algorithms in librosa (ISC licence, see
NOTICE), rewritten without compiled extensions so they run inside a browser.
"""
import numpy as np
from scipy.signal import fftconvolve


def frames(y, size, hop=1):
    """Overlapping windows without copying. A browser cannot address the full sliding view first."""
    y = np.ascontiguousarray(y)
    count = 1 + (len(y) - size) // hop
    return np.lib.stride_tricks.as_strided(y, (count, size), (hop * y.itemsize, y.itemsize), writeable=False)


def _mel_filters(sr, n_fft, n_mels):
    """Slaney-style triangular filters, area normalised."""
    linear, knee, log_step = 200.0 / 3, 1000.0, np.log(6.4) / 27

    def to_mel(hz):
        return knee / linear + np.log(hz / knee) / log_step if hz >= knee else hz / linear

    mels = np.linspace(0.0, to_mel(sr / 2), n_mels + 2)
    edges = np.where(mels >= knee / linear, knee * np.exp(log_step * (mels - knee / linear)), linear * mels)
    ramps = edges[:, None] - np.fft.rfftfreq(n_fft, 1 / sr)
    gaps = np.diff(edges)[:, None]
    weights = np.maximum(0, np.minimum(-ramps[:-2] / gaps[:-1], ramps[2:] / gaps[1:]))
    return (weights * (2.0 / (edges[2:] - edges[:-2]))[:, None]).astype(np.float32)


def onset_strength(y, sr, hop, n_fft=2048, n_mels=128):
    """Mean rise in mel-band loudness between neighbouring frames."""
    padded = np.pad(np.asarray(y, np.float32), n_fft // 2)
    parts = frames(padded, n_fft, hop)
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)
    filters = _mel_filters(sr, n_fft, n_mels)
    mel = np.empty((len(parts), n_mels), np.float32)
    for first in range(0, len(parts), 1024):
        power = np.abs(np.fft.rfft(parts[first:first + 1024] * window, axis=1)).astype(np.float32) ** 2
        mel[first:first + 1024] = power @ filters.T
    level = 10 * np.log10(np.maximum(1e-10, mel))
    level = np.maximum(level, level.max() - 80)
    rise = np.maximum(0, np.diff(level, axis=0)).mean(axis=1)
    return np.pad(rise, (1 + n_fft // (2 * hop), 0))[:len(level)]


def tempo(onset, sr, hop, start_bpm=120.0, seconds=8.0, fastest=320.0):
    """One tempo for the recording, from windowed autocorrelation of its attacks."""
    size = int(seconds * sr // hop)
    n = len(onset)
    padded = np.pad(onset, size // 2, mode="linear_ramp", end_values=0)
    parts = frames(padded, size)[:n]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)
    total = np.zeros(size)
    for first in range(0, n, 1024):
        spectrum = np.fft.rfft(parts[first:first + 1024] * window, 2 * size, axis=1)
        lagged = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :size]
        peak = np.abs(lagged).max(axis=1, keepdims=True)
        total += (lagged / np.where(peak > np.finfo(float).tiny, peak, 1)).sum(axis=0)
    bpms = np.r_[np.inf, 60.0 * sr / (hop * np.arange(1.0, size))]
    with np.errstate(invalid="ignore"):
        prior = -0.5 * (np.log2(bpms) - np.log2(start_bpm)) ** 2
    prior[bpms >= fastest] = -np.inf
    return float(bpms[np.argmax(np.log1p(1e6 * total / n) + prior)])


def beat_track(onset, sr, hop, bpm, tightness=120.0):
    """Frames of the beat sequence that best balances loud attacks and even spacing."""
    if not onset.any():
        return np.empty(0, int)
    period = float(np.round(60.0 * sr / hop / bpm))
    onset = onset / (onset.std(ddof=1) + np.finfo(onset.dtype).tiny)
    reach = np.arange(-period, period + 1)
    score = fftconvolve(onset, np.exp(-0.5 * (reach * 32.0 / period) ** 2), mode="same")
    score[score < 1e-6 * score.max()] = 0  # rounding noise is not an attack
    # Every earlier frame between half a beat and two beats ago could be the last beat.
    nearest, farthest = round(period / 2), int(2 * period + 1)
    lags = np.arange(nearest, farthest + 1)
    cost = tightness * (np.log(lags) - np.log(period)) ** 2
    total, back = score.copy(), np.full(len(score), -1)
    quiet, started = 0.01 * score.max(), False
    # All predecessors of a block shorter than half a beat are already final.
    for first in range(0, len(score), nearest):
        rows = np.arange(first, min(first + nearest, len(score)))
        at = rows[:, None] - lags
        options = np.where(at >= 0, total[np.maximum(at, 0)] - cost, -np.inf)
        best = options.argmax(axis=1)
        value = options[np.arange(len(rows)), best]
        linked = np.isfinite(value)
        total[rows] = score[rows] + np.where(linked, value, 0)
        links = np.where(linked, rows - lags[best], -1)
        if not started:
            loud = np.flatnonzero(score[rows] >= quiet)
            links[:loud[0] if len(loud) else len(rows)] = -1
            started = bool(len(loud))
        back[rows] = links
    peaks = np.flatnonzero((total > np.r_[total[0], total[:-1]]) & (total >= np.r_[total[1:], total[-1]]))
    ends = peaks[total[peaks] >= 0.5 * np.median(total[peaks])] if len(peaks) else peaks
    frame, beats = int(ends[-1]) if len(ends) else len(total) - 1, []
    while frame >= 0:
        beats.append(frame)
        frame = int(back[frame])
    beats = np.array(beats[::-1])
    heard = np.flatnonzero(score > 0)
    return beats[(beats >= heard[0]) & (beats <= heard[-1])]


def loudness(y, frame=2048, hop=512):
    """Root mean square of centred windows."""
    square = np.r_[0.0, np.cumsum(np.pad(np.asarray(y, float), frame // 2) ** 2)]
    starts = np.arange(0, len(square) - frame, hop)
    return np.sqrt(np.maximum(0, square[starts + frame] - square[starts]) / frame)
