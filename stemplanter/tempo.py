import json
from dataclasses import dataclass
from pathlib import Path
import librosa
import numpy as np
from scipy.ndimage import median_filter
import matplotlib
import matplotlib.pyplot as plt

@dataclass
class TempoInfo:
    bpm: float
    beat_times: np.ndarray
    local_bpm: np.ndarray

def analyze_tempo(path: str, start_bpm: float = 120.0, smooth: int = 9) -> TempoInfo:
    y, sr = librosa.load(path, sr=22050, mono=True)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, start_bpm=start_bpm, units="time")
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 4:
        raise ValueError("Couldn't find enough beats to estimate tempo")
    intervals = np.diff(beats)
    local = 60.0 / median_filter(intervals, size=smooth, mode="nearest")
    return TempoInfo(float(60.0 / np.median(intervals)), beats, local)

def save_tempo(info: TempoInfo, out_dir) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tempo.json").write_text(json.dumps({
        "bpm": info.bpm,
        "beat_times": info.beat_times.tolist(),
        "local_bpm": info.local_bpm.tolist(),
    }, indent=2))


    matplotlib.use("Agg")
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(info.beat_times[:-1], info.local_bpm)
    ax.axhline(info.bpm, ls="--", color="gray")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("BPM")
    ax.set_title(f"Tempo (median {info.bpm:.1f} BPM)")
    fig.tight_layout()
    fig.savefig(out / "tempo.png", dpi=120)
    plt.close(fig)


class Timeline:
    def __init__(self, info: TempoInfo, end_time: float, block: int = 8):
        bt = info.beat_times
        self.bpm = info.bpm
        period = 60.0 / info.bpm
        t0 = float(bt[0])
        n0 = max(1, int(round(t0 / period))) if t0 > 0.02 else 0

        idx = np.arange(0, len(bt), block)
        if idx[-1] != len(bt) - 1:
            idx = np.append(idx, len(bt) - 1)
        kt = bt[idx].astype(float)
        kb = n0 + idx.astype(float)
        if n0 > 0:
            kt = np.concatenate([[0.0], kt])
            kb = np.concatenate([[0.0], kb])

        last_t, last_b = kt[-1], kb[-1]
        spb_last = (last_t - kt[-2]) / (last_b - kb[-2])
        t_end = max(end_time, last_t) + 1.0
        self.kt = np.append(kt, t_end)
        self.kb = np.append(kb, last_b + (t_end - last_t) / spb_last)

    def beats(self, t: float) -> float:
        return float(np.interp(t, self.kt, self.kb))

    def tempo_events(self, mode: str, ppq: int = 480):
        if mode == "constant":
            return [(0, int(round(60e6 / self.bpm)))]
        spb = np.diff(self.kt) / np.diff(self.kb)
        return [(int(round(b * ppq)), int(round(s * 1e6)))
                for b, s in zip(self.kb[:-1], spb)]