from dataclasses import dataclass
import librosa
import numpy as np
from scipy.ndimage import median_filter

@dataclass
class Note:
    pitch: int
    start: float
    end: float
    velocity: int = 10
    bend: float = 0.0

def transcribe_bass(path, min_note_len=0.04, smooth=7, jump=0.8,
                    bend_threshold=0.15, correct_tuning=True):
    y, sr = librosa.load(path, sr=22050, mono=True)
    hop = 256
    f0, voiced, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz("E1"), fmax=librosa.note_to_hz("G3"),
        sr=sr, frame_length=4096, hop_length=hop,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop)

    midi = np.full(len(f0), np.nan)
    mask = voiced & ~np.isnan(f0)
    midi[mask] = librosa.hz_to_midi(f0[mask])      # keep the fraction

    # 1) global tuning correction, from the stem's own pitches
    if correct_tuning and mask.any():
        dev = midi[mask] - np.round(midi[mask])    # -0.5..0.5
        offset = np.angle(np.mean(np.exp(2j * np.pi * dev))) / (2 * np.pi)
        midi -= offset
        print(f"Estimated tuning offset: {offset * 100:+.0f} cents")

    # 2) smooth without rounding
    filled = np.where(np.isnan(midi), -1.0, midi)
    sm = median_filter(filled, size=smooth, mode="nearest")
    sm[sm < 0] = np.nan

    # 3) segment: new note at an onset, a gap, or a big pitch jump
    onsets = set(librosa.onset.onset_detect(
        y=y, sr=sr, hop_length=hop, units="frames", backtrack=True))
    segments, a, cur = [], None, []
    for i, m in enumerate(sm):
        if np.isnan(m):
            if a is not None:
                segments.append((a, i)); a, cur = None, []
            continue
        if a is not None and (i in onsets or abs(m - np.median(cur)) > jump):
            segments.append((a, i)); a, cur = None, []
        if a is None:
            a, cur = i, []
        cur.append(m)
    if a is not None:
        segments.append((a, len(sm)))

    notes = []
    for a, b in segments:
        start, end = times[a], times[b - 1] + hop / sr
        if end - start < min_note_len:
            continue
        med = float(np.median(sm[a:b]))
        pitch = int(round(med))
        bend = med - pitch
        if abs(bend) < bend_threshold:
            bend = 0.0
        notes.append(Note(pitch, float(start), float(end), bend=bend))
    return notes


def _set_velocities(notes, y, sr, hop, floor_db=-24.0):
    if not notes:
        return
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    t = librosa.times_like(rms, sr=sr, hop_length=hop)
    peaks = []
    for n in notes:
        seg = rms[(t >= n.start) & (t <= n.end)]
        peaks.append(seg.max() if len(seg) else 1e-6)
    db = 20 * np.log10(np.maximum(peaks, 1e-6))
    rel = db - np.percentile(db, 95)
    for n, r in zip(notes, rel):
        n.velocity = int(np.clip(np.interp(r, [floor_db, 0.0], [30, 120]), 1, 127))


import mido

def write_midi(notes, path, timeline=None, mode="map",
               program=38, bend_range=2.0, ppq=480):
    if timeline is None:
        to_ticks = lambda t: int(round(t * 2 * ppq))
        tempos = [(0, 500000)]
    else:
        to_ticks = lambda t: int(round(timeline.beats(t) * ppq))
        tempos = timeline.tempo_events(mode, ppq)

    ev = []
    for tick, us in tempos:
        ev.append((tick, 0, mido.MetaMessage("set_tempo", tempo=us)))
    ev.append((0, 0, mido.Message("program_change", program=program)))

    for n in notes:
        a = to_ticks(n.start)
        b = max(to_ticks(n.end), a + 1)
        bend = int(np.clip(round(n.bend / bend_range * 8192), -8192, 8191))
        ev.append((a, 2, mido.Message("pitchwheel", pitch=bend)))
        ev.append((a, 3, mido.Message("note_on", note=n.pitch, velocity=n.velocity)))
        ev.append((b, 1, mido.Message("note_off", note=n.pitch, velocity=0)))

    ev.sort(key=lambda e: (e[0], e[1]))
    track, prev = mido.MidiTrack(), 0
    for tick, _, msg in ev:
        track.append(msg.copy(time=tick - prev))
        prev = tick
    track.append(mido.MetaMessage("end_of_track", time=0))

    mid = mido.MidiFile(ticks_per_beat=ppq)
    mid.tracks.append(track)
    mid.save(path)

