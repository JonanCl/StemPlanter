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

    # 4) one note per segment: rounded pitch + leftover bend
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

import pretty_midi

def write_midi(notes, path, program=38, bend_range=2.0):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=program)
    for n in notes:
        inst.notes.append(pretty_midi.Note(
            velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end))
        value = int(np.clip(round(n.bend / bend_range * 8192), -8192, 8191))
        inst.pitch_bends.append(
            pretty_midi.PitchBend(value, max(0.0, n.start - 0.002)))
    if notes:
        inst.pitch_bends.append(pretty_midi.PitchBend(0, notes[-1].end))
    pm.instruments.append(inst)
    pm.write(path)
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=program)
    for n in notes:
        inst.notes.append(pretty_midi.Note(
            velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end))
    pm.instruments.append(inst)
    pm.write(path)