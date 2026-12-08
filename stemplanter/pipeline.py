from pathlib import Path

from .splitter import split
from .transcriber import transcribe_bass
from .transcriber import write_midi
from .tempo import analyze_tempo, save_tempo, Timeline

def run(audio_path, out_dir="output", model="htdemucs", reuse_stems=True,
        tempo_mode="map", tempo_block=8, start_bpm=120.0):
    audio = Path(audio_path)
    out = Path(out_dir) / audio.stem
    out.mkdir(parents=True, exist_ok=True)

    stem_dir = out / "stems" / model / audio.stem
    if reuse_stems and stem_dir.exists() and any(stem_dir.glob("*.wav")):
        print("1/4 Reusing existing stems")
        stems = {p.stem: p for p in stem_dir.glob("*.wav")}
    else:
        print("1/4 Splitting stems (this takes a while)...")
        stems = split(str(audio), str(out / "stems"), model)

    print("2/4 Transcribing bass...")
    bass_notes = transcribe_bass(str(stems["bass"]))
    print(f"    found {len(bass_notes)} notes")

    print("3/4 Analysing tempo...")
    tempo = analyze_tempo(str(stems["drums"]), start_bpm=start_bpm)
    print(f"    tempo ≈ {tempo.bpm:.1f} BPM")
    save_tempo(tempo, out)

    print("4/4 Writing MIDI...")
    end_time = max((n.end for n in bass_notes), default=0.0)
    timeline = Timeline(tempo, end_time, block=tempo_block)
    bass_midi = out / "bass.mid"
    write_midi(bass_notes, str(bass_midi), timeline, mode=tempo_mode)


    print(f"Done. Output in {out}")
    return {"stems": stems, "bass_notes": bass_notes, "bass_midi": bass_midi}