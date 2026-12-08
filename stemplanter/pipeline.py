from pathlib import Path

from .splitter import split
from .transcriber import transcribe_bass
from .transcriber import write_midi


def run(audio_path: str, out_dir: str = "output",
        model: str = "htdemucs", reuse_stems: bool = True) -> dict:
    audio = Path(audio_path)
    out = Path(out_dir) / audio.stem
    out.mkdir(parents=True, exist_ok=True)

    stem_dir = out / "stems" / model / audio.stem
    if reuse_stems and stem_dir.exists() and any(stem_dir.glob("*.wav")):
        print("1/3 Reusing existing stems")
        stems = {p.stem: p for p in stem_dir.glob("*.wav")}
    else:
        print("1/3 Splitting stems (this takes a while)...")
        stems = split(str(audio), str(out / "stems"), model)

    print("2/3 Transcribing bass...")
    bass_notes = transcribe_bass(str(stems["bass"]))
    print(f"    found {len(bass_notes)} notes")

    print("3/3 Writing MIDI...")
    bass_midi = out / "bass.mid"
    write_midi(bass_notes, str(bass_midi))

    print(f"Done. Output in {out}")
    return {"stems": stems, "bass_notes": bass_notes, "bass_midi": bass_midi}