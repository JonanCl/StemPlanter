import subprocess
from pathlib import Path

def split(audio_path: str, out_dir: str = "separated", model: str = "htdemucs") -> dict[str, Path]:
    subprocess.run(
        ["demucs", "-n", model, "-o", out_dir, audio_path],
        check=True,
    )
    stem_dir = Path(out_dir) / model / Path(audio_path).stem
    return {p.stem: p for p in stem_dir.glob("*.wav")}