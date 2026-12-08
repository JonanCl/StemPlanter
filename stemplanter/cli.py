import argparse
from .pipeline import run
def main():
    p = argparse.ArgumentParser(prog="stemplanter",
                                description="Split a song into stems and MIDI.")
    p.add_argument("audio", help="path to an audio file")
    p.add_argument("-o", "--out", default="output", help="output folder")
    p.add_argument("--model", default="htdemucs", help="demucs model name")
    p.add_argument("--resplit", action="store_true",
                   help="ignore existing stems and split again")
    p.add_argument("--tempo-mode", choices=["map", "constant"], default="map")
    p.add_argument("--tempo-block", type=int, default=8,
               help="beats per tempo anchor (higher = smoother)")
    p.add_argument("--start-bpm", type=float, default=120.0,
               help="hint if the detected tempo is half or double")
    args = p.parse_args()
    run(args.audio, args.out, args.model, reuse_stems=not args.resplit)