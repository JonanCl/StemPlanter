from transcriber import transcribe_bass
from transcriber  import write_midi

bass_path = "separated/htdemucs/LastChristmas/bass.wav"
notes = transcribe_bass(bass_path)

print(f"Found {len(notes)} notes")
for n in notes[:15]:
    print(n.pitch, round(n.start, 2), round(n.end, 2))

write_midi(notes, "bass_test.mid")
print("Wrote bass_test.mid")