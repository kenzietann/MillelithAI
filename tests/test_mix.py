import tempfile
from pathlib import Path

from aether.mix import mix_text_files

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    english = folder / "english.txt"
    code = folder / "code.txt"
    english.write_text("".join(f"english document {i} about foxes.\n\n" for i in range(2000)))
    code.write_text("".join(f"def function_{i}():\n    return {i}\n\n" for i in range(2000)))

    output = folder / "mix.txt"
    written = mix_text_files([(english, 30_000), (code, 10_000)], output, chunk_chars=2_000)
    mixed = output.read_text()

    # about the amounts asked for (a piece can add a couple of characters for the blank line)
    assert 30_000 <= written[english] < 30_100 and 10_000 <= written[code] < 10_100, written
    assert len(mixed) == sum(written.values())

    # both kinds of text are spread through the whole file, the end included (that's the validation part)
    last_tenth = mixed[-len(mixed) // 10 :]
    assert "english document" in last_tenth and "def function_" in last_tenth
    assert "english document" in mixed[: len(mixed) // 10] and "def function_" in mixed[: len(mixed) // 10]

    # a source that runs out early just stops, the rest keeps going
    tiny = folder / "tiny.txt"
    tiny.write_text("only a little text.\n\n")
    written = mix_text_files([(english, 5_000), (tiny, 5_000)], folder / "mix2.txt", chunk_chars=1_000)
    assert written[tiny] < 100 and written[english] >= 5_000

print("mix works")
