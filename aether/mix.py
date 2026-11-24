from pathlib import Path

from aether.dataprep import iter_text_chunks


def mix_text_files(sources, output_path, chunk_chars=1_000_000):
    """Blend several text files into one, in the proportions asked for.

    sources is a list of (path, wanted_chars). Pieces of about chunk_chars are taken from
    each file in turn, always from the one furthest behind its share, so every part of the
    output (including the last 10% that becomes the validation set) has the same mix.
    A file that runs out early just stops contributing. Returns chars written per file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    readers = {Path(path): iter_text_chunks(path, chunk_chars, ascii_only=False) for path, _ in sources}
    wanted = {Path(path): wanted_chars for path, wanted_chars in sources}
    written = {path: 0 for path in wanted}
    active = [path for path in wanted if wanted[path] > 0]

    with open(output_path, "w", encoding="utf-8") as output_file:
        while active:
            # the file with the smallest fraction of its share done goes next
            path = min(active, key=lambda candidate: written[candidate] / wanted[candidate])
            chunk = next(readers[path], None)
            if chunk is None:
                active.remove(path)  # this file is used up
                continue
            chunk = chunk[: wanted[path] - written[path]]
            if not chunk.endswith("\n\n"):
                chunk = chunk.rstrip("\n") + "\n\n"  # keep a blank line between documents
            output_file.write(chunk)
            written[path] += len(chunk)
            if written[path] >= wanted[path]:
                active.remove(path)
    return written
