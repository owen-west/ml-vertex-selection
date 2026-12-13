def count_jsonl_records(path):
    """Count records in the pipeline's newline-terminated JSONL files."""
    with path.open("rb") as stream:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: stream.read(1024 * 1024), b""))
