import argparse
import subprocess
import shutil
import urllib.request
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]

ABC_DIR = ROOT / "data" / "raw" / "abc"
ARCHIVE_DIR = ABC_DIR / "archives"
OBJ_DIR = ABC_DIR / "obj"

URL_LIST = (
    "https://deep-geometry.github.io/"
    "abc-dataset/data/obj_v00.txt"
)


def get_download_urls():
    with urllib.request.urlopen(URL_LIST) as response:
        lines = response.read().decode("utf-8").splitlines()

    urls = {}

    for line in lines:
        if line.strip():
            url, filename = line.split()
            urls[filename] = url

    return urls


def download_chunk(chunk, urls):
    filename = f"abc_{chunk:04d}_obj_v00.7z"
    archive = ARCHIVE_DIR / filename

    url = urls[filename]

    tqdm.write(f"Downloading chunk {chunk:04d}")

    subprocess.run([
        "curl",
        "--fail",
        "--location",
        "--retry", "5",
        "--continue-at", "-",
        "--output", str(archive),
        url
    ], check=True)

    return archive


def extract_chunk(archive, chunk):
    output_dir = OBJ_DIR / f"{chunk:04d}"
    output_dir.mkdir(parents=True, exist_ok=True)

    executable = shutil.which("7z") or shutil.which("7zz")

    if executable is None:
        raise RuntimeError("7-Zip is not installed")

    tqdm.write(f"Extracting {archive.name}")

    subprocess.run([
        executable,
        "x",
        str(archive),
        f"-o{output_dir}",
        "-bso0",
        "-bsp2",
        "-y"
    ], check=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "count",
        type=int,
        nargs="?",
        default=1,
        help="Number of additional chunks to download"
    )

    parser.add_argument(
        "--keep-archives",
        action="store_true"
    )

    args = parser.parse_args()

    if args.count < 1:
        parser.error("Count must be a positive integer")

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    OBJ_DIR.mkdir(parents=True, exist_ok=True)

    # Find chunks that have already been extracted
    completed = {
        chunk for chunk in range(100)
        if (OBJ_DIR / f"{chunk:04d}" / ".complete").exists()
    }

    # Select the next N missing chunks
    remaining = [
        chunk for chunk in range(100)
        if chunk not in completed
    ]

    chunks = remaining[:args.count]

    existing_meshes = sum(1 for _ in OBJ_DIR.rglob("*.obj"))
    print(f"ABC chunks: 100 total, {len(completed):,} complete, {len(remaining):,} remaining.")
    print(f"Local OBJ meshes: {existing_meshes:,}. Chunks in this run: {len(chunks):,}.", flush=True)

    if not chunks:
        print("All chunks have already been downloaded!")
        return

    urls = get_download_urls()

    for chunk in tqdm(chunks, desc="Download and extract", unit="chunk", disable=None):
        archive = download_chunk(chunk, urls)
        extract_chunk(archive, chunk)

        marker = OBJ_DIR / f"{chunk:04d}" / ".complete"
        marker.touch()

        if args.keep_archives:
            archive.unlink()

        chunk_meshes = sum(1 for _ in marker.parent.rglob("*.obj"))
        tqdm.write(f"Chunk {chunk:04d}: {chunk_meshes:,} OBJ meshes on disk.")

    final_meshes = sum(1 for _ in OBJ_DIR.rglob("*.obj"))
    print(f"Local OBJ meshes: {final_meshes:,} ({final_meshes - existing_meshes:+,} this run).")
    print(f"Completed {len(chunks):,} chunks this run. {len(remaining) - len(chunks):,} remain.")



if __name__ == "__main__":
    main()
