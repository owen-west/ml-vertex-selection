import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.slicing import load_mesh, generate_slices


ABC_DIR = ROOT / "data" / "raw" / "abc" / "obj"
OUTPUT_DIR = ROOT / "data" / "slices"


def get_output_dir(mesh_path):
    relative_path = mesh_path.relative_to(ABC_DIR)

    return OUTPUT_DIR / relative_path.parent / mesh_path.stem


def is_processed(mesh_path):
    return (get_output_dir(mesh_path) / ".complete").exists()


def main():
    parser = argparse.ArgumentParser(
        description="Generate unique simplified 2D slices from ABC meshes"
    )

    parser.add_argument(
        "--max-meshes",
        type=int,
        default=100,
        help="Number of additional meshes to process"
    )

    parser.add_argument(
        "--slices-per-axis",
        type=int,
        default=5,
        help="Number of slicing planes per coordinate axis"
    )

    parser.add_argument(
        "--simplify-tolerance",
        type=float,
        default=1e-8,
        help="Tolerance for removing redundant vertices"
    )

    parser.add_argument(
        "--duplicate-tolerance",
        type=float,
        default=1e-6,
        help="Tolerance for identifying duplicate slices"
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate previously processed meshes"
    )

    args = parser.parse_args()

    # Validate arguments
    if args.max_meshes < 1:
        parser.error("--max-meshes must be positive")

    if args.slices_per_axis < 1:
        parser.error("--slices-per-axis must be positive")

    if args.simplify_tolerance <= 0:
        parser.error("--simplify-tolerance must be positive")

    if args.duplicate_tolerance <= 0:
        parser.error("--duplicate-tolerance must be positive")

    if not ABC_DIR.exists():
        parser.error(f"ABC dataset directory not found: {ABC_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Find all downloaded OBJ files
    all_meshes = sorted(ABC_DIR.rglob("*.obj"))

    # Identify previously processed and unprocessed meshes
    completed = [
        path for path in all_meshes
        if is_processed(path)
    ]

    pending = [
        path for path in all_meshes
        if not is_processed(path)
    ]

    if args.force:
        mesh_paths = all_meshes[:args.max_meshes]
    else:
        mesh_paths = pending[:args.max_meshes]

    print("=" * 50)
    print("ABC Slice Generation")
    print("=" * 50)
    print(f"Total available meshes: {len(all_meshes)}")
    print(f"Previously processed:   {len(completed)}")
    print(f"Remaining meshes:       {len(pending)}")
    print(f"Meshes to process:      {len(mesh_paths)}")
    print(f"Slices per axis:        {args.slices_per_axis}")
    print(f"Simplify tolerance:     {args.simplify_tolerance}")
    print(f"Duplicate tolerance:    {args.duplicate_tolerance}")
    print(f"Force regeneration:     {args.force}")
    print("=" * 50)

    if not mesh_paths:
        print("No meshes to process.")
        return

    total_slices = 0
    successful_meshes = 0
    failed_meshes = 0
    empty_meshes = 0

    for i, path in enumerate(mesh_paths):
        shape_id = path.parent.name
        relative_path = path.relative_to(ABC_DIR)

        output_dir = get_output_dir(path)
        output_dir.mkdir(parents=True, exist_ok=True)

        marker = output_dir / ".complete"

        print(
            f"[{i + 1}/{len(mesh_paths)}] "
            f"Processing {shape_id}",
            end="",
            flush=True
        )

        try:
            # Remove completion marker before regeneration
            marker.unlink(missing_ok=True)

            # Remove stale slices from previous incomplete runs
            for old_slice in output_dir.glob("*.json"):
                old_slice.unlink()

            mesh = load_mesh(path)

            slice_count = 0

            # Generate simplified, unique slices
            for section in generate_slices(
                    mesh,
                    slices_per_axis=args.slices_per_axis,
                    simplify_tolerance=args.simplify_tolerance,
                    duplicate_tolerance=args.duplicate_tolerance
            ):
                axis = section["axis"]
                index = section["slice_index"]

                section["shape_id"] = shape_id
                section["source_mesh"] = str(relative_path)

                output_path = (
                        output_dir / f"{axis}_{index:02d}.json"
                )

                with output_path.open("w") as f:
                    json.dump(section, f)

                slice_count += 1

            # Mark the mesh as completely processed
            marker.touch()

            total_slices += slice_count
            successful_meshes += 1

            if slice_count == 0:
                empty_meshes += 1

            print(f" -> {slice_count} unique slices")

        except Exception as e:
            failed_meshes += 1
            print(f" -> FAILED: {e}")

    print()
    print("=" * 50)
    print("Generation Summary")
    print("=" * 50)
    print(f"Successfully processed: {successful_meshes}")
    print(f"Failed meshes:          {failed_meshes}")
    print(f"Meshes with no slices:  {empty_meshes}")
    print(f"Total new slices:       {total_slices}")

    if successful_meshes > 0:
        average = total_slices / successful_meshes
        print(f"Average slices/mesh:    {average:.2f}")

    print(f"Output directory:       {OUTPUT_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    main()