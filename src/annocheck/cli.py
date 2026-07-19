#!/usr/bin/env python3
"""annocheck — Validate YOLO-format CV datasets for common annotation issues.

Detects:
  - Missing image files (annotation references a nonexistent image)
  - Orphaned images (image with no annotations)
  - Out-of-bounds bounding boxes (normalized coords < 0 or > 1)
  - Invalid / out-of-range class IDs
  - Empty annotation files
  - Malformed annotation lines
  - Class distribution overview (counts per class)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path


def _parse_label_line(line: str, line_num: int) -> dict | str:
    """Parse a single YOLO label line. Returns dict on success, error string on failure."""
    line = line.strip()
    if not line:
        return {"error": f"Line {line_num}: empty line"}
    parts = line.split()
    if len(parts) < 5:
        return {"error": f"Line {line_num}: expected 5 values, got {len(parts)}: {line!r}"}
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return {"error": f"Line {line_num}: non-numeric value: {line!r}"}
    cls_id = int(vals[0])
    if cls_id != vals[0]:
        return {"error": f"Line {line_num}: class ID is not integer: {vals[0]}"}
    x_center, y_center, width, height = vals[1], vals[2], vals[3], vals[4]
    issues = []
    if not (0 <= x_center <= 1):
        issues.append(f"x_center={x_center} (expected 0–1)")
    if not (0 <= y_center <= 1):
        issues.append(f"y_center={y_center} (expected 0–1)")
    if not (0 < width <= 1):
        issues.append(f"width={width} (expected 0–1)")
    if not (0 < height <= 1):
        issues.append(f"height={height} (expected 0–1)")
    if width <= 0 or height <= 0:
        issues.append(f"non-positive dimension (w={width}, h={height})")
    return {
        "class_id": cls_id,
        "bbox": (x_center, y_center, width, height),
        "issues": issues,
    }


def validate_dataset(
    labels_dir: Path,
    images_dir: Path | None,
    max_classes: int | None,
    quiet: bool,
) -> dict:
    """Run all validation checks on a YOLO dataset.

    Returns a dict with keys: ``total_labels``, ``total_images``,
    ``total_annotations``, ``class_distribution``, ``errors``, ``warnings``.
    """
    errors: list[str] = []
    warnings: list[str] = []
    total_annotations = 0
    class_counter: Counter = Counter()
    label_files = list(labels_dir.rglob("*.txt"))
    # Exclude dataset.yaml if it somehow ended up here
    label_files = [f for f in label_files if f.suffix == ".txt" and f.name != "dataset.yaml"]

    if not label_files:
        errors.append("No .txt label files found in labels directory")

    # Build set of expected image stems
    image_stems: set[str] = set()
    if images_dir and images_dir.is_dir():
        image_stems = {f.stem for f in images_dir.iterdir() if f.is_file()}

    orphan_detected = False
    for lf in label_files:
        if not quiet:
            pass  # caller prints progress
        lines = lf.read_text().splitlines()
        non_empty = [ln for ln in lines if ln.strip()]
        if not non_empty:
            warnings.append(f"Empty annotation file: {lf}")
            continue
        for i, line in enumerate(non_empty, 1):
            result = _parse_label_line(line, i)
            if isinstance(result, str):  # backward compat
                errors.append(f"{lf.name}:{i}: {result}")
                continue
            if isinstance(result, dict) and "error" in result:
                errors.append(f"{lf.name}:{i}: {result['error']}")
                continue
            total_annotations += 1
            class_counter[result["class_id"]] += 1
            if max_classes is not None and result["class_id"] >= max_classes:
                errors.append(
                    f"{lf.name}: class_id={result['class_id']} >= max_classes={max_classes}"
                )
            if result["issues"]:
                for issue in result["issues"]:
                    warnings.append(f"{lf.name}:{i}: {issue}")

        img_stem = lf.stem
        if image_stems and img_stem not in image_stems:
            errors.append(f"No matching image for annotation file: {lf.name} (stem={img_stem})")

    # Orphaned images (images with no label file)
    orphaned = []
    if image_stems:
        label_stems = {f.stem for f in label_files}
        orphaned = sorted(image_stems - label_stems)
        if orphaned:
            orphan_detected = True

    total_images = len(image_stems) if image_stems else len(label_files)

    return {
        "total_labels": len(label_files),
        "total_images": total_images,
        "total_annotations": total_annotations,
        "orphaned_images": orphaned[:50],  # cap output
        "orphan_count": len(orphaned),
        "orphan_detected": orphan_detected,
        "class_distribution": dict(sorted(class_counter.items())),
        "errors": errors,
        "warnings": warnings,
        "labels_dir": str(labels_dir),
    }


def _print_report(stats: dict, verbose: bool) -> None:
    """Print a human-readable validation report to stdout."""
    # Summary block
    print(f"{'─' * 50}")
    print("  annocheck — Annotation Sanity Report")
    print(f"{'─' * 50}")
    print(f"  Labels directory : {stats['labels_dir']}")
    print(f"  Label files      : {stats['total_labels']}")
    print(f"  Images           : {stats['total_images']}")
    print(f"  Total annotations: {stats['total_annotations']}")
    if stats["total_labels"] > 0 and stats["total_images"] > 0:
        avg_ann = stats["total_annotations"] / stats["total_labels"]
        print(f"  Avg anns/file    : {avg_ann:.1f}")
    print()

    # Errors
    if stats["errors"]:
        print(f"  ❌ ERRORS ({len(stats['errors'])}):")
        for e in stats["errors"][:30]:
            print(f"     • {e}")
        if len(stats["errors"]) > 30:
            print(f"     … and {len(stats['errors']) - 30} more errors")
        print()
    else:
        print("  ✅ No errors found")
        print()

    # Warnings
    if stats["warnings"] and verbose:
        print(f"  ⚠  WARNINGS ({len(stats['warnings'])}):")
        for w in stats["warnings"][:20]:
            print(f"     • {w}")
        if len(stats["warnings"]) > 20:
            print(f"     … and {len(stats['warnings']) - 20} more warnings")
        print()

    # Orphans
    if stats["orphan_detected"]:
        print(f"  🗑  Orphaned images (no label file): {stats['orphan_count']}")
        if verbose and stats["orphaned_images"]:
            for o in stats["orphaned_images"][:10]:
                print(f"     • {o}")
            if len(stats["orphaned_images"]) > 10:
                print(f"     … and {stats['orphan_count'] - 10} more")
        print()

    # Class distribution
    if stats["class_distribution"]:
        print("  📊 Class Distribution:")
        total = sum(stats["class_distribution"].values())
        max_name_len = max(len(str(k)) for k in stats["class_distribution"])
        for cls_id, count in stats["class_distribution"].items():
            pct = count / total * 100
            bar_len = int(pct / 2)
            bar = "█" * bar_len
            print(f"     {cls_id:>{max_name_len}}: {count:6d} ({pct:5.1f}%) {bar}")
        print()

    # Verdict
    if stats["errors"]:
        print(f"  ❌ Dataset has {len(stats['errors'])} error(s). Fix before training.\n")
    else:
        print("  ✅ Dataset looks clean.\n")


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annocheck",
        description="Validate YOLO-format CV datasets. Checks for corrupted labels, "
        "out-of-bounds boxes, missing images, and class mismatches.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  annocheck ./dataset\n"
            "  annocheck --images ./images --labels ./labels --classes 80\n"
            "  annocheck ./dataset --verbose\n"
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Dataset root (expects images/ and labels/ subdirs). Default: current dir.",
    )
    parser.add_argument(
        "--images",
        "-i",
        default=None,
        help="Path to images directory (overrides path/images/).",
    )
    parser.add_argument(
        "--labels",
        "-l",
        default=None,
        help="Path to labels directory (overrides path/labels/).",
    )
    parser.add_argument(
        "--classes",
        "-c",
        type=int,
        default=None,
        help="Max class ID (0-based). Warns if any annotation has ID >= this value.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show warnings and orphan details.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="annocheck 0.1.0",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = setup_parser()
    args = parser.parse_args(argv)

    # Resolve directories
    base = Path(args.path).resolve()
    images_dir = Path(args.images).resolve() if args.images else (base / "images")
    labels_dir = Path(args.labels).resolve() if args.labels else (base / "labels")

    if not labels_dir.is_dir():
        # Try train/labels or val/labels
        for sub in ["train", "val", "test"]:
            candidate = base / sub / "labels"
            if candidate.is_dir():
                labels_dir = candidate
                break
        else:
            print(f"❌ Labels directory not found: {labels_dir}", file=sys.stderr)
            return 1

    if not images_dir.is_dir():
        # Try train/images or val/images
        for sub in ["train", "val", "test"]:
            candidate = base / sub / "images"
            if candidate.is_dir():
                images_dir = candidate
                break
        else:
            images_dir = None  # proceed without image checks

    print(f"🔍 Scanning labels: {labels_dir}", file=sys.stderr)
    if images_dir:
        print(f"🖼️  Matching images: {images_dir}", file=sys.stderr)
    print(file=sys.stderr)

    stats = validate_dataset(labels_dir, images_dir, args.classes, args.verbose)
    _print_report(stats, args.verbose)

    return 1 if stats["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
