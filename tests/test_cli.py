"""Tests for annocheck — annotation sanity checker."""

from pathlib import Path

import pytest

from annocheck.cli import _parse_label_line, main, validate_dataset

# ---------------------------------------------------------------------------
# _parse_label_line tests
# ---------------------------------------------------------------------------

class TestParseLabelLine:
    def test_valid_normal(self):
        result = _parse_label_line("0 0.5 0.5 0.2 0.3", 1)
        assert isinstance(result, dict)
        assert result["class_id"] == 0
        assert result["bbox"] == (0.5, 0.5, 0.2, 0.3)
        assert result["issues"] == []

    def test_valid_multiple_classes(self):
        result = _parse_label_line("4 0.1 0.2 0.05 0.1", 1)
        assert result["class_id"] == 4
        assert result["issues"] == []

    def test_empty_line(self):
        result = _parse_label_line("", 1)
        assert isinstance(result, dict)
        assert "error" in result

    def test_too_few_values(self):
        result = _parse_label_line("0 0.5 0.5", 1)
        assert isinstance(result, dict)
        assert "error" in result

    def test_non_numeric(self):
        result = _parse_label_line("0 abc 0.5 0.2 0.3", 1)
        assert isinstance(result, dict)
        assert "error" in result

    def test_non_integer_class(self):
        result = _parse_label_line("1.5 0.5 0.5 0.2 0.3", 2)
        assert isinstance(result, dict)
        assert "error" in result

    def test_x_center_out_of_bounds(self):
        result = _parse_label_line("0 1.5 0.5 0.2 0.3", 1)
        assert isinstance(result, dict)
        assert "x_center=1.5" in result["issues"][0]

    def test_negative_width(self):
        result = _parse_label_line("0 0.5 0.5 -0.1 0.3", 1)
        assert isinstance(result, dict)
        assert any("width" in i for i in result["issues"])

    def test_zero_width(self):
        result = _parse_label_line("0 0.5 0.5 0 0.3", 1)
        assert isinstance(result, dict)
        # zero width should be flagged
        assert result["issues"]

    def test_negative_coordinate(self):
        result = _parse_label_line("0 -0.1 0.5 0.2 0.3", 1)
        assert isinstance(result, dict)
        assert any("x_center" in i for i in result["issues"])

    def test_valid_float_class_id_fails(self):
        result = _parse_label_line("2.7 0.5 0.5 0.2 0.3", 1)
        assert isinstance(result, dict)
        assert "error" in result


# ---------------------------------------------------------------------------
# validate_dataset integration tests
# ---------------------------------------------------------------------------

def _make_yolo_dataset(
    tmp_path: Path,
    images: list[str],
    labels: dict[str, list[str]],
    class_map: dict[int, str] | None = None,
) -> tuple[Path, Path]:
    """Create a minimal YOLO dataset at tmp_path.

    Args:
        images: image filenames (e.g. ["img001.jpg", "img002.png"])
        labels: mapping from label file stem to list of label lines
        class_map: optional, written as dataset.yaml

    Returns: (images_dir, labels_dir)
    """
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    for img in images:
        (img_dir / img).write_text("fake image data")

    for stem, lines in labels.items():
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines))

    if class_map:
        import yaml  # only needed when class_map is provided
        (tmp_path / "dataset.yaml").write_text(yaml.dump({"names": class_map}))

    return img_dir, lbl_dir


class TestValidateDataset:
    def test_clean_dataset(self, tmp_path):
        """A well-formed dataset should produce no errors."""
        img_dir, lbl_dir = _make_yolo_dataset(
            tmp_path,
            images=["img001.jpg", "img002.jpg"],
            labels={
                "img001": ["0 0.5 0.5 0.2 0.3"],
                "img002": ["1 0.3 0.4 0.1 0.2", "1 0.7 0.8 0.15 0.25"],
            },
        )
        stats = validate_dataset(lbl_dir, img_dir, max_classes=None, quiet=False)
        assert stats["errors"] == []
        assert stats["total_labels"] == 2
        assert stats["total_annotations"] == 3
        assert stats["class_distribution"] == {0: 1, 1: 2}

    def test_missing_image(self, tmp_path):
        """Label file with no matching image should be an error."""
        img_dir, lbl_dir = _make_yolo_dataset(
            tmp_path,
            images=["img001.jpg"],
            labels={
                "img001": ["0 0.5 0.5 0.2 0.3"],
                "missing_img": ["1 0.3 0.4 0.1 0.2"],
            },
        )
        stats = validate_dataset(lbl_dir, img_dir, max_classes=None, quiet=False)
        error_msgs = [e for e in stats["errors"] if "No matching image" in e]
        assert len(error_msgs) >= 1
        assert "missing_img" in error_msgs[0]

    def test_orphaned_images(self, tmp_path):
        """Image with no label file should be reported as orphaned."""
        img_dir, lbl_dir = _make_yolo_dataset(
            tmp_path,
            images=["img001.jpg", "img002.jpg", "img003.jpg"],
            labels={
                "img001": ["0 0.5 0.5 0.2 0.3"],
                "img002": ["1 0.3 0.4 0.1 0.2"],
            },
        )
        stats = validate_dataset(lbl_dir, img_dir, max_classes=None, quiet=False)
        assert stats["orphan_detected"]
        assert "img003" in stats["orphaned_images"]

    def test_out_of_bounds_bbox(self, tmp_path):
        """Bounding box with coordinates outside [0,1] should generate warnings."""
        img_dir, lbl_dir = _make_yolo_dataset(
            tmp_path,
            images=["img001.jpg"],
            labels={"img001": ["0 1.5 0.5 0.2 0.3"]},
        )
        stats = validate_dataset(lbl_dir, img_dir, max_classes=None, quiet=False)
        assert len(stats["warnings"]) >= 1
        assert any("x_center=1.5" in w for w in stats["warnings"])

    def test_class_id_exceeds_max(self, tmp_path):
        """Class ID >= max_classes should produce an error."""
        img_dir, lbl_dir = _make_yolo_dataset(
            tmp_path,
            images=["img001.jpg"],
            labels={"img001": ["80 0.5 0.5 0.2 0.3"]},
        )
        stats = validate_dataset(lbl_dir, img_dir, max_classes=80, quiet=False)
        error_msgs = [e for e in stats["errors"] if "class_id=80 >= max_classes=80" in e]
        assert len(error_msgs) >= 1

    def test_empty_label_file(self, tmp_path):
        """An empty label file should produce a warning."""
        img_dir, lbl_dir = _make_yolo_dataset(
            tmp_path,
            images=["img001.jpg", "img002.jpg"],
            labels={"img001": [], "img002": ["0 0.5 0.5 0.2 0.3"]},
        )
        stats = validate_dataset(lbl_dir, img_dir, max_classes=None, quiet=False)
        assert any("Empty annotation file" in w for w in stats["warnings"])

    def test_malformed_label_line(self, tmp_path):
        """A label line with non-numeric values should produce an error."""
        img_dir, lbl_dir = _make_yolo_dataset(
            tmp_path,
            images=["img001.jpg"],
            labels={"img001": ["0 abc 0.5 0.2 0.3"]},
        )
        stats = validate_dataset(lbl_dir, img_dir, max_classes=None, quiet=False)
        assert len(stats["errors"]) >= 1
        assert any("non-numeric" in e for e in stats["errors"])

    def test_no_labels_dir(self, tmp_path):
        """A missing labels directory should produce errors."""
        lbl_dir = tmp_path / "nonexistent"
        lbl_dir.mkdir()  # create empty dir
        stats = validate_dataset(lbl_dir, None, max_classes=None, quiet=False)
        assert len(stats["errors"]) >= 1
        assert "No .txt label files found" in stats["errors"][0]

    def test_multiple_classes_distribution(self, tmp_path):
        """Class distribution should be accurately counted."""
        img_dir, lbl_dir = _make_yolo_dataset(
            tmp_path,
            images=[f"img{i:03d}.jpg" for i in range(10)],
            labels={
                f"img{i:03d}": [f"{i % 3} 0.5 0.5 0.2 0.3"]
                for i in range(10)
            },
        )
        stats = validate_dataset(lbl_dir, img_dir, max_classes=None, quiet=False)
        assert stats["class_distribution"] == {0: 4, 1: 3, 2: 3}


# ---------------------------------------------------------------------------
# CLI integration test
# ---------------------------------------------------------------------------

class TestCLI:
    def test_main_clean(self, tmp_path):
        img_dir, lbl_dir = _make_yolo_dataset(
            tmp_path,
            images=["img001.jpg"],
            labels={"img001": ["0 0.5 0.5 0.2 0.3"]},
        )
        exit_code = main([str(tmp_path)])
        assert exit_code == 0

    def test_main_with_errors(self, tmp_path):
        img_dir, lbl_dir = _make_yolo_dataset(
            tmp_path,
            images=["img001.jpg"],
            labels={"img001": ["0 1.5 0.5 0.2 0.3"]},  # x_center out of bounds
        )
        exit_code = main([str(tmp_path)])
        # OOB bbox is a warning, not an error — should still pass
        assert exit_code == 0

    def test_main_missing_labels(self, tmp_path):
        (tmp_path / "labels").mkdir()
        (tmp_path / "images").mkdir()
        exit_code = main([str(tmp_path)])
        # No .txt files found
        assert exit_code == 1

    def test_version(self):
        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0
