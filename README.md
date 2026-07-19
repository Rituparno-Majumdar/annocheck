# annocheck

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-388bfd?style=for-the-badge&logo=python)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)
![CLI](https://img.shields.io/badge/CLI-ready-2ea043?style=for-the-badge)

**Catch corrupted YOLO annotations before they waste your training runs.**  
*Stop discovering broken labels 3 hours into training. Know your dataset in one command.*

</div>

---

## 😫 The Problem

Every time you start working with a new CV dataset, you have to wonder:

1. **Are the labels correct?** Are bounding boxes inside the image? Are class IDs right?
2. **Are all images present?** Do labels reference files that don't exist?
3. **What's the class balance?** Is your dataset heavily skewed?

Currently the answer is "train and find out" — crashing 3 hours in, or worse, silently training on garbage data and getting a model that performs terribly for reasons you can't diagnose.

---

## ✅ The Solution

**annocheck** validates your YOLO-format dataset in one command. It checks for:

- ❌ **Missing images** — labels referencing nonexistent files
- 🗑️ **Orphaned images** — images with no labels
- 📏 **Out-of-bounds boxes** — coordinates outside [0,1]
- 🆔 **Invalid class IDs** — IDs exceeding your expected range
- 📄 **Empty annotation files**
- ⚠️ **Malformed label lines**
- 📊 **Class distribution summary**

```bash
annocheck ./dataset
```

Done. Clean report in under a second.

---

## 🚀 Quickstart

```bash
git clone https://github.com/Rituparno-Majumdar/annocheck.git
cd annocheck
pip install -e .

# Validate your dataset
annocheck ./my_dataset --verbose

# Check with a specific class limit (80 COCO classes = IDs 0-79)
annocheck ./my_dataset --classes 80
```

### Example

```bash
# Before: Write ad-hoc scripts to check label quality
python check_labels.py  # did it cover everything?

# After:
annocheck ./dataset --verbose
# ──────────────────────────────────────────────────
#   annocheck — Annotation Sanity Report
# ──────────────────────────────────────────────────
#   Label files      : 500
#   Images           : 510
#   Total annotations: 1,234
#   Avg anns/file    : 2.5
#
#   ✅ No errors found
#   ⚠  WARNINGS (3):
#      • img042.txt:1: x_center=1.02 (expected 0–1)
#      • img137.txt:2: width=-0.05 (expected 0–1)
#
#   🗑  Orphaned images (no label file): 10
#
#   📊 Class Distribution:
#        0:    456 (37.0%) ██████████████████
#        1:    234 (19.0%) █████████
#        2:    544 (44.1%) ██████████████████████
```

---

## 📦 Install

```bash
pip install annocheck
# or
pipx install annocheck
```

---

## 🔧 Usage

```
annocheck [OPTIONS] [PATH]

Arguments:
  PATH                      Dataset root (expects images/ and labels/ subdirs)
                            Also scans train/val/test subdirectory structure.

Options:
  --images, -i PATH         Override images directory
  --labels, -l PATH         Override labels directory
  --classes, -c INT         Max class ID (0-based). Flags annotations beyond this.
  --verbose, -v             Show warnings and orphan details
  --version                 Show version and exit
  --help                    Show this message and exit
```

### Directory structure

annocheck auto-detects common YOLO layouts:

```
dataset/
├── images/
│   ├── img001.jpg
│   └── img002.jpg
└── labels/
    ├── img001.txt
    └── img002.txt
```

Or with train/val splits:

```
dataset/
├── train/
│   ├── images/...
│   └── labels/...
├── val/
│   ├── images/...
│   └── labels/...
└── dataset.yaml
```

---

## 🔬 Checks Performed

| Check | Detects | Severity |
|-------|---------|----------|
| Missing image files | Label references non-existent image | ❌ Error |
| Orphaned images | Image with no label file | ⚠️ Warning |
| Out-of-bounds bbox | x_center/y_center/width/height outside [0,1] | ⚠️ Warning |
| Invalid class ID | class_id >= max_classes or non-integer | ❌ Error |
| Empty annotation file | .txt file exists but is empty | ⚠️ Warning |
| Malformed line | Wrong number of values, non-numeric | ❌ Error |
| Class distribution | Count and percentage per class | 📊 Info |

---

## 🧪 Tests

```bash
pytest tests/ -v
```

---

## 📄 License

MIT © [Rituparno Majumdar](https://github.com/Rituparno-Majumdar)
