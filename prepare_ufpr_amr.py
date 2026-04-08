import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
EXPECTED_CLASSES = [str(index) for index in range(10)]


def discover_image_files(raw_root):
    return sorted(path for path in raw_root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def infer_split(path):
    lower_parts = [part.lower() for part in path.parts]
    if any(part in {"test", "testing"} for part in lower_parts):
        return "test"
    if any(part in {"train", "training", "validation", "valid", "val"} for part in lower_parts):
        return "train"
    return None


def find_annotation_path(image_path):
    for suffix in (".txt", ".json"):
        candidate = image_path.with_suffix(suffix)
        if candidate.exists():
            return candidate
    return None


def parse_bbox_dict(data):
    if {"x", "y", "w", "h"} <= data.keys():
        return [int(data["x"]), int(data["y"]), int(data["w"]), int(data["h"])]
    if {"left", "top", "width", "height"} <= data.keys():
        return [int(data["left"]), int(data["top"]), int(data["width"]), int(data["height"])]
    if {"xmin", "ymin", "xmax", "ymax"} <= data.keys():
        x_min, y_min, x_max, y_max = (int(data[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
        return [x_min, y_min, x_max - x_min, y_max - y_min]
    return None


def normalize_digit_entry(entry):
    if isinstance(entry, dict):
        label = entry.get("label", entry.get("digit", entry.get("class")))
        bbox = entry.get("bbox")
        if bbox is None:
            bbox = parse_bbox_dict(entry)
        elif isinstance(bbox, dict):
            bbox = parse_bbox_dict(bbox)
        elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            bbox = [int(value) for value in bbox]
        if label is None or bbox is None:
            return None
        return {"label": int(label), "bbox": bbox}
    if isinstance(entry, (list, tuple)) and len(entry) == 5:
        values = [int(value) for value in entry]
        if 0 <= values[0] <= 9:
            return {"label": values[0], "bbox": values[1:]}
        if 0 <= values[-1] <= 9:
            return {"label": values[-1], "bbox": values[:-1]}
    return None


def parse_json_annotation(annotation_path):
    with annotation_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    reading = data.get("reading") or data.get("meter_reading") or data.get("counter_reading")
    digits = data.get("digits") or data.get("digit_annotations") or data.get("annotations") or []
    parsed_digits = [normalize_digit_entry(entry) for entry in digits]
    parsed_digits = [entry for entry in parsed_digits if entry is not None]

    counter_bbox = data.get("counter_bbox") or data.get("counter")
    if isinstance(counter_bbox, dict):
        counter_bbox = parse_bbox_dict(counter_bbox)
    elif isinstance(counter_bbox, (list, tuple)) and len(counter_bbox) == 4:
        counter_bbox = [int(value) for value in counter_bbox]
    else:
        counter_bbox = None

    return str(reading) if reading is not None else None, parsed_digits, counter_bbox


def parse_txt_annotation(annotation_path):
    lines = [line.strip() for line in annotation_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reading = None
    counter_bbox = None
    parsed_digits = []

    for line in lines:
        lower = line.lower()
        if "reading" in lower:
            match = re.search(r"(\d{4,})", line)
            if match:
                reading = match.group(1)
            continue

        numbers = [int(value) for value in re.findall(r"-?\d+", line)]
        if not numbers:
            continue

        if reading is None and len(numbers) == 1 and len(str(numbers[0])) >= 4:
            reading = str(numbers[0])
            continue

        if len(numbers) == 4 and "counter" in lower:
            counter_bbox = numbers
            continue

        if len(numbers) >= 5:
            candidate = normalize_digit_entry(numbers[:5])
            if candidate is not None:
                parsed_digits.append(candidate)
                continue

    return reading, parsed_digits, counter_bbox


def parse_annotation(annotation_path):
    if annotation_path.suffix.lower() == ".json":
        return parse_json_annotation(annotation_path)
    return parse_txt_annotation(annotation_path)


def derive_digit_boxes_from_counter(reading, counter_bbox):
    if reading is None or counter_bbox is None:
        return []
    x, y, width, height = counter_bbox
    if width <= 0 or height <= 0:
        return []
    digit_width = width / len(reading)
    boxes = []
    for index, character in enumerate(reading):
        if not character.isdigit():
            return []
        x0 = int(round(x + index * digit_width))
        x1 = int(round(x + (index + 1) * digit_width))
        boxes.append({"label": int(character), "bbox": [x0, y, max(1, x1 - x0), height]})
    return boxes


def crop_digit(image, bbox, padding):
    x, y, width, height = bbox
    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(image.width, x + width + padding)
    y1 = min(image.height, y + height + padding)
    if x1 <= x0 or y1 <= y0:
        return None
    return image.crop((x0, y0, x1, y1))


def prepare_output_dirs(output_root):
    for split in ("train", "test"):
        for class_name in EXPECTED_CLASSES:
            (output_root / split / class_name).mkdir(parents=True, exist_ok=True)


def clear_existing_pngs(output_root):
    for path in output_root.rglob("*.png"):
        path.unlink()


def build_samples(raw_root, output_root, padding):
    image_paths = discover_image_files(raw_root)
    if not image_paths:
        raise FileNotFoundError(f"No image files found under {raw_root}")

    stats = Counter()
    skipped = []
    prepare_output_dirs(output_root)
    clear_existing_pngs(output_root)

    for image_path in image_paths:
        split = infer_split(image_path)
        if split is None:
            skipped.append({"image": str(image_path), "reason": "could_not_infer_split"})
            continue

        annotation_path = find_annotation_path(image_path)
        if annotation_path is None:
            skipped.append({"image": str(image_path), "reason": "missing_annotation"})
            continue

        reading, parsed_digits, counter_bbox = parse_annotation(annotation_path)
        if not parsed_digits:
            parsed_digits = derive_digit_boxes_from_counter(reading, counter_bbox)

        if not parsed_digits:
            skipped.append({"image": str(image_path), "reason": "no_digit_annotations"})
            continue

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            for digit_index, digit in enumerate(parsed_digits):
                label = digit["label"]
                if not 0 <= label <= 9:
                    skipped.append({"image": str(image_path), "reason": f"invalid_label_{label}"})
                    continue
                crop = crop_digit(image, digit["bbox"], padding)
                if crop is None:
                    skipped.append({"image": str(image_path), "reason": "invalid_crop"})
                    continue
                output_path = output_root / split / str(label) / f"{image_path.stem}_digit_{digit_index}.png"
                crop.save(output_path)
                stats[(split, str(label))] += 1

    return stats, skipped


def validate_prepared_dataset(output_root):
    missing = []
    for split in ("train", "test"):
        for class_name in EXPECTED_CLASSES:
            class_dir = output_root / split / class_name
            if not class_dir.exists() or not any(class_dir.iterdir()):
                missing.append(str(class_dir))
    return missing


def save_summary(output_root, raw_root, stats, skipped, seed, padding):
    serializable_stats = {
        split: {class_name: stats[(split, class_name)] for class_name in EXPECTED_CLASSES}
        for split in ("train", "test")
    }
    summary = {
        "raw_root": str(raw_root),
        "output_root": str(output_root),
        "seed": seed,
        "padding": padding,
        "stats": serializable_stats,
        "skipped_count": len(skipped),
        "skipped_examples": skipped[:50],
    }
    with (output_root / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Prepare UFPR-AMR digit crops for the benchmark.")
    parser.add_argument("--raw-root", required=True, help="Path to the extracted UFPR-AMR dataset root.")
    parser.add_argument("--output-root", default="data/ufpr_amr_digits", help="Where to store digit-level crops.")
    parser.add_argument("--padding", type=int, default=2, help="Extra pixels added around each digit box.")
    parser.add_argument("--seed", type=int, default=42, help="Recorded in metadata for reproducibility.")
    args = parser.parse_args()

    raw_root = Path(args.raw_root).resolve()
    output_root = Path(args.output_root).resolve()
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw UFPR-AMR root does not exist: {raw_root}")

    random.seed(args.seed)
    stats, skipped = build_samples(raw_root, output_root, padding=args.padding)
    missing = validate_prepared_dataset(output_root)
    save_summary(output_root, raw_root, stats, skipped, args.seed, args.padding)

    print(f"Prepared UFPR-AMR digit crops at: {output_root}")
    for split in ("train", "test"):
        counts = ", ".join(f"{digit}:{stats[(split, digit)]}" for digit in EXPECTED_CLASSES)
        print(f"{split} -> {counts}")
    print(f"Skipped files: {len(skipped)}")
    if missing:
        print("Warning: the following class folders are empty:")
        for path in missing:
            print(f"  - {path}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
