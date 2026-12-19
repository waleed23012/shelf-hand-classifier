"""Drift report for the shelf hand classifier.

Drift means live requests no longer look like the training data. For an image
model the live "requests" are camera frames, so this script compares tabular
features of the training crops against requests from a *shifted* camera
scenario: a dimmer store with slightly out-of-focus footage.

Reference  : 150 hand crops (balanced holding/empty) from data/raw/dataset.
Current    : 150 crops from the same dataset, darkened 0.55x, desaturated 0.8x
             and blurred (radius 1.2), pretending they came from a new store.
Variables  : brightness, contrast, saturation, sharpness (Laplacian variance),
             width, height and the model's own output (prob_holding, confidence).

Run from the repository root:

    python drift/drift_report.py                 # reuses drift/reference_features.csv
    python drift/drift_report.py --rebuild-reference

Output: reports/drift_report.html + drift/current_features.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# data/raw is git-ignored (the MERL dataset is not redistributed with the repo).
DATA_DIR = Path(os.getenv("DRIFT_DATA_DIR", ROOT / "data" / "raw" / "dataset"))
REFERENCE_CSV = ROOT / "drift" / "reference_features.csv"
CURRENT_CSV = ROOT / "drift" / "current_features.csv"
REPORT_HTML = ROOT / "reports" / "drift_report.html"
MODEL_PATH = ROOT / "models" / "hand_clf.joblib"

FEATURES = [
    "brightness",
    "contrast",
    "saturation",
    "sharpness",
    "width",
    "height",
    "prob_holding",
    "confidence",
]


def pick_images(n_per_class: int, seed: int) -> list[Path]:
    """Deterministic, balanced sample of holding + empty training crops."""
    rng = np.random.default_rng(seed)
    paths: list[Path] = []
    for label in ("holding", "empty"):
        files = sorted((DATA_DIR / label).glob("*.jpg"))
        if not files:
            raise FileNotFoundError(
                f"No .jpg files in {DATA_DIR / label}. "
                "Set DRIFT_DATA_DIR or restore data/raw/dataset (see README)."
            )
        idx = np.sort(rng.choice(len(files), size=min(n_per_class, len(files)), replace=False))
        paths.extend(files[int(i)] for i in idx)
    return paths


def image_stats(image: Image.Image) -> dict[str, float]:
    rgb = image.convert("RGB")
    gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0
    # 4-neighbour Laplacian: low variance on blurred / motion-smeared frames.
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
    return {
        "brightness": round(float(gray.mean()), 6),
        "contrast": round(float(gray.std()), 6),
        "saturation": round(float(hsv[..., 1].mean()), 6),
        "sharpness": round(float(lap.var()), 6),
        "width": rgb.width,
        "height": rgb.height,
    }


def extract_features(images: list[Image.Image], model) -> pd.DataFrame:
    """Image statistics + the model's own outputs, one row per request."""
    stats = [image_stats(img) for img in images]
    embeddings = model.embedder.embed(images, batch_size=16)
    probs = model.classifier.predict_proba(embeddings)
    holding_idx = model.labels.index("holding")
    rows = []
    for row, p in zip(stats, probs, strict=True):
        row["prob_holding"] = round(float(p[holding_idx]), 6)
        row["confidence"] = round(float(p.max()), 6)
        rows.append(row)
    return pd.DataFrame(rows, columns=FEATURES)


def simulate_new_store(images: list[Image.Image]) -> list[Image.Image]:
    """Shifted requests: dimmer lighting, washed-out colour, soft focus."""
    shifted = []
    for img in images:
        img = ImageEnhance.Brightness(img.convert("RGB")).enhance(0.55)
        img = ImageEnhance.Color(img).enhance(0.8)
        img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
        shifted.append(img)
    return shifted


def build_reference(model, n_per_class: int = 75, seed: int = 7) -> pd.DataFrame:
    paths = pick_images(n_per_class, seed)
    images = [Image.open(p).convert("RGB") for p in paths]
    frames = extract_features(images, model)
    REFERENCE_CSV.parent.mkdir(parents=True, exist_ok=True)
    frames.to_csv(REFERENCE_CSV, index=False)
    return frames


def shifted_requests(model, n_per_class: int = 75, seed: int = 11) -> pd.DataFrame:
    paths = pick_images(n_per_class, seed)
    images = simulate_new_store([Image.open(p).convert("RGB") for p in paths])
    return extract_features(images, model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild-reference",
        action="store_true",
        help="recompute drift/reference_features.csv from data/raw/dataset",
    )
    args = parser.parse_args()

    from evidently import Report
    from evidently.presets import DataDriftPreset

    from src.app.model import HandClassifier

    model = HandClassifier.load(MODEL_PATH)

    if args.rebuild_reference or not REFERENCE_CSV.exists():
        print("Building reference features from training crops...")
        reference = build_reference(model)
    else:
        reference = pd.read_csv(REFERENCE_CSV)

    print("Scoring shifted requests (new dim, blurry store camera)...")
    current = shifted_requests(model)
    CURRENT_CSV.write_text(current.to_csv(index=False), encoding="utf-8")

    snapshot = Report([DataDriftPreset()]).run(
        reference_data=reference[FEATURES],
        current_data=current[FEATURES],
    )
    REPORT_HTML.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(REPORT_HTML))

    summary = pd.DataFrame(
        {
            "reference_mean": reference[FEATURES].mean().round(4),
            "current_mean": current[FEATURES].mean().round(4),
        }
    )
    print(summary.to_string())
    print(f"\nSaved {REPORT_HTML.relative_to(ROOT)}")
    print(f"Saved {CURRENT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
