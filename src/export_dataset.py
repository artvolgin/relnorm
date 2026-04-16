"""Export RelNorm benchmark data for Kaggle submission.

Samples pairs, annotates images, generates all items, and writes
a self-contained dataset directory ready for Kaggle Dataset upload.

Run from repo root:
    uv run python src/export_dataset.py [n_pairs]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

# Sibling imports from src/ — works when run as a script from repo root
from data_loader import build_index, build_pair_list
from sampler import quality_filter, sample_by_category
from prepare_images import draw_pair_markers
from questions import generate_all_items
from prompts import SYSTEM_PROMPTS, build_single_item_prompt

SEED = 42
OUTPUT_DIR = ROOT / "kaggle" / "relnorm-dataset"


def sanitize_pair_key(pair_key: str) -> str:
    """Convert '1 2' → '1_2' for filenames."""
    return pair_key.replace(" ", "_")


def export(n_pairs: int = 50):
    """Export stratified dataset. n_pairs must be even — split equally
    across intimate and non-intimate categories."""
    assert n_pairs % 2 == 0, "n_pairs must be even for balanced split"
    n_per_category = n_pairs // 2
    print(f"Exporting RelNorm dataset with {n_pairs} pairs "
          f"({n_per_category} intimate + {n_per_category} non-intimate, seed={SEED})...")

    # Load and sample
    print("Loading PISC data...")
    index, test_ids = build_index()
    all_pairs = build_pair_list(index, test_ids)
    filtered = quality_filter(all_pairs)
    pairs = sample_by_category(filtered, n_per_category=n_per_category, seed=SEED)
    print(f"  {len(all_pairs)} raw → {len(filtered)} filtered → {len(pairs)} sampled")

    # Verify balance
    from collections import Counter
    cat_counts = Counter(p["category"] for p in pairs)
    rel_counts = Counter(p["rel_name"] for p in pairs)
    print(f"  Categories: {dict(cat_counts)}")
    print(f"  Relationships: {dict(rel_counts)}")

    # Prepare output directory
    img_dir = OUTPUT_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    items_rows = []
    pairs_meta = []

    for i, pair in enumerate(pairs):
        pair_key_safe = sanitize_pair_key(pair["pair_key"])
        pair_id = f"{pair['image_id']}_{pair_key_safe}"
        image_file = f"images/{pair_id}.jpg"

        # Annotate and save image
        img = draw_pair_markers(pair["image_path"], pair["bbox_a"], pair["bbox_b"])
        img.save(img_dir / f"{pair_id}.jpg", "JPEG", quality=85)

        # Generate all 16 items
        all_items = generate_all_items(pair, n_questions=999, seed=SEED + i)

        for item in all_items:
            is_r1 = item["type"] == "R1"
            has_text = not is_r1 and bool(item.get("text_prefix"))

            # Build prompts for each condition
            # Image condition: system prompt + question (no context prefix)
            prompt_image = SYSTEM_PROMPTS["image"] + "\n\n" + build_single_item_prompt(item)

            # Blind condition: system prompt + question (no context prefix)
            prompt_blind = SYSTEM_PROMPTS["blind"] + "\n\n" + build_single_item_prompt(item)

            # Text condition: system prompt + context + question
            prompt_text = ""
            if has_text:
                prompt_text = (
                    SYSTEM_PROMPTS["text"] + "\n\n"
                    + build_single_item_prompt(item, context_prefix=item.get("text_prefix"))
                )

            items_rows.append({
                "pair_id": pair_id,
                "item_type": item["type"],
                "image_file": image_file,
                "category": pair["category"],
                "rel_name": pair["rel_name"],
                "correct_answer": item["answer"],
                "has_text_condition": has_text,
                "prompt_image": prompt_image,
                "prompt_blind": prompt_blind,
                "prompt_text": prompt_text,
                "options_json": json.dumps(item["options"]),
                "story": item.get("story", ""),
                "question": item["question"],
                "text_prefix": item.get("text_prefix", ""),
                "answer_text": item.get("answer_text", ""),
                "track_target": item.get("track_target", ""),
            })

        pairs_meta.append({
            "pair_id": pair_id,
            "image_id": pair["image_id"],
            "pair_key": pair["pair_key"],
            "category": pair["category"],
            "rel_name": pair["rel_name"],
            "n_people": pair["n_people"],
            "image_file": image_file,
        })

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(pairs)} pairs")

    # Write items.csv
    import csv
    csv_path = OUTPUT_DIR / "items.csv"
    fieldnames = list(items_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(items_rows)

    # Write pairs.json
    with open(OUTPUT_DIR / "pairs.json", "w") as f:
        json.dump(pairs_meta, f, indent=2)

    # Write dataset README
    readme = f"""# RelNorm Benchmark Dataset

A visual benchmark for relationship-gated social norm understanding in VLMs.

## Contents

- `images/` — {len(pairs)} annotated photographs with Person A (red box) and Person B (blue box)
- `items.csv` — {len(items_rows)} evaluation items (16 per pair × {len(pairs)} pairs)
- `pairs.json` — pair metadata

## Source

Built from the PISC (Photo-based Interaction-based Social Connection) dataset.
Quality-filtered and stratified-sampled across 5 relationship types.

## Item Types

- **R1**: Perception baseline — binary relationship classification (intimate vs non-intimate)
- **Q1.1–Q1.3**: Intimacy-gated norms (disclosure, trust, borrowing)
- **Q2.1–Q2.3**: Tone disambiguation (teasing, concern, criticism)
- **Q3.1–Q3.3**: Intervention/correction (factual, appearance, advice)
- **Q4.1–Q4.3**: Formality register (greeting, parting, bad news)
- **Q5.1–Q5.3**: Favor/imposition weight (help, errand, staying over)

## Conditions

Each item has pre-built prompts for three conditions:
- `prompt_image` — model sees the annotated photograph
- `prompt_blind` — text only, no image (guessing baseline)
- `prompt_text` — told the relationship in words (reasoning ceiling)
"""
    with open(OUTPUT_DIR / "README.md", "w") as f:
        f.write(readme)

    print(f"\nExport complete:")
    print(f"  Images: {len(pairs)}")
    print(f"  Items:  {len(items_rows)}")
    print(f"  Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    export(n)
