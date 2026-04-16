"""Load and merge PISC dataset annotations into a unified index."""

import json
from pathlib import Path
from collections import defaultdict

PISC_DIR = Path(__file__).parent.parent / "data" / "pisc" / "extracted"
IMAGE_DIR = PISC_DIR / "image"

RELATIONSHIP_NAMES = {1: "friends", 2: "family", 3: "couple", 4: "professional", 5: "commercial", 6: "no_relation"}
DOMAIN_NAMES = {1: "intimate", 2: "non-intimate", 3: "no_relation"}

# 4-way taxonomy: collapse friends+family → close_personal, commercial+professional → functional
CATEGORY_MAP = {
    "friends": "intimate",
    "family": "intimate",
    "couple": "intimate",
    "professional": "non-intimate",
    "commercial": "non-intimate",
    "no_relation": "no_relation",  # filtered out during sampling
}
CATEGORY_NAMES = ["Intimate", "Non-intimate"]
CATEGORY_TO_IDX = {"intimate": 0, "non-intimate": 1, "no_relation": 2}


def load_raw():
    """Load all raw PISC annotation files."""
    with open(PISC_DIR / "annotation_image_info.json") as f:
        image_info = {item["id"]: item for item in json.load(f)}
    with open(PISC_DIR / "relationship.json") as f:
        relationships = json.load(f)
    with open(PISC_DIR / "domain.json") as f:
        domains = json.load(f)
    with open(PISC_DIR / "occupation.json") as f:
        occupations = {item["id"]: item["occupation"] for item in json.load(f)}
    with open(PISC_DIR / "relationship_split" / "relation_testidx.json") as f:
        test_ids = [str(x) for x in json.load(f)]
    return image_info, relationships, domains, occupations, test_ids


def build_index():
    """Build a unified per-image index merging all annotations."""
    image_info, relationships, domains, occupations, test_ids = load_raw()

    index = {}
    for img_id_str, pairs in relationships.items():
        img_id = int(img_id_str)
        info = image_info.get(img_id, {})
        entry = {
            "image_id": img_id_str,
            "bboxes": info.get("bbox", []),
            "imgW": info.get("imgW", 0),
            "imgH": info.get("imgH", 0),
            "source": info.get("source", ""),
            "source_id": info.get("source_id", ""),
            "n_people": len(info.get("bbox", [])),
            "occupations": occupations.get(img_id_str, {}),
            "pairs": {},
        }
        for pair_key, rel_label in pairs.items():
            domain_label = domains.get(img_id_str, {}).get(pair_key)
            entry["pairs"][pair_key] = {
                "relationship": rel_label,
                "domain": domain_label,
            }
        index[img_id_str] = entry
    return index, test_ids


def get_image_path(image_id):
    """Get the full path to an image file."""
    return IMAGE_DIR / f"{int(image_id):05d}.jpg"


def build_pair_list(index, image_ids):
    """Flatten the index into a list of individual pairs with all metadata."""
    pairs = []
    for img_id_str in image_ids:
        if img_id_str not in index:
            continue
        entry = index[img_id_str]
        img_area = entry["imgW"] * entry["imgH"]
        if img_area == 0:
            continue

        for pair_key, pair_data in entry["pairs"].items():
            p1, p2 = [int(x) for x in pair_key.split()]
            if p1 - 1 >= entry["n_people"] or p2 - 1 >= entry["n_people"]:
                continue

            bb1 = entry["bboxes"][p1 - 1]
            bb2 = entry["bboxes"][p2 - 1]
            area1 = (bb1[2] - bb1[0]) * (bb1[3] - bb1[1])
            area2 = (bb2[2] - bb2[0]) * (bb2[3] - bb2[1])

            rel_name = RELATIONSHIP_NAMES[pair_data["relationship"]]
            cat = CATEGORY_MAP[rel_name]

            pairs.append({
                "image_id": img_id_str,
                "pair_key": pair_key,
                "person_a_idx": p1 - 1,
                "person_b_idx": p2 - 1,
                "bbox_a": bb1,
                "bbox_b": bb2,
                "relationship": pair_data["relationship"],
                "rel_name": rel_name,
                "category": cat,
                "cat_idx": CATEGORY_TO_IDX[cat],
                "domain": pair_data["domain"],
                "dom_name": DOMAIN_NAMES.get(pair_data["domain"], "unknown"),
                "n_people": entry["n_people"],
                "imgW": entry["imgW"],
                "imgH": entry["imgH"],
                "area_ratio_a": area1 / img_area,
                "area_ratio_b": area2 / img_area,
                "has_occupation": bool(entry["occupations"]),
                "occupations": entry["occupations"],
                "image_path": str(get_image_path(img_id_str)),
                "bboxes_all": entry["bboxes"],
                "pair_labels_all": entry["pairs"],
            })
    return pairs


if __name__ == "__main__":
    index, test_ids = build_index()
    pairs = build_pair_list(index, test_ids)
    print(f"Loaded {len(index)} images, {len(test_ids)} test images, {len(pairs)} test pairs")

    from collections import Counter
    rel_counts = Counter(p["rel_name"] for p in pairs)
    for rel, count in sorted(rel_counts.items(), key=lambda x: -x[1]):
        print(f"  {rel}: {count}")
