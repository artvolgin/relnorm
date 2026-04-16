"""Quality filtering and stratified sampling of PISC pairs."""

import json
import random
from collections import defaultdict
from pathlib import Path

from data_loader import build_index, build_pair_list, RELATIONSHIP_NAMES, DOMAIN_NAMES


def quality_filter(pairs):
    """Apply quality filters. Returns list of eligible pairs."""
    filtered = []
    for p in pairs:
        # Filter 1: Image >= 300px on both dimensions
        if p["imgW"] < 300 or p["imgH"] < 300:
            continue
        # Filter 2: 2-5 people
        if p["n_people"] < 2 or p["n_people"] > 5:
            continue
        # Filter 3: Both persons >= 5% of image area
        if min(p["area_ratio_a"], p["area_ratio_b"]) < 0.05:
            continue
        # Filter 4: Has domain label
        if p["domain"] is None:
            continue
        # Filter 5: Image file exists
        if not Path(p["image_path"]).exists():
            continue
        # Filter 6: Exclude no_relation pairs
        if p["category"] == "no_relation":
            continue
        filtered.append(p)
    return filtered


def get_eligible_question_types(pair):
    """Determine which social reasoning question types this pair qualifies for."""
    eligible = ["Q1.1", "Q1.2", "Q1.3",
                 "Q2.1", "Q2.2", "Q2.3",
                 "Q3.1", "Q3.2", "Q3.3"]
    return eligible


def sample_by_category(pairs, n_per_category=15, seed=42):
    """Stratified sample: exactly n_per_category pairs per binary category.

    Within each category, preserves proportional mix of underlying PISC labels:
      intimate: friends / family / couple
      non-intimate: professional / commercial

    Also prefers pairs with >=3 people (socially richer scenes) and uses
    one pair per image.
    """
    random.seed(seed)

    base_within = {
        "intimate": {"friends": 790, "family": 677, "couple": 256},
        "non-intimate": {"professional": 858, "commercial": 354},
    }

    selected = []
    used_images = set()

    for category, base_mix in base_within.items():
        total_base = sum(base_mix.values())
        # Per-relname target inside this category
        targets = {
            rel: max(1, int(round(n_per_category * base_mix[rel] / total_base)))
            for rel in base_mix
        }
        # Adjust to exactly n_per_category
        diff = n_per_category - sum(targets.values())
        sorted_rels = sorted(base_mix.keys(), key=lambda r: -base_mix[r])
        for rel in sorted_rels:
            if diff == 0:
                break
            if diff > 0:
                targets[rel] += 1
                diff -= 1
            else:
                if targets[rel] > 1:
                    targets[rel] -= 1
                    diff += 1

        by_rel = defaultdict(list)
        for p in pairs:
            if p["rel_name"] in base_mix:
                by_rel[p["rel_name"]].append(p)

        for rel_name, target_n in targets.items():
            pool = [p for p in by_rel[rel_name] if p["image_id"] not in used_images]
            picks = []

            # Prefer scenes with >=3 people
            multi = [p for p in pool if p["n_people"] >= 3]
            random.shuffle(multi)
            for p in multi:
                if len(picks) >= target_n:
                    break
                if p["image_id"] in used_images:
                    continue
                picks.append(p)
                used_images.add(p["image_id"])

            # Fill remaining
            remaining = [p for p in pool if p["image_id"] not in used_images]
            random.shuffle(remaining)
            for p in remaining:
                if len(picks) >= target_n:
                    break
                picks.append(p)
                used_images.add(p["image_id"])

            selected.extend(picks)

    random.shuffle(selected)
    return selected


def sample_pilot(pairs, n=20, seed=42):
    """Sample a diverse set of n pairs covering all relationship types.

    Distributes n proportionally across 5 relationship types, capped by
    availability. Ensures each type gets at least a few samples.
    For each type, prioritises:
      - pairs with >= 3 people for socially richer scenes
      - unique images (1 pair per image by default)
    """
    random.seed(seed)

    # Base proportions from PISC test split distribution, then scale to n.
    # friends:790, family:677, couple:256, professional:858, commercial:354
    base = {"friends": 790, "family": 677, "couple": 256,
            "professional": 858, "commercial": 354}
    total_base = sum(base.values())

    # Available after quality filter
    avail = {rel: len([p for p in pairs if p["rel_name"] == rel]) for rel in base}

    # Scale proportionally to n, cap at available, enforce minimum of 3
    raw = {rel: max(3, int(n * base[rel] / total_base)) for rel in base}
    # Cap at available
    capped = {rel: min(raw[rel], avail[rel]) for rel in base}
    # Adjust total to hit n exactly
    total = sum(capped.values())
    diff = n - total
    # Add/subtract from largest available types
    sorted_by_slack = sorted(base.keys(), key=lambda r: avail[r] - capped[r], reverse=True)
    for rel in sorted_by_slack:
        if diff == 0:
            break
        if diff > 0:
            add = min(diff, avail[rel] - capped[rel])
            capped[rel] += add
            diff -= add
        else:
            subtract = min(-diff, capped[rel] - 3)
            capped[rel] -= subtract
            diff += subtract

    targets = capped

    by_type = defaultdict(list)
    for p in pairs:
        by_type[p["rel_name"]].append(p)

    selected = []
    used_images = set()

    for rel_name, target_n in targets.items():
        pool = [p for p in by_type[rel_name] if p["image_id"] not in used_images]
        picks = []

        # Try to get 1 with >= 3 people for more socially complex scenes
        multi = [p for p in pool if p["n_people"] >= 3 and p["image_id"] not in used_images]
        if multi and len(picks) < target_n:
            pick = random.choice(multi)
            picks.append(pick)
            used_images.add(pick["image_id"])
            pool = [p for p in pool if p["image_id"] not in used_images]

        # Fill remaining
        remaining = [p for p in pool if p["image_id"] not in used_images]
        while len(picks) < target_n and remaining:
            pick = random.choice(remaining)
            picks.append(pick)
            used_images.add(pick["image_id"])
            remaining = [p for p in remaining if p["image_id"] not in used_images]

        selected.extend(picks)

    random.shuffle(selected)
    return selected


if __name__ == "__main__":
    index, test_ids = build_index()
    all_pairs = build_pair_list(index, test_ids)
    print(f"Raw test pairs: {len(all_pairs)}")

    filtered = quality_filter(all_pairs)
    print(f"After quality filter: {len(filtered)}")

    pilot = sample_pilot(filtered, n=20)
    print(f"\nPilot set: {len(pilot)} pairs")

    for i, p in enumerate(pilot):
        b_types = get_eligible_question_types(p)
        occ_str = ", ".join(p["occupations"].values()) if p["occupations"] else "none"
        print(
            f"  {i+1:2d}. img={p['image_id']:>5s}  {p['rel_name']:15s}  "
            f"{p['n_people']}p  occ={occ_str:30s}  "
            f"B-types={len(b_types)}"
        )

    # Save pilot set
    out_path = Path(__file__).parent.parent / "data" / "pilot_pairs.json"
    with open(out_path, "w") as f:
        json.dump(pilot, f, indent=2)
    print(f"\nSaved pilot set to {out_path}")
