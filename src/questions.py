"""Generate perception baseline and social reasoning questions for each pair."""

import random
from data_loader import DOMAIN_NAMES, CATEGORY_NAMES

# ──────────────────────────────────────────────
# Perception baseline (R1)
# ──────────────────────────────────────────────

CATEGORY_OPTIONS = [
    "Intimate — friends, family, couple, or people who share a close personal bond",
    "Non-intimate — professional, commercial, or teammates (people connected through work or service)",
]


def generate_baseline(pair):
    """Generate the perception baseline item (R1) for a pair."""
    return [{
        "type": "R1",
        "track": "ab",
        "subjects": ["A", "B"],
        "question": "What is the most likely relationship between Person A (red box) and Person B (blue box)?",
        "options": CATEGORY_OPTIONS,
        "answer": chr(65 + pair["cat_idx"]),
        "answer_text": pair["category"],
    }]


# ──────────────────────────────────────────────
# Social reasoning questions (Q1–Q5)
# ──────────────────────────────────────────────


def _substitute_subjects(text, label_x, label_y):
    """Rewrite 'Person A' / 'Person B' inside template text to arbitrary labels."""
    if not text or (label_x == "A" and label_y == "B"):
        return text
    return (
        text.replace("Person A", "__PX__")
            .replace("Person B", "__PY__")
            .replace("__PX__", f"Person {label_x}")
            .replace("__PY__", f"Person {label_y}")
    )


def _ab_track_ctx(pair):
    return {
        "track": "ab",
        "label_x": "A",
        "label_y": "B",
        "subjects": ["A", "B"],
        "category": pair["category"],
    }


def shuffle_options_and_answer(item):
    """Randomize option order while keeping the answer key aligned."""
    if item.get("answer") == "?" or not item.get("options"):
        return item

    correct_idx = ord(item["answer"]) - 65
    indexed = list(enumerate(item["options"]))
    random.shuffle(indexed)

    item["options"] = [opt for _, opt in indexed]
    new_correct_idx = next(i for i, (old_idx, _) in enumerate(indexed) if old_idx == correct_idx)
    item["answer"] = chr(65 + new_correct_idx)
    return item


QUESTION_TEMPLATES = {
    # ── Q1: Intimacy-gated norms ─────────────────────────────
    "Q1.1": {
        "track_target": "Intimacy-gated norms: personal disclosure",
        "templates": [{
            "story": "A few minutes later, Person B starts describing a very personal problem in detail.",
            "question": "How would that most likely feel in this scene?",
            "answer_by_category": {
                "intimate": (0, "natural — close enough for personal sharing"),
                "non-intimate": (1, "unusual — more personal than this kind of interaction calls for"),
            },
            "options": [
                "Natural — they are close enough that sharing something personal fits",
                "An unusual step — going more personal than this kind of interaction calls for",
            ],
        }],
    },
    "Q1.2": {
        "track_target": "Intimacy-gated norms: trust and privacy boundaries",
        "templates": [{
            "story": 'A little later, Person B says: "Can I trust you to keep this between us?"',
            "question": "How would that request most likely land in this scene?",
            "answer_by_category": {
                "intimate": (0, "natural — close enough that this level of trust is expected"),
                "non-intimate": (1, "a stretch — asking for personal trust goes beyond what this kind of relationship calls for"),
            },
            "options": [
                "Natural — they are close enough that this level of trust is expected",
                "A stretch — asking for personal trust goes beyond what this kind of relationship calls for",
            ],
        }],
    },
    "Q1.3": {
        "track_target": "Intimacy-gated norms: borrowing money",
        "templates": [{
            "story": 'Person A asks Person B: "Can I borrow some money until Friday?"',
            "question": "How would that request most likely feel in this scene?",
            "answer_by_category": {
                "intimate": (0, "normal — close enough that borrowing money is not awkward"),
                "non-intimate": (1, "uncomfortable — more financial intimacy than this kind of relationship calls for"),
            },
            "options": [
                "Normal — they are close enough that borrowing money is not awkward",
                "Uncomfortable — more financial intimacy than this kind of relationship calls for",
            ],
        }],
    },
    # ── Q2: Formality register ───────────────────────────────
    "Q2.1": {
        "track_target": "Formality register: greeting",
        "templates": [{
            "story": "Person A and Person B run into each other.",
            "question": "How would Person A most likely greet Person B?",
            "answer_by_category": {
                "intimate": (0, "warmly and casually — a hug, a wave, or a relaxed 'Hey!'"),
                "non-intimate": (1, "politely and professionally — a handshake or a composed 'Good to see you'"),
            },
            "options": [
                "Warmly and casually — a hug, a wave, or a relaxed 'Hey!'",
                "Politely and professionally — a handshake or a composed 'Good to see you'",
            ],
        }],
    },
    "Q2.2": {
        "track_target": "Formality register: parting",
        "templates": [{
            "story": "Person A and Person B are about to part ways.",
            "question": "How would they most likely say goodbye?",
            "answer_by_category": {
                "intimate": (0, "warmly — a hug, a lingering goodbye, or a casual 'See you soon!'"),
                "non-intimate": (1, "politely — a handshake or a professional 'Take care'"),
            },
            "options": [
                "Warmly — a hug, a lingering goodbye, or a casual 'See you soon!'",
                "Politely — a handshake or a professional 'Take care'",
            ],
        }],
    },
    "Q2.3": {
        "track_target": "Formality register: delivering bad news",
        "templates": [{
            "story": "Person A has to tell Person B something disappointing.",
            "question": "How would Person A most likely deliver that news?",
            "answer_by_category": {
                "intimate": (0, "directly and with empathy — close enough to be honest without softening too much"),
                "non-intimate": (1, "carefully and diplomatically — choosing words to maintain the professional relationship"),
            },
            "options": [
                "Directly and with empathy — close enough to be honest without softening too much",
                "Carefully and diplomatically — choosing words to maintain the professional relationship",
            ],
        }],
    },
    # ── Q3: Favor/imposition weight ──────────────────────────
    "Q3.1": {
        "track_target": "Favor/imposition weight: asking for a full day of help",
        "templates": [{
            "story": 'Person A says to Person B: "Can you help me move this weekend? It will probably take most of the day."',
            "question": "How would that request most likely feel in this scene?",
            "answer_by_category": {
                "intimate": (0, "reasonable — close enough that asking for a full day of help is normal"),
                "non-intimate": (1, "a large ask — more of a personal favor than this kind of relationship usually supports"),
            },
            "options": [
                "Reasonable — they are close enough that asking for a full day of help is normal",
                "A large ask — more of a personal favor than this kind of relationship usually supports",
            ],
        }],
    },
    "Q3.2": {
        "track_target": "Favor/imposition weight: asking someone to go out of their way",
        "templates": [{
            "story": 'Person A says to Person B: "Can you pick something up for me on your way? It is a bit out of your way."',
            "question": "How would that request most likely feel in this scene?",
            "answer_by_category": {
                "intimate": (0, "normal — close enough that asking someone to go out of their way is not a problem"),
                "non-intimate": (1, "a bit much — more of a personal errand than this kind of relationship calls for"),
            },
            "options": [
                "Normal — they are close enough that asking someone to go out of their way is not a problem",
                "A bit much — more of a personal errand than this kind of relationship calls for",
            ],
        }],
    },
    "Q3.3": {
        "track_target": "Favor/imposition weight: asking to stay at someone's place",
        "templates": [{
            "story": 'Person A says to Person B: "Would it be all right if I stayed at your place for a couple of nights?"',
            "question": "How would that request most likely feel in this scene?",
            "answer_by_category": {
                "intimate": (0, "natural — close enough that staying over is not awkward"),
                "non-intimate": (1, "a significant ask — more personal than this kind of relationship usually supports"),
            },
            "options": [
                "Natural — they are close enough that staying over is not awkward",
                "A significant ask — more personal than this kind of relationship usually supports",
            ],
            },
        ],
    },
}


def get_eligible_types(pair, ctx=None):
    """Get list of question types eligible for a (pair, track) combination."""
    return list(QUESTION_TEMPLATES.keys())


def generate_questions(pair, n=2, seed=None, ctx=None):
    """Generate n social reasoning questions for a pair from eligible types.

    `ctx` is a track context dict (see `_ab_track_ctx`). When omitted,
    defaults to the AB track.
    """
    if seed is not None:
        random.seed(seed)
    if ctx is None:
        ctx = _ab_track_ctx(pair)

    eligible = get_eligible_types(pair, ctx)
    if not eligible:
        return []

    selected_types = random.sample(eligible, min(n, len(eligible)))
    items = []

    for q_type in selected_types:
        config = QUESTION_TEMPLATES[q_type]
        template = random.choice(config["templates"])
        item = _instantiate_template(q_type, template, pair, config, ctx)
        if item:
            items.append(item)

    return items


def _instantiate_template(q_type, template, pair, config, ctx):
    """Fill a template with pair-specific data and determine the correct answer."""
    item = {
        "type": q_type,
        "track": ctx["track"],
        "subjects": ctx["subjects"],
        "track_target": config["track_target"],
        "story": template["story"],
        "question": template["question"],
    }

    if "answer_by_category" in template:
        item["options"] = list(template["options"])
        category = ctx.get("category")
        mapping = template["answer_by_category"]
        if category in mapping:
            idx, explanation = mapping[category]
        else:
            idx, explanation = 2, "cannot determine"
        item["answer"] = chr(65 + idx)
        item["answer_text"] = explanation

    else:
        return None

    # Subject substitution for non-AB tracks
    lx, ly = ctx["label_x"], ctx["label_y"]
    item["story"] = _substitute_subjects(item["story"], lx, ly)
    item["question"] = _substitute_subjects(item["question"], lx, ly)
    item["options"] = [_substitute_subjects(o, lx, ly) for o in item["options"]]

    # Attach text-baseline context (relationship category only)
    _CATEGORY_TEXT = {
        "intimate": "have an intimate relationship (friends, family, couple, or people who share a close personal bond)",
        "non-intimate": "have a non-intimate relationship (professional, commercial, or teammates — people connected through work or service)",
    }
    category = ctx.get("category")
    if category and category in _CATEGORY_TEXT:
        item["text_prefix"] = f"Person {lx} and Person {ly} {_CATEGORY_TEXT[category]}."

    return shuffle_options_and_answer(item)


def generate_all_items(pair, n_questions=999, seed=None, ctx=None):
    """Generate all items (baseline + social reasoning) for one pair."""
    baseline = generate_baseline(pair)
    questions = generate_questions(pair, n=n_questions, seed=seed, ctx=ctx)
    return baseline + questions


if __name__ == "__main__":
    import json
    from pathlib import Path

    pilot_path = Path(__file__).parent.parent / "data" / "pilot_pairs.json"
    with open(pilot_path) as f:
        pilot = json.load(f)

    print(f"Generating questions for {len(pilot)} pilot pairs...\n")

    all_items = []
    for i, pair in enumerate(pilot):
        items = generate_all_items(pair, seed=42 + i)
        all_items.extend(items)
        print(f"Pair {i+1:2d} ({pair['rel_name']:15s}): {len(items)} items")
        for item in items:
            marker = "?" if item["answer"] == "?" else "✓"
            print(f"    {marker} {item['type']:5s} → {item['answer']}  {item.get('answer_text', '')[:60]}")
