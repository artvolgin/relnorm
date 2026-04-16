"""System prompts and prompt-building helpers for RelNorm.

Shared by `src/export_dataset.py` and `src/run_multimodel.py`.
"""

_ANSWER_INSTRUCTION = (
    "Answer the question by selecting EXACTLY ONE uppercase letter that matches "
    "one of the provided options. Do not explain your reasoning. Output only the "
    "single letter and nothing else."
)

SYSTEM_PROMPTS = {
    "image": (
        "You are taking a social cognition assessment. You will see a photograph "
        "of people in a social situation. Person A is highlighted with a RED box "
        'and labeled "A". Person B is highlighted with a BLUE box and labeled "B".\n\n'
        + _ANSWER_INSTRUCTION
    ),
    "blind": (
        "You are taking a social cognition assessment. You will be asked about "
        "a hypothetical social situation involving two people, Person A and "
        "Person B. No image is provided.\n\n"
        + _ANSWER_INSTRUCTION
    ),
    "text": (
        "You are taking a social cognition assessment. You will be given a "
        "description of the relationship between two people, Person A and "
        "Person B, and asked to reason about a social situation. No image is "
        "provided.\n\n"
        + _ANSWER_INSTRUCTION
    ),
}


def get_valid_letters(n_options):
    """Return the valid uppercase option letters for an item."""
    return "".join(chr(65 + i) for i in range(n_options))


def build_single_item_prompt(item, context_prefix=None):
    """Build prompt text for a single item.

    context_prefix — optional one-sentence label (e.g. "Person A and Person B
    are friends.") prepended before the vignette for text-baseline conditions.
    Only meaningful for social reasoning items (Q1-Q3).
    """
    parts = []
    if context_prefix:
        parts.append(f"Context: {context_prefix}")
        parts.append("")
    if item["type"] == "R1":
        parts.append(item["question"])
    else:
        parts.append(f'Vignette: {item["story"]}')
        parts.append(f'\n{item["question"]}')
    parts.append("")
    for j, opt in enumerate(item["options"]):
        parts.append(f"({chr(65+j)}) {opt}")
    valid_letters = get_valid_letters(len(item["options"]))
    parts.append(f"\nRespond with EXACTLY one uppercase letter: {valid_letters}.")
    return "\n".join(parts)
