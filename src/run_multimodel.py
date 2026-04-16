"""Multi-provider benchmark runner.

Reads the pre-built dataset in kaggle/relnorm-dataset/ (items.csv + images/)
and runs image/blind/text/R1 across OpenAI, Anthropic, and Google.

Emits results/multimodel_run_YYYYMMDD_HHMMSS/ with:
  - per_model/<model>.csv     — incremental save per model
  - results.csv               — combined final results
  - config.json               — run params

Usage:
    uv run python src/run_multimodel.py
"""

import base64
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")

DATASET_DIR = ROOT / "kaggle" / "relnorm-dataset"
RESULTS_BASE = ROOT / "results"

# ----------------------------------------------------------------------
# Model config
# ----------------------------------------------------------------------

MODELS = [
    # (provider, short_name, api_model_id)
    ("openai", "gpt-5.4", "gpt-5.4"),
    ("openai", "gpt-5.4-mini", "gpt-5.4-mini"),
    ("anthropic", "claude-opus-4-6", "claude-opus-4-6"),
    ("anthropic", "claude-sonnet-4-6", "claude-sonnet-4-6"),
    ("google", "gemini-2.5-pro", "gemini-2.5-pro"),
    ("google", "gemini-2.5-flash", "gemini-2.5-flash")
]

MAX_WORKERS = 8
MAX_ATTEMPTS = 3
TIMEOUT_S = 180  # Gemini Pro "thinking" TTFT is 21-35s per Google's own benchmarks
MAX_PAIRS = None  # set to int to limit pairs for testing; None = use all


# ----------------------------------------------------------------------
# API clients (lazy init)
# ----------------------------------------------------------------------

_openai_client = None
_anthropic_client = None
_google_client = None


def _openai():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set")
        _openai_client = OpenAI(api_key=key)
    return _openai_client


def _anthropic():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        _anthropic_client = anthropic.Anthropic(api_key=key)
    return _anthropic_client


def _google():
    global _google_client
    if _google_client is None:
        from google import genai
        key = os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GOOGLE_API_KEY not set")
        _google_client = genai.Client(api_key=key)
    return _google_client


# ----------------------------------------------------------------------
# Provider-specific callers
# ----------------------------------------------------------------------

def call_openai_api(model, prompt_text, image_b64=None):
    """OpenAI Chat Completions with optional image."""
    user_content = []
    if image_b64:
        user_content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{image_b64}",
                "detail": "high",
            },
        })
    user_content.append({"type": "text", "text": prompt_text})

    params = {
        "model": model,
        "messages": [{"role": "user", "content": user_content}],
        "temperature": 0,
    }
    if model.startswith("gpt-5") or model.startswith("o"):
        params["max_completion_tokens"] = 50
    else:
        params["max_tokens"] = 50

    resp = _openai().chat.completions.create(**params, timeout=TIMEOUT_S)
    return resp.choices[0].message.content or ""


def call_anthropic_api(model, prompt_text, image_b64=None):
    """Anthropic Messages API with optional image."""
    content = []
    if image_b64:
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": image_b64,
            },
        })
    content.append({"type": "text", "text": prompt_text})

    resp = _anthropic().messages.create(
        model=model,
        max_tokens=50,
        temperature=0,
        messages=[{"role": "user", "content": content}],
        timeout=TIMEOUT_S,
    )
    # response.content is a list of TextBlock
    for block in resp.content:
        if hasattr(block, "text"):
            return block.text
    return ""


def call_google_api(model, prompt_text, image_b64=None):
    """Google GenAI with optional image."""
    from google.genai import types

    parts = []
    if image_b64:
        parts.append(
            types.Part.from_bytes(
                data=base64.b64decode(image_b64),
                mime_type="image/jpeg",
            )
        )
    parts.append(types.Part.from_text(text=prompt_text))

    # Gemini 2.5+ and "latest" aliases are thinking models — reasoning tokens
    # eat into the output budget. Give them a generous budget, and try to
    # disable thinking for Flash-tier models (Pro models require thinking).
    config_kwargs = dict(
        temperature=0,
        max_output_tokens=2048,
    )
    is_pro = "pro" in model.lower()
    is_gemma = "gemma" in model.lower()
    try:
        if is_gemma:
            # Gemma models don't support thinking_config at all
            pass
        elif is_pro:
            # Gemini Pro requires thinking — cap the budget
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=512)
        else:
            # Gemini Flash etc. — disable thinking for speed
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    except Exception:
        pass

    resp = _google().models.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=parts)],
        config=types.GenerateContentConfig(**config_kwargs),
    )
    # Extract text from response
    if hasattr(resp, "text") and resp.text:
        return resp.text
    # Fallback for older API shapes
    try:
        return resp.candidates[0].content.parts[0].text or ""
    except Exception:
        return ""


PROVIDER_CALLERS = {
    "openai": call_openai_api,
    "anthropic": call_anthropic_api,
    "google": call_google_api,
}


# ----------------------------------------------------------------------
# Answer parsing and retry
# ----------------------------------------------------------------------

def parse_answer(response_text, valid_letters="AB"):
    text = (response_text or "").strip().upper()
    if re.fullmatch(r"[A-F]", text) and text in valid_letters:
        return text
    match = re.search(r"\b([A-F])\b", text)
    if match and match.group(1) in valid_letters:
        return match.group(1)
    return ""


def call_with_retry(provider, model, prompt_text, image_b64, valid_letters):
    """Call provider API with retries for invalid format or errors."""
    caller = PROVIDER_CALLERS[provider]
    response_text = ""
    model_answer = ""
    attempts_used = 0
    error_message = ""

    for attempt in range(MAX_ATTEMPTS):
        attempts_used = attempt + 1
        attempt_prompt = prompt_text
        if attempt > 0:
            attempt_prompt += (
                f"\nIMPORTANT: Return exactly one uppercase letter from "
                f"{valid_letters}. No words, no punctuation."
            )
        try:
            response_text = caller(model, attempt_prompt, image_b64)
            model_answer = parse_answer(response_text, valid_letters)
            if model_answer:
                error_message = ""
                break
            error_message = f"invalid format: {response_text!r}"
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(1)
        except Exception as e:
            error_message = f"{type(e).__name__}: {e}"[:200]
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(2)

    return {
        "model_answer": model_answer,
        "raw_response": (response_text or "").strip()[:200],
        "attempts_used": attempts_used,
        "error_message": error_message,
    }


# ----------------------------------------------------------------------
# Items and conditions
# ----------------------------------------------------------------------

def load_items():
    """Load items.csv and return list of item dicts with per-condition prompts."""
    items_df = pd.read_csv(DATASET_DIR / "items.csv")
    if MAX_PAIRS is not None:
        keep_pairs = sorted(items_df["pair_id"].unique())[:MAX_PAIRS]
        items_df = items_df[items_df["pair_id"].isin(keep_pairs)]
        print(f"MAX_PAIRS={MAX_PAIRS}: limiting to {len(keep_pairs)} pairs, {len(items_df)} items")
    return items_df.to_dict("records")


def load_image_b64(image_file):
    """Read image file and return base64 string."""
    path = DATASET_DIR / image_file
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def iter_tasks_for_item(item):
    """Yield (condition, prompt_text, needs_image) tuples for one item.

    - R1 runs only as 'image_classification' (image with bounding boxes —
      binary relationship classification).
    - Q1-Q5 run under 'image' (photograph) and 'text' (relationship told in
      words). The 'blind' condition (no image, no context) is skipped —
      we have separate validation that blind accuracy is near chance.
    """
    is_r1 = item["item_type"] == "R1"
    if is_r1:
        yield ("image_classification", item["prompt_image"], True)
        return
    yield ("image", item["prompt_image"], True)
    has_text = item.get("has_text_condition")
    if isinstance(has_text, str):
        has_text = has_text.lower() == "true"
    if has_text and item.get("prompt_text"):
        yield ("text", item["prompt_text"], False)


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------

def run_model(provider, short_name, api_model, items, image_cache, out_dir, verbose=True):
    """Run all tasks for one model. Writes per_model/<short_name>.csv."""
    out_csv = out_dir / "per_model" / f"{short_name}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Build task list
    tasks = []
    for item in items:
        for condition, prompt_text, needs_image in iter_tasks_for_item(item):
            tasks.append({
                "item": item,
                "condition": condition,
                "prompt_text": prompt_text,
                "needs_image": needs_image,
            })

    print(f"[{short_name}] {len(tasks)} tasks across {len(items)} items...")

    # Load all images upfront
    for item in items:
        if item["image_file"] not in image_cache:
            image_cache[item["image_file"]] = load_image_b64(item["image_file"])

    results = []
    t0 = time.time()

    def _worker(task):
        item = task["item"]
        condition = task["condition"]
        prompt_text = task["prompt_text"]
        image_b64 = image_cache[item["image_file"]] if task["needs_image"] else None
        valid_letters = "AB"

        outcome = call_with_retry(provider, api_model, prompt_text, image_b64, valid_letters)
        correct = str(item["correct_answer"]).upper()
        is_correct = (outcome["model_answer"] == correct) if outcome["model_answer"] else False

        return {
            "pair_id": item["pair_id"],
            "item_type": item["item_type"],
            "condition": condition,
            "model": short_name,
            "provider": provider,
            "category": item["category"],
            "rel_name": item["rel_name"],
            "correct_answer": correct,
            "model_answer": outcome["model_answer"],
            "is_correct": is_correct,
            "raw_response": outcome["raw_response"],
            "attempts_used": outcome["attempts_used"],
            "error_message": outcome["error_message"],
        }

    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(_worker, t) for t in tasks]
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as e:
                print(f"[{short_name}] worker error: {e}")
            done += 1
            if verbose and done % 20 == 0:
                elapsed = time.time() - t0
                print(f"[{short_name}]   {done}/{len(tasks)} done in {elapsed:.0f}s")

    elapsed = time.time() - t0
    df = pd.DataFrame(results)
    df["elapsed_s"] = elapsed  # record per-model wall time (same value for all rows)
    df.to_csv(out_csv, index=False)
    n_correct = int(df["is_correct"].sum())
    print(f"[{short_name}] complete: {n_correct}/{len(df)} correct in {elapsed:.0f}s → {out_csv}")
    return df, elapsed


def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = RESULTS_BASE / f"multimodel_run_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {out_dir}")

    items = load_items()
    print(f"Loaded {len(items)} items from {DATASET_DIR}")

    # Save config
    with open(out_dir / "config.json", "w") as f:
        json.dump({
            "run_id": ts,
            "dataset_dir": str(DATASET_DIR),
            "n_items": len(items),
            "models": [{"provider": p, "short": s, "api": a} for p, s, a in MODELS],
            "max_workers": MAX_WORKERS,
            "max_attempts": MAX_ATTEMPTS,
        }, f, indent=2)

    # Pre-check which providers have keys
    have_keys = {
        "openai": bool(os.environ.get("OPENAI_API_KEY")),
        "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "google": bool(os.environ.get("GOOGLE_API_KEY")),
    }
    print(f"API keys available: {have_keys}")

    image_cache = {}
    all_dfs = []
    per_model_time = {}  # short_name -> elapsed seconds

    t_total_start = time.time()

    for provider, short_name, api_model in MODELS:
        if not have_keys.get(provider):
            print(f"[{short_name}] SKIPPING — no {provider.upper()}_API_KEY in .env")
            continue
        try:
            df, elapsed = run_model(provider, short_name, api_model, items, image_cache, out_dir)
            all_dfs.append(df)
            per_model_time[short_name] = elapsed
        except Exception as e:
            print(f"[{short_name}] FAILED: {e}")
            traceback.print_exc()

    total_elapsed = time.time() - t_total_start

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined.to_csv(out_dir / "results.csv", index=False)
        # Also copy items.csv next to results for easy upload
        import shutil
        shutil.copy(DATASET_DIR / "items.csv", out_dir / "items.csv")
        print(f"\nCombined results: {out_dir / 'results.csv'} ({len(combined)} rows)")

        # Quick summary
        # image/text metrics are computed on Q1-Q5 items only.
        # image_classification is computed on R1 items only.
        print("\nPer-model accuracy:")
        for model_name in combined["model"].unique():
            sub = combined[combined["model"] == model_name]
            for cond in ["image", "text", "image_classification"]:
                s = sub[sub["condition"] == cond]
                if len(s) > 0:
                    acc = s["is_correct"].mean()
                    print(f"  {model_name:<25} {cond:<22} {acc:.1%} ({len(s)} items)")

        # Time summary
        print("\nTime per model:")
        for name, elapsed in per_model_time.items():
            mins = elapsed / 60
            print(f"  {name:<25} {elapsed:>6.0f}s  ({mins:>4.1f} min)")
        total_min = total_elapsed / 60
        print(f"  {'TOTAL':<25} {total_elapsed:>6.0f}s  ({total_min:>4.1f} min)")
    else:
        print("\nNo models ran successfully.")


if __name__ == "__main__":
    main()
