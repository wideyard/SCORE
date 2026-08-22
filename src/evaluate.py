#!/usr/bin/env python3
"""Evaluate LLMs on the SCORE benchmark.

Reads model credentials from environment variables (or an .env-style
`api.txt` file placed at the repo root), iterates over all benchmark
samples in `data/score_benchmark.jsonl`, queries each model, and writes
the aggregated results to `results/eval_results.json`.

Usage:
    # Set credentials via environment variables
    export OPENAI_API_KEY=sk-...
    export OPENAI_BASE_URL=https://api.openai.com/v1
    export ARK_API_KEY=...        ARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
    export ALI_API_KEY=...        ALI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

    # Or place them in ./api.txt (never commit this file; see .gitignore)
    python src/evaluate.py --models all --samples 20 --out results/eval_results.json

    # Limit evaluation to specific models/styles for a quick smoke test
    python src/evaluate.py --models gpt-4o-mini --styles single,multi_v3,multi_v6 --samples 10
"""

import argparse
import json
import os
import sys
import time
import concurrent.futures
from pathlib import Path
from urllib import request, error

from metrics import exact_match, f1_score


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = REPO_ROOT / "data" / "score_benchmark.jsonl"
DEFAULT_OUT = REPO_ROOT / "results" / "eval_results.json"


DEFAULT_DATASETS = [
    ("TimeDial", "T1"),
    ("UDST-DurationQA", "T1"),
    ("MCTACO", "T1"),
    ("PIQA", "T2"),
    ("HellaSwag", "T2"),
    ("pasta", "T2"),
    ("tracie", "T2"),
    ("CosmosQA", "T3"),
    ("DROP", "T3"),
    ("narrative-qa", "T3"),
    ("SocialIQA", "T3"),
    ("SI-Bench", "T3"),
    ("MCTACO", "T4"),
    ("UDST-DurationQA", "T4"),
]

STYLES = ["single", "multi_v1", "multi_v2", "multi_v3", "multi_v4", "multi_v5", "multi_v6"]


def load_credentials_from_env():
    """Read provider credentials from environment variables.

    Expected variables (prefix-style):
        <PROVIDER>_API_KEY and <PROVIDER>_BASE_URL
    where PROVIDER is OPENAI, ARK, ALI, NEW, etc.
    """
    creds = {}
    prefixes = {"OPENAI", "ARK", "ALI", "NEW"}
    for prefix in prefixes:
        api_key = os.environ.get(f"{prefix}_API_KEY")
        base_url = os.environ.get(f"{prefix}_BASE_URL")
        if api_key and base_url:
            creds[prefix] = {"api_key": api_key, "base_url": base_url}
    return creds


def load_credentials_from_file(path):
    """Fallback: read credentials from an `api.txt` file in the original format.

    Example format:
        OPENAI_API_KEY=sk-...
        OPENAI_BASE_URL=https://api.openai.com/v1
        model_name="gpt-4o-mini"
    """
    if not Path(path).exists():
        return {}, {}
    creds = {}
    models_by_provider = {}
    current_provider = None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key.endswith("_API_KEY"):
            current_provider = key.replace("_API_KEY", "")
            creds.setdefault(current_provider, {})["api_key"] = val
        elif key.endswith("_BASE_URL"):
            current_provider = key.replace("_BASE_URL", "")
            creds.setdefault(current_provider, {})["base_url"] = val
        elif key == "model_name":
            if current_provider in creds:
                models_by_provider.setdefault(current_provider, []).append(val)
    return creds, models_by_provider


def call_llm(base_url, api_key, model_id, messages, temperature=0.0, timeout=60):
    """Send a chat completion request. Returns the assistant message text."""
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(base_url + "/chat/completions", method="POST", data=data)
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]
    except (error.URLError, KeyError, ValueError) as exc:
        sys.stderr.write(f"[WARN] API call failed for {model_id}: {exc}\n")
        return ""


def _style_of(sample):
    """Map a sample record to one of the 7 canonical style names."""
    if sample.get("format") == "single_turn":
        return "single"
    noise = (sample.get("metadata") or {}).get("noise_style")
    return f"multi_{noise}" if noise else None


def _load_index():
    """Group all samples of the merged benchmark file by (dataset_name, style)."""
    index = {}
    with DATA_FILE.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (sample.get("dataset_name"), _style_of(sample))
            index.setdefault(key, []).append(sample)
    return index


def iter_samples(index, datasets, styles, samples_per_cell):
    """Yield (dataset, tier, style, sample) tuples.

    A dataset may appear under several tiers (e.g. UDST-DurationQA under
    T1 and T4); its samples are then emitted once per tier cell.
    """
    for dataset, tier in datasets:
        for style in styles:
            for sample in index.get((dataset, style), [])[:samples_per_cell]:
                yield dataset, tier, style, sample


def build_tasks(models_cfg, index, datasets, styles, samples_per_cell):
    """Build the full task list to execute."""
    tasks = []
    for model in models_cfg:
        for dataset, tier, style, sample in iter_samples(index, datasets, styles, samples_per_cell):
            tasks.append((model, dataset, tier, style, sample))
    return tasks


def run_task(task):
    model, dataset, tier, style, sample = task
    messages = sample.get("messages", [])
    answer_key = sample.get("answer_key", [])
    response = call_llm(
        model["base_url"], model["api_key"], model.get("model_id", model["name"]), messages
    )
    return {
        "model": model["name"],
        "dataset": dataset,
        "tier": tier,
        "style": style,
        "source_id": sample.get("source_id", ""),
        "answer_key": answer_key,
        "response": response,
        "em": exact_match(response, answer_key),
        "f1": f1_score(response, answer_key),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLMs on the SCORE benchmark")
    parser.add_argument("--models", default="all",
                        help='Comma-separated model names or "all" (default: all)')
    parser.add_argument("--styles", default="single,multi_v1,multi_v2,multi_v3,multi_v4,multi_v5,multi_v6",
                        help="Comma-separated dialogue styles to evaluate (default: all 7)")
    parser.add_argument("--samples", type=int, default=20,
                        help="Number of samples per (dataset, style) cell (default: 20)")
    parser.add_argument("--workers", type=int, default=20,
                        help="Max number of concurrent API workers (default: 20)")
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help="Output JSON file (default: results/eval_results.json)")
    parser.add_argument("--api-file", default="api.txt",
                        help="Optional path to an .env-style credentials file")
    args = parser.parse_args()

    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    samples_per_cell = args.samples

    creds_env = load_credentials_from_env()
    creds_file, models_by_provider = load_credentials_from_file(args.api_file)
    creds = {**creds_file, **creds_env}

    if not creds:
        sys.stderr.write(
            "ERROR: No API credentials found.\n"
            "Set OPENAI_API_KEY / OPENAI_BASE_URL env vars (and equivalents for other providers),\n"
            f"or create an {args.api_file} file in the repo root (this file is git-ignored).\n"
        )
        sys.exit(1)

    selected_models = _select_models(creds, models_by_provider, args.models)
    if not selected_models:
        sys.stderr.write(f"ERROR: No models matching --models={args.models}\n")
        sys.exit(1)

    print(f"Evaluating {len(selected_models)} model(s) on {len(styles)} style(s), "
          f"{samples_per_cell} samples/cell, {args.workers} workers")
    print(f"Models: {[m['name'] for m in selected_models]}")

    sample_index = _load_index()
    tasks = build_tasks(selected_models, sample_index, DEFAULT_DATASETS, styles, samples_per_cell)
    print(f"Total API calls: {len(tasks)}")

    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(run_task, tasks))
    elapsed = time.time() - start
    print(f"Completed {len(results)} calls in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved raw results to {out_path}")

    _print_summary(results, selected_models)


def _select_models(creds, models_by_provider, selection):
    """Translate a comma-separated selection into per-model config dicts."""
    all_models = []
    for provider, cfg in creds.items():
        api_key = cfg.get("api_key")
        base_url = cfg.get("base_url")
        if not (api_key and base_url):
            continue
        names = models_by_provider.get(provider, [provider.lower()])
        for name in names:
            all_models.append({
                "name": name,
                "base_url": base_url,
                "api_key": api_key,
                "model_id": name,
            })
    if selection == "all":
        return all_models
    wanted = {s.strip() for s in selection.split(",")}
    return [m for m in all_models if m["name"] in wanted]


def _print_summary(results, models):
    print("\n=== Summary (Exact Match by tier/style) ===")
    cells = {}
    for r in results:
        key = (r["model"], r["tier"], r["style"])
        cell = cells.setdefault(key, [0, 0])
        cell[0] += r["em"]
        cell[1] += 1
    for model in models:
        print(f"\n-- {model['name']} --")
        for tier in ["T1", "T2", "T3", "T4"]:
            for style in STYLES:
                stats = cells.get((model["name"], tier, style))
                if stats and stats[1] > 0:
                    acc = stats[0] / stats[1]
                    print(f"  {tier}/{style:10s}: {stats[0]:>3d}/{stats[1]:>3d} = {acc:5.1%}")


if __name__ == "__main__":
    main()