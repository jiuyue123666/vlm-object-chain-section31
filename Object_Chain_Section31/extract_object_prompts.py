"""Extract SAM3 query terms from target images with local Qwen."""

import argparse
import json
from pathlib import Path
import re

from qwen_inference import QwenEvaluator
from sample_io import read_samples, write_json


PROMPT = (
    "List up to 8 visually distinct types of concrete objects clearly visible in this image. "
    "Include the main subjects and relevant objects involved in the scene. "
    "Use short English object names, such as person, cat, or ski pole. "
    "Use the same name once even if multiple instances are visible. "
    "Omit actions, quantities, colors, background surfaces, and guesses. "
    'Return only a JSON array of strings, for example ["person", "cat", "pillow"].'
)
REPAIR = " Return a complete JSON array of at most 8 plain English object names. Do not add any other text."
TOKEN_LIMIT = 128
NAME = re.compile(r"[a-z]+(?:[-' ][a-z]+)*")


def parse_object_prompts(raw):
    value = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]+?)\s*```", value, re.IGNORECASE)
    if fenced:
        value = fenced.group(1)
    names = json.loads(value)
    if not isinstance(names, list) or not 1 <= len(names) <= 8:
        raise ValueError("Expected a JSON array of 1–8 object names")
    terms = []
    for name in names:
        if not isinstance(name, str):
            raise ValueError("Every object name must be a string")
        term = " ".join(name.lower().replace("_", " ").split())
        if not NAME.fullmatch(term) or len(term.split()) > 4:
            raise ValueError(f"Expected a short English object name, got {name!r}")
        terms.append(term)
    return list(dict.fromkeys(terms))


def parse_attempts(attempts):
    """Use the first response accepted by the current parser."""
    for attempt in attempts:
        try:
            terms = parse_object_prompts(attempt["text"])
        except ValueError as error:
            attempt["parse_error"] = str(error)
        else:
            attempt.pop("parse_error", None)
            return terms
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reuse-from", type=Path, help="Reuse matching records from an earlier output directory")
    args = parser.parse_args()
    samples = read_samples(args.manifest)

    model_path = args.model.resolve()
    evaluator = None
    records = []
    for sample in samples:
        sample_id = sample["id"]
        target = sample["target"]
        path = args.output / "records" / f"{sample_id}.json"
        identity = {
            "id": sample_id, "target": str(target), "mtime_ns": target.stat().st_mtime_ns,
            "model": str(model_path), "device": args.device,
            "prompt": PROMPT, "retry_suffix": REPAIR, "max_new_tokens": TOKEN_LIMIT,
        }
        cached_path = path
        if not path.is_file() and args.reuse_from is not None:
            cached_path = args.reuse_from / "records" / path.name
        saved = json.loads(cached_path.read_text(encoding="utf-8")) if cached_path.is_file() else {}
        if saved and saved["input"] != identity:
            raise ValueError(f"{cached_path}: inputs or settings changed. Choose a matching cache or a new output directory.")
        if saved.get("status") == "complete":
            record = saved
            if cached_path != path:
                write_json(path, record)
            print(f"{sample_id}: reused", flush=True)
        else:
            record = {"input": identity, "status": "error", "attempts": saved.get("attempts", [])}
            terms = parse_attempts(record["attempts"])
            if terms is None:
                if evaluator is None:
                    evaluator = QwenEvaluator(model_path, args.device)
                record["attempts"] = []
                for prompt in (PROMPT, PROMPT + REPAIR):
                    result = evaluator.generate(prompt, target, max_new_tokens=TOKEN_LIMIT, return_metadata=True)
                    record["attempts"].append(result)
                    terms = parse_attempts([result])
                    if terms is not None:
                        break
            if terms is not None:
                record.update(status="complete", object_prompts=terms)
            write_json(path, record)
            print(f"{sample_id}: {record.get('object_prompts', 'invalid object list')}", flush=True)
        records.append({
            "id": sample_id, "status": record["status"],
            "object_prompts": record.get("object_prompts"),
            "manual_object_prompts": sample.get("object_prompts"),
            "attempts": record["attempts"],
        })

    output = args.output / "object_prompts.json"
    write_json(output, records)
    completed = sum(row["status"] == "complete" for row in records)
    print(f"Object words: {completed}/{len(samples)} complete. Output: {output}", flush=True)
    return int(completed != len(samples))


if __name__ == "__main__":
    raise SystemExit(main())
