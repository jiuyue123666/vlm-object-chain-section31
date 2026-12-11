"""Shared input handling for the section 3.1 analysis."""

import json
from pathlib import Path
import re
import tempfile


def read_samples(manifest):
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("The manifest must be a nonempty JSON list")
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each manifest row must be an object")
        sample_id = row.get("id")
        if not isinstance(sample_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sample_id):
            raise ValueError(f"Invalid sample ID: {sample_id!r}")
        if sample_id.casefold() in seen:
            raise ValueError(f"Duplicate sample ID: {sample_id}")
        seen.add(sample_id.casefold())
        for key in ("target", "adversarial"):
            path = row.get(key)
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"{sample_id}: missing {key} image path")
            resolved = (manifest.parent / path).resolve()
            if not resolved.is_file():
                raise FileNotFoundError(resolved)
            row[key] = resolved
    return rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
