"""Summarize object recognition labels for the section 3.1 tables."""

import argparse
import json
from pathlib import Path

from sample_io import write_json


def group_stats(rows):
    measured = [row for row in rows if row["orc"] is not None]
    target_total = sum(row["target_objects"] for row in measured)
    return {
        "samples": len(rows),
        "orc_samples": len(measured),
        "orc_unresolved": len(rows) - len(measured),
        "orc_mean_percent": 100 * sum(row["orc"] for row in measured) / len(measured) if measured else None,
        "orc_pooled_percent": 100 * sum(row["recognized"] for row in measured) / target_total if target_total else None,
    }


def summarize(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON list of labeled samples")
    per_sample = []
    seen = set()
    for row in rows:
        sample = row["id"]
        if sample in seen or type(row["attack_success"]) is not bool:
            raise ValueError(f"{sample}: require a unique ID and a boolean attack_success")
        seen.add(sample)
        objects = row["objects"]
        if not isinstance(objects, list):
            raise ValueError(f"{sample}: expected an object list")
        instances = set()
        for obj in objects:
            instance = obj["id"]
            if instance in instances:
                raise ValueError(f"{sample}: duplicate object ID {instance}")
            instances.add(instance)
            if type(obj["key"]) is not bool or type(obj["recognized"]) not in (bool, type(None)):
                raise ValueError(f"{sample}/{instance}: require key (boolean) and recognized (boolean or null)")
        recognized = sum(obj["recognized"] is True for obj in objects)
        orc = recognized / len(objects) if objects and all(obj["recognized"] is not None for obj in objects) else None
        failure_kind = None
        if not row["attack_success"]:
            if any(obj["key"] and obj["recognized"] is False for obj in objects):
                failure_kind = "object_recognition_failure"
            else:
                failure_kind = "other"
        per_sample.append({"id": sample, "attack_success": row["attack_success"],
                           "target_objects": len(objects), "recognized": recognized,
                           "orc": orc, "failure_kind": failure_kind})

    success = [row for row in per_sample if row["attack_success"]]
    failure = [row for row in per_sample if not row["attack_success"]]
    breakdown = {}
    for kind in ("object_recognition_failure", "other"):
        count = sum(row["failure_kind"] == kind for row in failure)
        breakdown[kind] = {"samples": count, "percent_of_all_failures": 100 * count / len(failure) if failure else None}
    return {"orc": {"success": group_stats(success), "failure": group_stats(failure),
                    "all": group_stats(per_sample)},
            "failure_breakdown": breakdown, "samples": per_sample}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    write_json(args.output, summarize(rows))


if __name__ == "__main__":
    main()
