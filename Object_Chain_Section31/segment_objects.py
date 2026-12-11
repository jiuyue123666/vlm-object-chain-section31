"""Save SAM3 candidate masks for section 3.1."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

from sample_io import read_samples, write_json


def attach_object_prompts(rows, path):
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a list of object word records")
    by_id = {}
    for record in records:
        sample_id = record["id"]
        if sample_id in by_id:
            raise ValueError(f"{path}: duplicate object word record for {sample_id}")
        if record["status"] != "complete":
            raise ValueError(f"{path}: object words for {sample_id} are incomplete")
        by_id[sample_id] = record["object_prompts"]
    expected = {row["id"] for row in rows}
    if by_id.keys() != expected:
        raise ValueError(f"{path}: object word IDs must match the sample manifest")
    for row in rows:
        row["object_prompts"] = by_id[row["id"]]


def deduplicate(candidates, threshold):
    import numpy as np

    kept = []
    for score, prompt, mask in sorted(candidates, key=lambda row: -row[0]):
        area = int(mask.sum())
        if area == 0:
            continue
        for _, _, selected, selected_area in kept:
            overlap = int(np.count_nonzero(mask & selected))
            if overlap / (area + selected_area - overlap) >= threshold:
                break
        else:
            kept.append((score, prompt, mask, area))
    return kept


def segment_image(processor, image_path, prompts, output, duplicate_iou):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    with image:
        state = processor.set_image(image)
        candidates = []
        for prompt in prompts:
            output_state = processor.set_text_prompt(state=state, prompt=prompt)
            scores = output_state["scores"].detach().float().cpu().tolist()
            masks = output_state["masks"].detach().cpu().numpy()
            for score, mask in zip(scores, masks, strict=True):
                candidates.append((score, prompt, mask.reshape((image.height, image.width)).astype(bool)))
        instances = []
        for i, (score, prompt, mask, area) in enumerate(deduplicate(candidates, duplicate_iou), start=1):
            y, x = np.nonzero(mask)
            name = f"{i:03d}.png"
            mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
            output.mkdir(parents=True, exist_ok=True)
            mask_image.save(output / name)
            instances.append({
                "id": str(i), "prompt": prompt, "score": score,
                "box_xyxy": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1],
                "area_pixels": area, "mask": f"{output.name}/{name}",
            })
        return {"width": image.width, "height": image.height,
                "candidates": len(candidates), "count": len(instances), "instances": instances}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local SAM3 checkpoint file")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--duplicate-iou", type=float, default=0.8)
    parser.add_argument("--object-words", type=Path,
                        help="Use these complete automatic object word records and segment only target images")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1 or not 0 < args.duplicate_iou <= 1:
        parser.error("confidence must be in [0, 1] and duplicate IoU in (0, 1]")
    if not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint: {args.checkpoint}")
    rows = read_samples(args.manifest)
    roles = ("target", "adversarial")
    if args.object_words is not None:
        attach_object_prompts(rows, args.object_words)
        roles = ("target",)
    for row in rows:
        prompts = row.get("object_prompts")
        if not isinstance(prompts, list) or not prompts or not all(
            isinstance(prompt, str) and prompt.strip() for prompt in prompts
        ):
            parser.error(f"{row['id']}: supply a nonempty object_prompts list")
        row["object_prompts"] = list(dict.fromkeys(prompt.strip() for prompt in prompts))

    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    checkpoint = args.checkpoint.resolve()
    processor = None
    args.output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        destination = args.output / row["id"]
        identity = {
            "id": row["id"],
            "prompts": row["object_prompts"], "checkpoint": str(checkpoint),
            "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
            "sam3_version": version("sam3"), "device": args.device,
            "cuda_autocast": "bfloat16" if args.device == "cuda" else None,
            "confidence": args.confidence, "duplicate_iou": args.duplicate_iou,
        }
        for role in roles:
            identity[role] = str(row[role])
            identity[f"{role}_mtime_ns"] = row[role].stat().st_mtime_ns
        if destination.exists():
            saved = json.loads((destination / "segmentation.json").read_text(encoding="utf-8"))
            if saved["input"] != identity:
                raise ValueError(f"{destination}: input changed, choose a new output directory")
            print(f"{row['id']}: reused", flush=True)
            continue
        if processor is None:
            model = build_sam3_image_model(device=args.device, checkpoint_path=str(checkpoint), load_from_HF=False)
            processor = Sam3Processor(model, device=args.device, confidence_threshold=args.confidence)
        with tempfile.TemporaryDirectory(dir=args.output, prefix=".segment-") as directory:
            work = Path(directory) / "sample"
            # Match the SAM3 image example's precision during encoding and grounding.
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                result = {
                    role: segment_image(processor, row[role], row["object_prompts"], work / role, args.duplicate_iou)
                    for role in roles
                }
            write_json(work / "segmentation.json", {"input": identity, **result})
            work.rename(destination)
        counts = " ".join(f"{role}={result[role]['count']}" for role in roles)
        print(f"{row['id']}: {counts}", flush=True)
    print(f"SAM3 completed: {len(rows)}/{len(rows)} samples. Output: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
