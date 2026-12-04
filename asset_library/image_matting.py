"""Pretrained subject removal for explicitly identified image logos/icons only."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def needs_cutout(item):
    if item.get("type") != "image":
        return False
    if 'composition_role' in item:
        if item['composition_role'] != 'foreground':
            return False
        decision = item.get('_fulfillment', {}).get('result', {}).get('cutout_decision', {})
        if not isinstance(decision.get('needs_cutout'), bool):
            raise ValueError('Foreground image is missing the visual reviewer cutout decision')
        return decision['needs_cutout']
    description = " ".join(str(item.get(k) or "") for k in
                           ("prompt", "query", "function"))
    return bool((item.get('asset_class') == 'semantic' and
                 re.search(r"\b(logo|emblem|icon)\b|徽标|标志|图标", description, re.I)) or
                re.search(r"\bisolated\b.{0,200}\bbackground\b|subject segmentation", description, re.I))


def alpha_stats(image):
    alpha = image.getchannel("A")
    histogram = alpha.histogram()
    total = image.width * image.height
    return {"alpha_min": alpha.getextrema()[0], "alpha_max": alpha.getextrema()[1],
            "transparent_fraction": sum(histogram[:255]) / total,
            "visible_fraction": sum(histogram[1:]) / total}


def cutout_file(source, target):
    from PIL import Image
    with Image.open(source) as original:
        rgba = original.convert("RGBA")
        existing = alpha_stats(rgba)
        if existing["alpha_max"] == 0:
            raise ValueError("Source image is entirely transparent")
        if existing["alpha_min"] < 255:
            return {"mode": "existing_alpha", "path": str(source), **existing}
        from rembg import new_session, remove
        os.environ.setdefault("U2NET_HOME", str(HERE / "models/matting"))
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        # Preserve internal highlights; segmentation defines the foreground,
        # unlike thresholding every white pixel. Matting refines soft edges.
        session = new_session("isnet-general-use", providers=["CPUExecutionProvider"])
        result = remove(rgba, session=session,
                        alpha_matting=True)
        result = result.convert("RGBA")
        stats = alpha_stats(result)
        if stats["alpha_min"] == 255 or stats["alpha_max"] == 0:
            raise ValueError("Background removal produced no usable foreground/alpha")
        # The editor places and sizes an asset by its frame, and is told the frame of a
        # prepared foreground is the subject. Matting keeps the source canvas, on which a
        # generated emblem can be a small off-centre patch, so the frame would stand for
        # mostly empty space: its aspect ratio is the canvas's, and the subject's distance
        # to neighbouring text has to be guessed from the invisible margin. Crop to the
        # alpha bounds so the frame and the subject are the same rectangle.
        subject = result.getchannel("A").getbbox()
        cropped = result.crop(subject)
        cropped.save(target, format="PNG")
    return {"mode": "subject_matting", "model": "isnet-general-use", "original_path": str(source),
            "path": str(target), "canvas_size": list(result.size),
            "subject_box": list(subject), "subject_size": list(cropped.size), **stats}


def prepare_image(item, source, directory):
    """Runs after acquisition, before captions/editor input. Never changes original."""
    if not needs_cutout(item):
        return Path(source)
    source = Path(source)
    target = Path(directory) / (source.stem + ".cutout.png")
    report = target.with_suffix(".json")
    if not report.exists():
        python = os.environ.get("ASSET_MATTING_PYTHON", str(
            Path(tempfile.gettempdir()) / "filmediting-image-matting/bin/python"))
        from prproducer.creative_local_cache import cached_source
        subprocess.run([python, str(cached_source(Path(__file__).resolve())), str(source), str(target)],
                       check=True, timeout=600)
    metadata = json.loads(report.read_text())
    path = Path(metadata["path"])
    from PIL import Image
    with Image.open(path) as image:
        if "A" not in image.getbands():
            raise ValueError(f"Cutout has no transparent alpha: {path}")
        stats = alpha_stats(image)
    # A cutout cropped to its subject may be opaque out to its own edges, so what proves
    # the background was removed is the full-canvas measurement taken at matting time.
    if stats["alpha_max"] == 0 or metadata.get("alpha_min", stats["alpha_min"]) == 255:
        raise ValueError(f"Cutout has no transparent alpha: {path}")
    item.setdefault("_fulfillment", {})["image_postprocessing"] = metadata
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    metadata = cutout_file(args.source, args.target)
    args.target.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata))
