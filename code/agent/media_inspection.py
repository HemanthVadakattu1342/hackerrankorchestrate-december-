"""Optional Codex vision inspection for supplied images and sampled video frames."""

import argparse
import json
import math
import os
import sqlite3
import tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageOps

from agent.reasoning import run_structured

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
DATA = ROOT / "dataset"
SCHEMA = CODE / "agent/schemas/creative_inspection.schema.json"
SUPPORTED_STILL_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4"}


def supported_media_asset_paths(media_root):
    """Return the normalized dataset-relative paths of supported media assets."""
    media_root = Path(media_root)
    if not media_root.is_dir():
        return set()
    return {
        path.relative_to(media_root.parent).as_posix()
        for path in media_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_STILL_EXTENSIONS | SUPPORTED_VIDEO_EXTENSIONS
    }


def validate_creative_analysis_report(report, expected_asset_paths):
    """Check that a creative cache covers exactly the current supported assets."""
    if not isinstance(report, dict) or report.get("complete") is not True:
        return False
    if not isinstance(report.get("asset_count"), int):
        return False
    inspections = report.get("inspections")
    if not isinstance(inspections, list):
        return False
    actual_paths = []
    for inspection in inspections:
        if not isinstance(inspection, dict):
            return False
        asset_path = inspection.get("asset_path")
        if not isinstance(asset_path, str) or not asset_path:
            return False
        actual_paths.append(asset_path)
    actual_path_set = set(actual_paths)
    if len(actual_paths) != len(actual_path_set):
        return False
    if actual_path_set != set(expected_asset_paths):
        return False
    if report["asset_count"] != len(actual_paths):
        return False
    still_count = sum(
        Path(asset_path).suffix.lower() in SUPPORTED_STILL_EXTENSIONS
        for asset_path in actual_path_set
    )
    video_count = sum(
        Path(asset_path).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        for asset_path in actual_path_set
    )
    if report.get("still_images_inspected") != still_count:
        return False
    if report.get("videos_decoded_and_inspected") != video_count:
        return False
    for inspection in inspections:
        asset_path = inspection["asset_path"]
        expected_type = (
            "video"
            if Path(asset_path).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            else "image"
        )
        if inspection.get("media_type") not in {expected_type}:
            return False
    return True


def validate_partial_creative_analysis_report(report, expected_asset_paths):
    """Check that resumable partial media-inspection data is safe to reuse."""
    if not isinstance(report, dict) or not isinstance(report.get("inspections"), list):
        return False
    if not isinstance(report.get("usage", {}), dict):
        return False
    inspections = report["inspections"]
    actual_paths = []
    for inspection in inspections:
        if not isinstance(inspection, dict):
            return False
        asset_path = inspection.get("asset_path")
        if not isinstance(asset_path, str) or asset_path not in expected_asset_paths:
            return False
        actual_paths.append(asset_path)
    if len(actual_paths) != len(set(actual_paths)):
        return False
    for inspection in inspections:
        asset_path = inspection["asset_path"]
        expected_type = (
            "video"
            if Path(asset_path).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            else "image"
        )
        if inspection.get("media_type") not in {expected_type}:
            return False
    return True


def ad_metadata():
    with sqlite3.connect(DATA / "ads.sqlite") as connection:
        connection.row_factory = sqlite3.Row
        return {row["media_path"]: {"ad_id": row["ad_id"], "campaign_id": row["campaign_id"],
                                    "brand": row["brand"], "copy": row["ad_copy"], "cta": row["cta"]}
                for row in connection.execute("SELECT * FROM ads WHERE media_path <> ''")}


def sample_video(video_path, output_path, frame_count=3):
    """Decode beginning/middle/late frames and store a labeled storyboard."""
    decoder = imageio_ffmpeg.read_frames(str(video_path), pix_fmt="rgb24")
    metadata = next(decoder)
    width, height = metadata["size"]
    fps = metadata["fps"]
    duration = metadata.get("duration") or 0
    target_times = [duration * fraction for fraction in (0.08, 0.5, 0.9)[:frame_count]]
    target_indices = [max(0, int(round(value * fps))) for value in target_times]
    picked = {}
    try:
        for index, frame_data in enumerate(decoder):
            if index in target_indices:
                picked[index] = Image.frombytes("RGB", (width, height), frame_data)
            if index >= target_indices[-1]:
                break
    finally:
        decoder.close()
    if not picked:
        raise RuntimeError(f"No frames decoded from {video_path}")
    tile_width, tile_height, label_height = 360, 260, 34
    sheet = Image.new("RGB", (tile_width * len(picked), tile_height + label_height), "white")
    draw = ImageDraw.Draw(sheet)
    timestamp_data = []
    for position, (frame_index, frame) in enumerate(sorted(picked.items())):
        frame.thumbnail((tile_width, tile_height))
        x = position * tile_width + (tile_width - frame.width) // 2
        sheet.paste(frame, (x, 0))
        seconds = frame_index / fps
        timestamp_data.append(seconds)
        draw.text((position * tile_width + 8, tile_height + 6), f"{seconds:.2f}s from original", fill="black")
    sheet.save(output_path, quality=92)
    return {"duration_seconds": duration, "fps": fps, "frame_timestamps_seconds": timestamp_data}


def _inspect_batch(items, kind, model, schema_path):
    prompt_assets = []
    for index, item in enumerate(items, 1):
        detail = item["metadata"]
        prompt_assets.append({"asset_path": item["asset_path"], "ad_id": detail.get("ad_id"),
                             "brand": detail.get("brand"), "copy": detail.get("copy"), "cta": detail.get("cta"),
                             "sampled_frames": item.get("frame_info"), "contact_sheet_index": index})
    prompt = (
        f"Inspect these {kind} assets. Return one inspection for each asset_path in the input, preserving the exact path. "
        "Report only visual observations in observed_subject, visible_text, and product_or_location_cues. "
        "Put any performance explanation in creative_hypothesis and label it explicitly as a hypothesis, never a causal conclusion. "
        "Use uncertainty when small text, a frame, or a detail is unclear. For video storyboards, include the provided frame timestamps and observations. "
        "Do not assume copy or CTA is visible unless it appears in the image. The attached contact sheet has numbered tiles in row order; match each tile to contact_sheet_index. Here is the ordered asset list:\n" +
        json.dumps(prompt_assets, ensure_ascii=False, separators=(",", ":")))
    columns, tile_width, tile_height, label_height = 2, 640, 420, 54
    rows_count = math.ceil(len(items) / columns)
    contact_sheet = Image.new("RGB", (columns * tile_width, rows_count * (tile_height + label_height)), "#eeeeee")
    draw = ImageDraw.Draw(contact_sheet)
    for index, item in enumerate(items, 1):
        tile = Image.open(item["image_path"]).convert("RGB")
        tile = ImageOps.contain(tile, (tile_width - 12, tile_height - 12))
        column, row = (index - 1) % columns, (index - 1) // columns
        x, y = column * tile_width, row * (tile_height + label_height)
        contact_sheet.paste(tile, (x + (tile_width - tile.width) // 2, y + (tile_height - tile.height) // 2))
        label = f"{index}. {item['asset_path']}"
        draw.text((x + 8, y + tile_height + 6), label[:100], fill="black")
    with tempfile.TemporaryDirectory(prefix="campaign-contact-sheet-") as temporary:
        sheet_path = Path(temporary) / "contact-sheet.jpg"
        contact_sheet.save(sheet_path, quality=90)
        response, usage = run_structured(prompt, schema_path, images=[str(sheet_path)], model=model, timeout=600)
    inspections = response.get("inspections")
    expected = {item["asset_path"] for item in items}
    if not isinstance(inspections, list):
        raise RuntimeError("Vision response did not contain an inspections array")
    def normalized(value):
        value = str(value).replace("\\", "/")
        path = Path(value)
        if path.is_absolute():
            return os.path.normcase(str(path.resolve())).lower()
        return value.lower()

    aliases, type_by_asset = {}, {}
    for item in items:
        aliases[normalized(item["asset_path"])] = item["asset_path"]
        aliases[normalized(item["image_path"])] = item["asset_path"]
        type_by_asset[item["asset_path"]] = "video" if item.get("frame_info") else "image"
    mapped = set()
    for inspection in inspections:
        supplied = normalized(inspection.get("asset_path", ""))
        if supplied not in aliases or aliases[supplied] in mapped:
            raise RuntimeError("Vision response omitted, duplicated, or invented an asset path")
        inspection["asset_path"] = aliases[supplied]
        expected_type = type_by_asset[aliases[supplied]]
        if inspection.get("media_type") != expected_type:
            raise RuntimeError(f"Vision response returned the wrong media type for {aliases[supplied]}")
        expected_timestamps = next((item.get("frame_info", {}).get("frame_timestamps_seconds", [])
                                    for item in items if item["asset_path"] == aliases[supplied]), [])
        observed_timestamps = []
        for observation in inspection.get("frame_observations", []):
            matched = next((timestamp for timestamp in expected_timestamps
                            if abs(float(observation["time_seconds"]) - timestamp) < 0.02), None)
            if matched is None:
                raise RuntimeError(f"Vision response invented a video timestamp for {aliases[supplied]}")
            observed_timestamps.append(matched)
        if expected_timestamps and set(observed_timestamps) != set(expected_timestamps):
            raise RuntimeError(f"Vision response omitted a sampled frame for {aliases[supplied]}")
        mapped.add(inspection["asset_path"])
    if mapped != expected:
        raise RuntimeError("Vision response omitted one or more attached assets")
    return inspections, usage


def inspect_dataset(output_path=None, model="gpt-6.1-terra", batch_size=15, refresh=False):
    output_path = Path(output_path) if output_path else CODE / "evaluation/creative_analysis.json"
    partial_path = output_path.with_name(output_path.stem + ".partial.json")
    expected_asset_paths = supported_media_asset_paths(DATA / "media")
    existing = None
    if output_path.is_file() and not refresh:
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            if validate_creative_analysis_report(existing, expected_asset_paths):
                return existing
        except (json.JSONDecodeError, OSError):
            pass

    metadata = ad_metadata()
    all_videos = sorted((DATA / "media").rglob("*.mp4"))
    all_stills = sorted([*DATA.joinpath("media").rglob("*.jpg"), *DATA.joinpath("media").rglob("*.jpeg"), *DATA.joinpath("media").rglob("*.png")])
    expected_paths = {path.relative_to(DATA).as_posix() for path in all_videos + all_stills}
    analyses, usage_totals = [], {"calls": 0, "input_tokens": 0, "output_tokens": 0, "model": model}
    if partial_path.is_file() and not refresh:
        try:
            partial = json.loads(partial_path.read_text(encoding="utf-8"))
            if validate_partial_creative_analysis_report(partial, expected_paths):
                partial_analyses = partial["inspections"]
                analyses = partial_analyses
                usage_totals = partial.get("usage", usage_totals)
        except (OSError, json.JSONDecodeError):
            pass
    inspected = {item["asset_path"] for item in analyses}
    videos = [path for path in all_videos if path.relative_to(DATA).as_posix() not in inspected]
    stills = [path for path in all_stills if path.relative_to(DATA).as_posix() not in inspected]

    total_batches = math.ceil(len(stills) / batch_size) + math.ceil(len(videos) / batch_size)
    batch_index = 0

    def checkpoint():
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        partial_path.write_text(json.dumps({"complete": False, "asset_count": len(analyses),
            "inspections": analyses, "usage": usage_totals}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    for start in range(0, len(stills), batch_size):
        current = stills[start:start + batch_size]
        items = [{"asset_path": path.relative_to(DATA).as_posix(), "metadata": metadata.get(path.relative_to(DATA).as_posix(), {}),
                  "image_path": path} for path in current]
        results, usage = _inspect_batch(items, "still-image", model, SCHEMA)
        analyses.extend(results)
        for key in ("calls", "input_tokens", "output_tokens"):
            usage_totals[key] += usage[key]
        batch_index += 1
        checkpoint()
        print(f"Creative vision batch {batch_index}/{total_batches}: {len(analyses)} assets inspected", flush=True)

    with tempfile.TemporaryDirectory(prefix="campaign-video-frames-") as temporary:
        temporary_path = Path(temporary)
        video_items = []
        for index, path in enumerate(videos):
            asset_path = path.relative_to(DATA).as_posix()
            frame_path = temporary_path / f"video-{index:03d}.jpg"
            frame_info = sample_video(path, frame_path)
            video_items.append({"asset_path": asset_path, "metadata": metadata.get(asset_path, {}),
                                "image_path": frame_path, "frame_info": frame_info})
        for start in range(0, len(video_items), batch_size):
            results, usage = _inspect_batch(video_items[start:start + batch_size], "video-storyboard", model, SCHEMA)
            analyses.extend(results)
            for key in ("calls", "input_tokens", "output_tokens"):
                usage_totals[key] += usage[key]
            batch_index += 1
            checkpoint()
            print(f"Creative vision batch {batch_index}/{total_batches}: {len(analyses)} assets inspected", flush=True)

    expected_count = len(all_stills) + len(all_videos)
    asset_ids = [item["asset_path"] for item in analyses]
    if len(analyses) != expected_count or len(set(asset_ids)) != expected_count:
        raise RuntimeError(f"Creative inspection coverage {len(set(asset_ids))}/{expected_count}")
    result = {"complete": True, "asset_count": expected_count, "still_images_inspected": len(all_stills),
              "videos_decoded_and_inspected": len(all_videos), "frame_sampling": "beginning 8%, middle 50%, late 90% of source video",
              "inspections": sorted(analyses, key=lambda entry: entry["asset_path"]), "usage": usage_totals}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial_path.unlink(missing_ok=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect all supplied creative assets using Codex vision.")
    parser.add_argument("--output", default=str(CODE / "evaluation/creative_analysis.json"))
    parser.add_argument("--model", default="gpt-6.1-terra")
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--refresh", action="store_true")
    arguments = parser.parse_args()
    report = inspect_dataset(arguments.output, arguments.model, arguments.batch_size, arguments.refresh)
    print(json.dumps({key: report[key] for key in ("complete", "asset_count", "still_images_inspected", "videos_decoded_and_inspected", "usage")}))
