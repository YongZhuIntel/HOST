"""Download four training tasks, keeping click_bell held out; no extraction or training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

REPO_ID = "TianxingChen/RoboTwin2.0"
REVISION = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
ARCHIVE_NAME = "aloha-agilex_clean_50.zip"
TRAIN_TASKS = {
    "adjust_bottle": {
        "size": 298659710,
        "sha256": "5554b6b30e37c6ed2f0bbc48079e8ad79d9512e9d4f910a5e71b0d5ad8fbe50e",
    },
    "lift_pot": {
        "size": 280277294,
        "sha256": "17df35b8616e718bab334b0e518ab0bca68d8a1101554250f497262da2ec820f",
    },
    "press_stapler": {
        "size": 213699969,
        "sha256": "233188b276f97b7c40cbf5e9ce44b5ccc223946eaa9013ee0df8ab9303c376f4",
    },
    "stack_blocks_two": {
        "size": 601634751,
        "sha256": "49f0a3581142be4934b5e25cd9e315432315a069ba26e65318417ed691389ecd",
    },
}


def verify_archive(path: Path, size: int, sha256: str) -> None:
    if path.stat().st_size != size:
        raise ValueError(f"Incorrect archive size: {path}; expected {size} bytes")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != sha256:
        raise ValueError(
            f"SHA-256 mismatch: {path}; expected {sha256}, got {digest}. "
            "Re-run with --force-download to replace the damaged download."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/llm/datasets/HOST/robotwin_raw")
    )
    parser.add_argument("--dry-run", action="store_true", help="Print plan without writes or downloads")
    parser.add_argument("--force-download", action="store_true", help="Re-download even cached files")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    total_bytes = sum(item["size"] for item in TRAIN_TASKS.values())
    print(f"Dataset: {REPO_ID} @ {REVISION}", flush=True)
    print(f"Destination: {output_dir}", flush=True)
    print("Held out: click_bell (never included in these training downloads)", flush=True)
    for task, item in TRAIN_TASKS.items():
        print(f"  dataset/{task}/{ARCHIVE_NAME}: {item['size'] / 2**20:.1f} MiB", flush=True)
    print(f"Total: {total_bytes / 2**30:.2f} GiB; 4 tasks x 50 episodes", flush=True)
    if args.dry_run:
        return

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    output_dir.mkdir(parents=True, exist_ok=True)
    needed_bytes = 0
    for task, item in TRAIN_TASKS.items():
        existing = output_dir / "dataset" / task / ARCHIVE_NAME
        existing_bytes = existing.stat().st_size if existing.is_file() else 0
        needed_bytes += item["size"] if args.force_download else max(0, item["size"] - existing_bytes)
    if shutil.disk_usage(output_dir).free < needed_bytes + 256 * 2**20:
        raise OSError(
            f"Insufficient free disk space at {output_dir}: "
            f"need {needed_bytes / 2**30:.2f} GiB plus 256 MiB headroom"
        )
    verified = {}
    for task, item in TRAIN_TASKS.items():
        path = Path(hf_hub_download(
            REPO_ID,
            filename=f"dataset/{task}/{ARCHIVE_NAME}",
            repo_type="dataset",
            revision=REVISION,
            local_dir=output_dir,
            force_download=args.force_download,
        ))
        verify_archive(path, item["size"], item["sha256"])
        verified[task] = {"path": str(path), **item}
        print(f"Verified: {task}", flush=True)
    manifest = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "held_out_tasks": ["click_bell"],
        "archives": verified,
        "status": "downloaded_and_sha256_verified",
    }
    manifest_path = output_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done: {manifest_path}", flush=True)
    print("Archives only: extraction, HOST conversion, DTW labels and fine-tuning are separate steps.")


if __name__ == "__main__":
    main()
