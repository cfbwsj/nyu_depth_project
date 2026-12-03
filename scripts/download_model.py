#!/usr/bin/env python3
"""Download an official metric model at an immutable revision, then work offline."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MODEL_IDS = {
    size: f"depth-anything/Depth-Anything-V2-Metric-Indoor-{size.title()}-hf"
    for size in ("small", "base", "large")
}
LICENSES = {"small": "apache-2.0", "base": "cc-by-nc-4.0", "large": "cc-by-nc-4.0"}
LICENSE_SOURCE = "https://github.com/DepthAnything/Depth-Anything-V2#license"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_snapshot(directory):
    directory = Path(directory)
    for name in ("config.json", "preprocessor_config.json"):
        if not (directory / name).is_file():
            raise RuntimeError(f"Download is missing {name}")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if (
        config.get("model_type") != "depth_anything"
        or config.get("depth_estimation_type") != "metric"
    ):
        raise RuntimeError("Downloaded checkpoint is not Depth Anything metric depth")
    if config.get("max_depth") != 20:
        raise RuntimeError("Expected indoor metric checkpoint with max_depth=20")
    weights = sorted(directory.glob("*.safetensors"))
    if not weights:
        raise RuntimeError("Download contains no safetensors weights")
    from safetensors import safe_open

    for path in weights:
        with safe_open(path, framework="pt", device="cpu") as tensors:
            if not list(tensors.keys()):
                raise RuntimeError(f"Empty weight file: {path}")
    return weights


def check_existing(directory, model_id, requested_revision):
    provenance_file = directory / "provenance.json"
    if not provenance_file.is_file():
        raise FileExistsError(
            f"{directory} already exists without provenance; use a new --out directory"
        )
    provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
    if provenance.get("model_id") != model_id:
        raise FileExistsError(f"{directory} belongs to another model; use a new --out directory")
    if requested_revision and requested_revision != provenance.get("revision"):
        raise FileExistsError(
            f"{directory} is pinned to {provenance.get('revision')}; use that exact SHA or a new --out directory"
        )
    validate_snapshot(directory)
    hashes = provenance.get("sha256", {})
    if not hashes:
        raise RuntimeError(f"Missing integrity hashes in {provenance_file}")
    for filename, expected in hashes.items():
        path = directory / filename
        if Path(filename).name != filename or not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Local snapshot integrity check failed: {filename}")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=MODEL_IDS, default="large")
    parser.add_argument("--out", type=Path, help="Default: checkpoints/dav2-indoor-<size>")
    parser.add_argument(
        "--revision",
        help="Hub revision to resolve once; existing snapshots require their exact SHA",
    )
    args = parser.parse_args()
    out = (args.out or ROOT / "checkpoints" / f"dav2-indoor-{args.size}").expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(ROOT / "checkpoints" / ".hf-cache"))
    from filelock import FileLock
    from huggingface_hub import HfApi, snapshot_download
    from requests.exceptions import SSLError

    model_id = MODEL_IDS[args.size]
    with FileLock(str(out.parent / f".{out.name}.lock")):
        if out.exists():
            provenance = check_existing(out, model_id, args.revision)
            print(f"Verified existing snapshot: {out}\nRevision: {provenance['revision']}")
            return
        try:
            info = HfApi(token=False).model_info(
                model_id, revision=args.revision or "main", timeout=30
            )
        except SSLError as error:
            raise RuntimeError(
                "The HTTPS certificate from Hugging Face (or the configured proxy) failed verification. "
                "Fix the proxy/certificate chain or download from a trusted network; TLS verification "
                "has not been disabled. An existing verified local snapshot works offline."
            ) from error
        revision = info.sha
        if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise RuntimeError("Hub did not return an immutable commit SHA")
        card = info.card_data.to_dict() if info.card_data is not None else {}
        license_name = card.get("license") or LICENSES[args.size]
        if license_name != LICENSES[args.size]:
            raise RuntimeError(
                f"Unexpected model license {license_name!r}; inspect the official model card"
            )
        staging = out.parent / f".{out.name}.download"
        request_file = staging / "download-request.json"
        request = {"model_id": model_id, "revision": revision}
        if staging.exists():
            if not request_file.is_file() or json.loads(request_file.read_text()) != request:
                raise FileExistsError(
                    f"{staging} contains a different partial download; choose a new --out directory"
                )
        else:
            staging.mkdir()
            request_file.write_text(json.dumps(request, indent=2), encoding="utf-8")
        print(
            f"Downloading {model_id}\nRevision: {revision}\nLicense: {license_name} ({LICENSE_SOURCE})",
            flush=True,
        )
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            local_dir=str(staging),
            token=False,
            allow_patterns=["*.json", "*.safetensors", "README.md", "LICENSE*"],
            max_workers=4,
        )
        weights = validate_snapshot(staging)
        files = [staging / "config.json", staging / "preprocessor_config.json", *weights]
        provenance = request | {
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "license": license_name,
            "license_source": LICENSE_SOURCE,
            "source_url": f"https://huggingface.co/{model_id}/tree/{revision}",
            "sha256": {path.name: sha256(path) for path in files},
        }
        (staging / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        request_file.unlink()
        staging.rename(out)
        print(f"Verified metric checkpoint ready: {out}", flush=True)


if __name__ == "__main__":
    main()
