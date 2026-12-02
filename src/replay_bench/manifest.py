"""Write ``manifest.json`` for one run: hardware, engine, model, parameters, trace."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(
            cmd, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def gpu_info() -> list[dict[str, str]] | str:
    if shutil.which("nvidia-smi") is None:
        return "none"
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,vbios_version",
            "--format=csv,noheader",
        ]
    )
    keys = ("name", "driver_version", "memory_total", "vbios_version")
    return [
        dict(zip(keys, (f.strip() for f in line.split(","))))
        for line in (out or "").splitlines()
    ]


def engine_info(python: str | None, src: Path | None) -> dict[str, Any]:
    info: dict[str, Any] = {}
    if python:
        info["vllm_version"] = _run(
            [python, "-c", "import vllm; print(vllm.__version__)"]
        )
        info["torch_cuda"] = _run(
            [python, "-c", "import torch; print(torch.__version__, torch.version.cuda)"]
        )
    if src:
        info["commit"] = _run(["git", "-C", str(src), "rev-parse", "HEAD"])
        info["dirty"] = bool(_run(["git", "-C", str(src), "status", "--porcelain"]))
    return info


def model_info(
    model: str, revision: str | None, model_dir: Path | None
) -> dict[str, Any]:
    info: dict[str, Any] = {"id": model, "revision": revision}
    if model_dir:
        info["weights_sha256"] = {
            p.name: weight_digest(p) for p in sorted(model_dir.glob("*.safetensors"))
        }
    return info


def weight_digest(path: Path) -> str:
    """A Hugging Face cache snapshot links each LFS file to a blob named by its
    sha256, so the digest is read from the link instead of rehashing 16 GB."""
    blob = path.resolve().name
    if path.is_symlink() and len(blob) == 64:
        return blob
    return sha256_file(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_params(pairs: list[str]) -> dict[str, str]:
    params = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--param expects key=value, got {pair!r}")
        params[key] = value
    return params


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    meta_path = args.subset.with_name(args.subset.name + ".meta.json")
    return {
        "arm": args.arm,
        "rep": args.rep,
        "written_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "gpu": gpu_info(),
        "engine": engine_info(args.engine_python, args.engine_src),
        "model": model_info(args.model, args.model_revision, args.model_dir),
        "client": {"aiperf": metadata.version("aiperf")},
        "params": parse_params(args.param),
        "trace": {
            "path": args.subset.name,
            "sha256": sha256_file(args.subset),
            "meta": json.loads(meta_path.read_text(encoding="utf-8")),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--rep", type=int, required=True)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--model-dir", type=Path, help="directory with *.safetensors")
    parser.add_argument("--engine-python", help="python of the engine's venv")
    parser.add_argument("--engine-src", type=Path, help="engine git checkout")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = build_manifest(args)
    (args.run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
