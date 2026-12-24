"""Load and validate the shipped YAML data."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import yaml

STATUSES = {"sourced", "derived", "estimate", "sourced, 3rd-party"}
FILES = ("hardware", "models", "workloads", "benchmarks")


def _data_dir() -> Path:
    # data/ ships inside the package as box_sizer/data and in the repo root.
    pkg = resources.files("box_sizer").joinpath("data")
    if pkg.is_dir():
        return Path(str(pkg))
    return Path(__file__).resolve().parents[2] / "data"


def load() -> dict:
    d = {}
    for name in FILES:
        d[name] = yaml.safe_load((_data_dir() / f"{name}.yaml").read_text())
    return d


def _walk(node, path, out):
    if isinstance(node, dict):
        if "value" in node and "status" in node:
            out.append((path, node))
        for k, v in node.items():
            _walk(v, f"{path}.{k}", out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _walk(v, f"{path}[{i}]", out)


def labelled_values(data: dict) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    _walk(data, "", out)
    return out


def validate(data: dict) -> list[str]:
    """Return a list of problems. Every labelled number needs status, source and date."""
    problems = []
    for path, node in labelled_values(data):
        if node.get("status") not in STATUSES:
            problems.append(f"{path}: bad or missing status {node.get('status')!r}")
        if not (node.get("source") or node.get("basis")):
            problems.append(f"{path}: missing source")
        if "url" not in node and "basis_url" not in node:
            problems.append(f"{path}: missing url field (null allowed if research has none)")
        if not node.get("date"):
            problems.append(f"{path}: missing date")
        if node.get("status") in {"derived", "estimate"} and not (
            node.get("formula") or node.get("note") or node.get("basis") or node.get("source")
        ):
            problems.append(f"{path}: derived/estimate without formula or note")
    ids = [h["id"] for h in data["hardware"]["hardware"]]
    if len(ids) != len(set(ids)):
        problems.append("duplicate hardware ids")
    return problems


def to_json(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=False)
