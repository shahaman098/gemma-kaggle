#!/usr/bin/env python3
"""Create flattened agent bundles for Kaggle dataset upload.

The Kaggle CLI skips or zips subfolders, so the 72-task eval arms are emitted as
single-file agent.yaml documents with the prompt and sampling config inlined.
"""
import shutil
from pathlib import Path

import json
import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "datasets" / "eval_arms"


class Loader(yaml.SafeLoader):
    pass


_BASE = ROOT


def _include(loader, node):
    rel = loader.construct_scalar(node)
    path = (_BASE / rel).resolve()
    text = path.read_text()
    if path.suffix in {".yaml", ".yml"}:
        return yaml.load(text, Loader=Loader)
    return text


Loader.add_constructor("!include", _include)


class Dumper(yaml.SafeDumper):
    pass


def _repr_str(dumper, data):
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


Dumper.add_representer(str, _repr_str)


def flatten(src: Path, name: str, dataset_id: str, title: str):
    global _BASE
    _BASE = src
    cfg = yaml.load((src / "agent.yaml").read_text(), Loader=Loader)
    dest = OUT / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    (dest / "agent.yaml").write_text(
        yaml.dump(cfg, Dumper=Dumper, sort_keys=False, width=1000, allow_unicode=True)
    )
    shutil.copy2(src / "eval_config.yaml", dest / "eval_config.yaml")
    meta = {
        "title": title,
        "id": dataset_id,
        "licenses": [{"name": "Apache 2.0"}],
    }
    (dest / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    files = sorted(p.name for p in dest.iterdir())
    print(f"{name}: {files}")


flatten(
    ROOT / "submission",
    "arm_a_ours_5min",
    "krisshah123/gemma4-agent-arm-a",
    "Gemma4 Agent Arm A",
)
flatten(
    ROOT / "artifacts/configs/lb-0-22-3-tweaks-40-tool-calls-no-training",
    "arm_b_public_022_8min",
    "krisshah123/gemma4-agent-arm-b",
    "Gemma4 Agent Arm B",
)
