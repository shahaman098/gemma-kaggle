#!/usr/bin/env python3
"""Flatten the E4B zero-think bundle for the 72-task Kaggle scorer."""
import json
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "submission_e4b"
DEST = ROOT / "artifacts" / "datasets" / "eval_arms" / "arm_e4b_zero"


class Loader(yaml.SafeLoader):
    pass


_BASE = SRC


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

cfg = yaml.load((SRC / "agent.yaml").read_text(), Loader=Loader)
if DEST.exists():
    shutil.rmtree(DEST)
DEST.mkdir(parents=True)
(DEST / "agent.yaml").write_text(
    yaml.dump(cfg, Dumper=Dumper, sort_keys=False, width=1000, allow_unicode=True)
)
shutil.copy2(SRC / "eval_config.yaml", DEST / "eval_config.yaml")
(DEST / "dataset-metadata.json").write_text(json.dumps({
    "title": "Gemma4 Agent E4B Zero",
    "id": "krisshah123/gemma4-agent-e4b",
    "licenses": [{"name": "Apache 2.0"}],
}, indent=2))
print(sorted(p.name for p in DEST.iterdir()))
