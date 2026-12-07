#!/usr/bin/env python3
"""Build the preregistered N vs V2 (check every edit) confirmation arms.

N  = submission_v81_noskill unchanged (official sample prompt, 8 min / 28 calls).
V2 = N plus the exact five "check every edit" lines from amendment 37.

Outputs single-file agent.yaml bundles for Kaggle dataset upload.
"""
import json
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "datasets" / "eval_arms"
SRC_N = ROOT / "artifacts/repos/gemma4-agent-track-blind-spots/benchmark/gemma_agent/submission_v81_noskill"
SRC_V2 = ROOT / "artifacts" / "datasets" / "confirmation_src" / "arm_v2"

V2_LINES = """- After every `edit_file`, check the file with `run_command`: `python -m py_compile FILE && python -c "import MODULE"` (skip the import when the module cannot be imported on its own).
- Then run ONE related test file, found with `git grep -ln NAME -- '*test*.py'`, as `pytest F -q -x > /tmp/t.log 2>&1; echo EXIT=$?; tail -n 30 /tmp/t.log`.
- A test that already failed before your edit is not yours. A test that asserts the old behavior the issue asks to change is expected to fail; do not revert your fix for it.
- Before `submit_patch`, run `git diff --stat` and `git status` and remove any stray files you created.
- Make scratch files only under /tmp with a `run_command` heredoc; never use `write_file` for scratch files."""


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
    print(f"{name}: {sorted(p.name for p in dest.iterdir())}")


def build_v2_source():
    if SRC_V2.exists():
        shutil.rmtree(SRC_V2)
    shutil.copytree(SRC_N, SRC_V2)
    prompt_path = SRC_V2 / "prompts" / "system.md"
    prompt = prompt_path.read_text()
    anchor = "- For documentation code tasks (e.g. FastAPI), edit executable code under `docs_src/`."
    if anchor not in prompt:
        raise SystemExit("docs_src anchor not found in N prompt")
    prompt_path.write_text(prompt.replace(anchor, anchor + "\n" + V2_LINES, 1))
    print("V2 prompt delta inserted")


build_v2_source()
flatten(SRC_N, "arm_n_sample_8min", "krisshah123/gemma4-agent-arm-n", "Gemma4 Agent Arm N")
flatten(SRC_V2, "arm_v2_check_edit_8min", "krisshah123/gemma4-agent-arm-v2", "Gemma4 Agent Arm V2")
