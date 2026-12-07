#!/usr/bin/env python3
"""Validate a Gemma 4 Developer Agent submission directory and package it.

Checks the published harness rules that can be verified offline:
  * exactly one root agent config, at the archive root
  * one declared base model from the four permitted quantized variants
  * allowed file extensions, no symlinks, < 3 GiB unpacked
  * adapter directories are well formed and declared
  * eval_config and sampling values are inside the documented ranges

Usage:
  python3 scripts/build_submission.py [submission_dir] [--out dist/submission.zip]
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import yaml

ALLOWED_MODELS = {
    "gemma-4-31b-it-qat-w4a16-ct",
    "gemma-4-12b-it-qat-w4a16-ct",
    "gemma-4-e4b-it-qat-w4a16-ct",
    "gemma-4-e2b-it-qat-w4a16-ct",
}
ALLOWED_EXTENSIONS = {
    ".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors",
}
ROOT_CONFIGS = ("agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml")
MAX_TOTAL_BYTES = 3_221_225_472  # 3 GiB
MAX_TOKENS = 32_768


class IncludeLoader(yaml.SafeLoader):
    pass


def _make_include_loader(root: Path):
    def include(loader, node):
        rel = loader.construct_scalar(node)
        target = (root / rel).resolve()
        if root.resolve() not in target.parents and target != root.resolve():
            raise ValueError(f"!include escapes submission root: {rel}")
        if not target.is_file():
            raise FileNotFoundError(f"!include target missing: {rel}")
        text = target.read_text(encoding="utf-8")
        if target.suffix.lower() in {".yaml", ".yml"}:
            return yaml.load(text, Loader=_make_include_loader(root))
        return text

    loader = type("ScopedIncludeLoader", (IncludeLoader,), {})
    loader.add_constructor("!include", include)
    return loader


def load_yaml(path: Path, root: Path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_make_include_loader(root))


def flatten_agents(root_cfg: dict, base: Path, root: Path, seen=None):
    """Yield (config_path, cfg) for the root and every referenced agent."""
    if seen is None:
        seen = set()
    key = str(base.resolve())
    if key in seen:
        return
    seen.add(key)
    yield base, root_cfg

    for tool in root_cfg.get("tools") or []:
        if isinstance(tool, dict) and "agent_tool" in tool:
            ref = (tool["agent_tool"] or {}).get("config_path")
            if ref:
                p = (base.parent / ref).resolve()
                yield from flatten_agents(load_yaml(p, root), p, root, seen)
    for sub in root_cfg.get("sub_agents") or []:
        ref = sub.get("config_path") if isinstance(sub, dict) else sub
        if ref:
            p = (base.parent / ref).resolve()
            yield from flatten_agents(load_yaml(p, root), p, root, seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission_dir", nargs="?", default="submission")
    ap.add_argument("--out", default="dist/submission.zip")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    root = Path(args.submission_dir).resolve()
    if not root.is_dir():
        sys.exit(f"not a directory: {root}")

    errors, warnings = [], []

    roots = [n for n in ROOT_CONFIGS if (root / n).is_file()]
    if len(roots) != 1:
        errors.append(f"expected exactly one root config, found {roots}")
        print_errors(errors)
        return 1
    root_path = root / roots[0]

    # Files, symlinks, extensions, size
    files = [p for p in root.rglob("*") if p.is_file()]
    dirs = [p for p in root.rglob("*") if p.is_dir()]
    for p in files + dirs:
        if p.is_symlink():
            errors.append(f"symlink not permitted: {p.relative_to(root)}")
    total = 0
    for p in files:
        rel = p.relative_to(root)
        if p.suffix.lower() not in ALLOWED_EXTENSIONS:
            errors.append(f"disallowed extension: {rel}")
        total += p.stat().st_size
    if total > MAX_TOTAL_BYTES:
        errors.append(f"unpacked size {total} exceeds 3 GiB")

    # Agents and model
    try:
        root_cfg = load_yaml(root_path, root)
    except Exception as exc:
        errors.append(f"failed to parse {root_path.name}: {exc}")
        print_errors(errors)
        return 1

    models, adapters_used = set(), set()
    try:
        agents = list(flatten_agents(root_cfg, root_path, root))
    except Exception as exc:
        errors.append(f"failed to resolve agent tree: {exc}")
        print_errors(errors)
        return 1

    for path, cfg in agents:
        if not isinstance(cfg, dict):
            errors.append(f"agent config is not a mapping: {path}")
            continue
        model = cfg.get("model")
        if isinstance(model, str):
            models.add(model.split("/", 1)[-1])
        adapter = cfg.get("adapter")
        if isinstance(adapter, str):
            adapters_used.add(adapter)
        instruction = cfg.get("instruction") or ""
        if path == root_path and "{problem_description}" not in instruction:
            warnings.append("root instruction does not reference {problem_description}")

    if len(models) != 1:
        errors.append(f"expected exactly one base model, found {sorted(models)}")
    elif next(iter(models)) not in ALLOWED_MODELS:
        errors.append(f"model not permitted: {sorted(models)}")

    # Adapters
    adapter_root = root / "adapters"
    if adapters_used:
        for name in sorted(adapters_used):
            d = adapter_root / name
            if not d.is_dir():
                errors.append(f"declared adapter missing: adapters/{name}")
                continue
            for f in ("adapter_config.json", "adapter_model.safetensors"):
                if not (d / f).is_file():
                    errors.append(f"adapter {name} missing {f}")
        declared_dirs = {p.name for p in adapter_root.iterdir()} if adapter_root.is_dir() else set()
        for extra in sorted(declared_dirs - adapters_used):
            warnings.append(f"adapter directory not referenced by any agent: adapters/{extra}")

    # eval_config
    eval_path = root / "eval_config.yaml"
    if eval_path.is_file():
        try:
            ev = load_yaml(eval_path, root) or {}
            section = ev.get("evaluation", ev)
            calls = section.get("max_tool_calls")
            minutes = section.get("max_time_minutes")
            turns = section.get("max_turns")
            timeout = section.get("timeout_seconds")
            if calls is not None and not (0 < int(calls) <= 1000):
                errors.append(f"max_tool_calls out of range: {calls}")
            if minutes is not None and not (0 < float(minutes) <= 720):
                errors.append(f"max_time_minutes out of range: {minutes}")
            if turns is not None and not (0 < int(turns) <= 500):
                errors.append(f"max_turns out of range: {turns}")
            if timeout is not None and not (0 < int(timeout) <= 3600):
                errors.append(f"timeout_seconds out of range: {timeout}")
        except Exception as exc:
            errors.append(f"failed to parse eval_config.yaml: {exc}")

    # Sampling constraints inside every agent
    for path, cfg in agents:
        gen = (cfg or {}).get("generate_content_config") or {}
        if not isinstance(gen, dict):
            continue
        mot = gen.get("max_output_tokens")
        if mot is not None and not (1 <= int(mot) <= MAX_TOKENS):
            errors.append(f"{path.name}: max_output_tokens out of range: {mot}")
        think = (gen.get("thinking_config") or {}).get("thinking_budget")
        if think is not None and not (0 <= int(think) <= MAX_TOKENS):
            errors.append(f"{path.name}: thinking_budget out of range: {think}")

    for w in warnings:
        print(f"WARN  {w}")
    if errors:
        print_errors(errors)
        return 1

    print(f"OK    {len(files)} files, {total / 1024 / 1024:.2f} MiB unpacked")
    print(f"OK    root={root_path.name} model={next(iter(models))}")
    print(f"OK    agents={len(agents)} adapters={sorted(adapters_used) or 'none'}")
    if args.check_only:
        return 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(files):
            rel = p.relative_to(root).as_posix()
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, p.read_bytes())

    with zipfile.ZipFile(out) as zf:
        bad = zf.testzip()
        if bad:
            sys.exit(f"archive corrupt at {bad}")
        names = set(zf.namelist())
        if roots[0] not in names:
            sys.exit(f"archive root is missing {roots[0]}")

    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"ZIP   {out} ({out.stat().st_size / 1024:.1f} KiB) sha256={digest[:16]}")
    return 0


def print_errors(errors):
    for e in errors:
        print(f"FAIL  {e}")


if __name__ == "__main__":
    sys.exit(main())
