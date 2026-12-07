
######################################################################
# CELL 2
######################################################################
# Environment checks. Needs the competition's Python 3.12 image (its wheels are built for 3.12 only).
# Without a GPU the notebook runs a CPU self-test (install, data, arms, model files, agent compile, eval config) and stops.
import subprocess, sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit(f'Python {sys.version.split()[0]}: wrong environment. Push with the pinned kernel-metadata.json '
                     '(docker_image gcr.io/kaggle-private-byod/python@sha256:37c64f7d...); the editor latest environment cannot install the wheels.')
SELFTEST = subprocess.run('nvidia-smi', shell=True, capture_output=True).returncode != 0
print('Python', sys.version.split()[0], '| GPU present' if not SELFTEST else '| no GPU: CPU self-test mode')


######################################################################
# CELL 4
######################################################################
import glob
import importlib
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Configure environment variables for offline vLLM serving and LiteLLM routing
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TRANSFORMERS_NO_FLAX'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['VLLM_NO_USAGE_STATS'] = '1'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '1200'
os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'] = '1'
os.environ['NCCL_DEBUG'] = 'WARN'
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['LITELLM_TELEMETRY'] = 'False'
os.environ['LITELLM_LOG'] = 'WARNING'
os.environ['OPENAI_API_KEY'] = os.environ.get('OPENAI_API_KEY', 'EMPTY')
os.environ['LOCAL_API_KEY'] = os.environ.get('LOCAL_API_KEY', 'EMPTY')
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['OTEL_SDK_DISABLED'] = 'true'
os.environ['OTEL_PYTHON_DISABLED'] = 'true'


def configure_logging() -> None:
    """Silence verbose third-party loggers."""
    for name in (
        'LiteLLM',
        'LiteLLM Router',
        'LiteLLM Proxy',
        'litellm',
        'httpx',
        'httpcore',
        'openai',
        'urllib3',
        'opentelemetry',
        'opentelemetry.context',
    ):
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        if 'litellm' in name.lower():
            lg.propagate = False
            lg.handlers.clear()


configure_logging()

def _show_inputs(root='/kaggle/input', depth=3):
    for dp, dn, fn in os.walk(root):
        if dp.count(os.sep) - root.count(os.sep) >= depth: dn[:] = []; continue
        print('  ', dp, '|', len(fn), 'files')
print('inputs mounted:'); _show_inputs()
_hits = glob.glob('/kaggle/input/**/adk_submission*.whl', recursive=True) + glob.glob('/kaggle/input/**/adk_submission*', recursive=True)
assert _hits, 'harness wheelhouse not found under /kaggle/input'
WHEELHOUSE_DIR = Path(_hits[0]).parent
print('wheelhouse:', WHEELHOUSE_DIR, '| wheels:', len(list(WHEELHOUSE_DIR.glob('*.whl'))))

# Remove broken cutlass .pth hooks if present
for pth_pattern in (
    '/usr/local/lib/python*/dist-packages/*cutlass*.pth',
    '/usr/local/lib/python*/site-packages/*cutlass*.pth',
):
    for pth in glob.glob(pth_pattern):
        try:
            os.unlink(pth)
        except OSError:
            pass

# Restore PEP 440 '+cu128' wheel filenames stripped by Kaggle dataset uploads
tmp_whl = Path('/tmp/wheelhouse')
tmp_whl.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE_DIR.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    target_name = (
        w.name.replace('cu128', '+cu128')
        if ('cu128' in w.name and '+' not in w.name)
        else w.name
    )
    target = tmp_whl / target_name
    if not target.exists():
        try:
            os.symlink(w, target)
        except OSError:
            shutil.copyfile(w, target)

wheels = sorted(str(w) for w in tmp_whl.glob('*.whl'))
print(f'Installing {len(wheels)} wheels from {WHEELHOUSE_DIR}...')
subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels],
    check=True,
)
importlib.invalidate_caches()
configure_logging()
print('Wheelhouse installation complete.')

######################################################################
# CELL 6
######################################################################
import re, subprocess, shutil, json
from swegemma.models import load_tasks
import glob
_t = glob.glob('/kaggle/input/**/tasks.jsonl', recursive=True); assert _t, 'tasks.jsonl not found'
DATA_DIR = Path(_t[0]).parent
print('competition data:', DATA_DIR)
WORKING_DIR = Path('/kaggle/working'); WORKING_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR = str(DATA_DIR / 'graphs'); EMBEDDINGS_DIR = str(DATA_DIR / 'embeddings')
MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'

SCORABLE_FALLBACK = ["fastapi_11194", "fastapi_13537", "fastapi_13920", "fastapi_14258", "fastapi_14301", "fastapi_14306", "fastapi_14372", "fastapi_14419", "fastapi_14448", "fastapi_14458", "fastapi_14463", "fastapi_14479", "fastapi_14487", "fastapi_14492", "fastapi_14616", "fastapi_14786", "fastapi_14794", "fastapi_14873", "fastapi_14986", "fastapi_15280", "fastapi_15588", "fastapi_15589", "fastapi_15661", "fastapi_15800", "fastapi_5077", "fastapi_5624", "fastapi_9425", "fastapi_9555", "fastapi_9753", "rich_2725", "rich_2943", "rich_3006", "rich_3043", "rich_3052", "rich_3061", "rich_3063", "rich_3067", "rich_3105", "rich_3180", "rich_3278", "rich_3454", "rich_3468", "rich_3470", "rich_3471", "rich_3472", "rich_3480", "rich_3506", "rich_3518", "rich_3521", "rich_3535", "rich_3675", "rich_3676", "rich_3718", "rich_3772", "rich_3777", "rich_3782", "rich_3882", "rich_3894", "rich_3905", "rich_3930", "rich_3934", "rich_3935", "rich_3938", "rich_3942", "rich_3944", "rich_3953", "rich_4006", "rich_4070", "rich_4075", "rich_4076", "rich_4077", "rich_4079"]
# Agents to score: every folder under /kaggle/input with agent.yaml at its root, except the competition data and
# the scorable-task dataset. Without one, the organizers' sample submission is scored.
import hashlib
_skip = ('gemma4-agent-selftest-scorable-tasks-and-traces', '/snapshots/', '/graphs/', '/embeddings/')
_found = sorted({p.parent for p in Path('/kaggle/input').rglob('agent.yaml')
                 if not any(s in str(p) for s in _skip) and 'sample_submission' not in str(p)})
if not _found:
    _found = sorted({p.parent for p in DATA_DIR.rglob('agent.yaml') if 'sample_submission' in str(p)})[:1]
assert _found, 'no agent.yaml found: attach your submission folder as a dataset'
AGENTS = {}
for d in _found:
    name = re.sub(r'[^A-Za-z0-9_]+', '_', str(d.relative_to('/kaggle/input')))[-60:]
    dst = WORKING_DIR / name; shutil.rmtree(dst, ignore_errors=True); shutil.copytree(d, dst); AGENTS[name] = dst
_m = re.search(r'^model:\s*(\S+)', (next(iter(AGENTS.values())) / 'agent.yaml').read_text(), re.M)
MODEL_NAME = _m.group(1).strip('\'"') if _m else MODEL_NAME
_sc = glob.glob('/kaggle/input/**/control/scorable_tasks_72.txt', recursive=True)
SCORABLE = open(_sc[0]).read().split() if _sc else SCORABLE_FALLBACK
print('agents:', list(AGENTS), '| model:', MODEL_NAME, '| scorable tasks:', len(SCORABLE))

AGENT_DIR = next(iter(AGENTS.values()))
TASKS_PATH = DATA_DIR / 'tasks.jsonl'
tasks = load_tasks(TASKS_PATH)
print('agents:', {k: str(v) for k, v in AGENTS.items()}, '| tasks:', len(tasks))
for k, v in AGENTS.items(): print(k, sorted(str(p.relative_to(v)) for p in v.rglob('*') if p.is_file()))


######################################################################
# CELL 8
######################################################################
# CPU self-test (runs only without a GPU): everything the GPU run needs except serving the model.
if SELFTEST:
    import glob as _g, yaml, types
    from adk_submission import compile_submission
    from adk_submission.discovery import discover_declared_models
    from adk_submission.registry import ModelRegistry
    from swegemma.tools import create_tools
    from swegemma.config import EvalConfig, build_submission_limits
    for name, folder in AGENTS.items():
        dm = discover_declared_models(folder); assert len(dm) == 1, dm; m = next(iter(dm))
        w = [p for p in _g.glob('/kaggle/input/**/config.json', recursive=True) if m in p]; assert w, f'weights for {m} not attached'
        reg = ModelRegistry(); reg.register(m, 'openai/' + m)
        agent = compile_submission(submission_dir=folder, tool_registry=create_tools(types.SimpleNamespace()), model_registry=reg)
        ec = yaml.safe_load((folder / 'eval_config.yaml').read_text())['evaluation']
        limits, gc = build_submission_limits()
        cfg = EvalConfig(tasks_path=TASKS_PATH, snapshots_dir=DATA_DIR / 'snapshots', results_dir=WORKING_DIR / f'selftest_{name}',
                         submission_dir=folder, models=reg, sandbox='subprocess', timeout_seconds=int(ec['timeout_seconds']),
                         max_time_minutes=float(ec['max_time_minutes']), max_tool_calls=int(ec['max_tool_calls']),
                         max_turns=int(ec['max_turns']), limits=limits, generation_constraints=gc,
                         graph_dir=GRAPH_DIR, embeddings_dir=EMBEDDINGS_DIR, wheels_dir=DATA_DIR / 'wheels')
        print('SELFTEST arm', name, '| model', m, '| weights', w[0].rsplit('/', 1)[0], '| agent', agent.name, '| budget', ec)
    ids = {t.instance_id for t in tasks}; need = SCORABLE
    print('SELFTEST tasks found', sum(i in ids for i in need), 'of', len(need)); assert all(i in ids for i in need)
    print('SELFTEST PASS (CPU). For a real score attach GPU L4 x4 and Save Version again.')


######################################################################
# CELL 10
######################################################################
if not SELFTEST:  # needs a GPU
    import litellm
    import torch
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from adk_submission.discovery import discover_declared_models
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

    litellm.drop_params = True

    ALLOWED_MODEL_NAMES = frozenset({
        'gemma-4-31b-it-qat-w4a16-ct',
        'gemma-4-12b-it-qat-w4a16-ct',
        'gemma-4-e4b-it-qat-w4a16-ct',
        'gemma-4-e2b-it-qat-w4a16-ct',
    })
    MODEL_VLLM_EXTRA_ARGS = {
        'gemma-4-12b-it-qat-w4a16-ct': (
            '--hf-overrides',
            '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}',
        ),
    }
    _SAFE_PATH_COMPONENT = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
    INFERENCE_API_KEY = os.environ.get('LOCAL_API_KEY', 'EMPTY')

    # Validate single canonical base model and discover any PEFT LoRA adapters in the submission directory.
    # Note: sample_submission includes dummy LoRA adapters (adapters/main_lora and adapters/tool_lora)
    # shaped for gemma-4-31b-it-qat-w4a16-ct; Cell 2 removes them automatically when MODEL_NAME != 31B.
    declared_models = discover_declared_models(AGENT_DIR)
    assert len(declared_models) == 1, f'Expected exactly 1 declared model, got: {sorted(declared_models)}'
    declared_model = next(iter(declared_models))
    assert declared_model in ALLOWED_MODEL_NAMES, f'Unsupported model {declared_model!r}. Allowed: {sorted(ALLOWED_MODEL_NAMES)}'

    import glob as _g
    _m = [Path(p).parent for p in _g.glob('/kaggle/input/**/config.json', recursive=True) if declared_model in p]
    assert _m, f'weights for {declared_model} not found'
    MODEL_PATH = _m[0]
    print('model path:', MODEL_PATH)
    assert MODEL_PATH.exists(), f'Model weights not found at {MODEL_PATH}. Ensure the model input is attached.'

    adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    adapter_map = getattr(adapters, 'adapters', None) or {}
    for adapter_name in adapter_map:
        assert _SAFE_PATH_COMPONENT.fullmatch(adapter_name), (
            f'Unsafe adapter name {adapter_name!r}: must match [A-Za-z0-9][A-Za-z0-9._-]*'
        )
    detected_ranks = [
        r for info in adapter_map.values() if (r := getattr(info, 'rank', None)) is not None and r > 0
    ]

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
    tp_size = 4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1)

    if 'server_instance' in globals() and server_instance is not None:
        server_instance.stop()

    vllm_cfg = VllmConfig(
        model=str(MODEL_PATH),
        port=8000,
        host='127.0.0.1',
        tool_call_parser='gemma4',
        reasoning_parser='gemma4',
        max_model_len=32768,
        dtype='bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto',
        gpu_memory_utilization=0.90,
        enable_auto_tool_choice=True,
        enable_lora=bool(adapter_map),
        max_loras=max(1, len(adapter_map)),
        max_lora_rank=max(detected_ranks) if detected_ranks else 128,
        scheduler_reserve_full_isl=False,
        tensor_parallel_size=tp_size,
        startup_timeout=60 * 20,
        extra_args=MODEL_VLLM_EXTRA_ARGS.get(declared_model, ()),
    )
    server_instance = VllmServer(vllm_cfg, adapter_manifest=adapters)
    server_instance.start()
    print(f'vLLM server started on {server_instance.base_url} (tp={tp_size})')

    # Register model and LoRA adapter aliases for Google ADK
    models = server_instance.create_model_registry(
        aliases=[declared_model],
        model_prefix='openai/',
        api_key=INFERENCE_API_KEY,
    )

######################################################################
# CELL 12
######################################################################
if not SELFTEST:  # needs a GPU
    import asyncio, concurrent.futures, time
    import pandas as pd, yaml
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.evaluate import Evaluator
    SEL = SCORABLE
    CONCURRENCY = 4
    by_id = {t.instance_id: t for t in tasks}
    SAMPLE_TASKS = [by_id[i] for i in SEL]
    limits, gen_constraints = build_submission_limits()
    ROWS = []
    for name, folder in AGENTS.items():
        ec = yaml.safe_load((folder / 'eval_config.yaml').read_text())['evaluation']
        cfg = EvalConfig(tasks_path=TASKS_PATH, snapshots_dir=DATA_DIR / 'snapshots', results_dir=WORKING_DIR / f'results_{name}',
            submission_dir=folder, models=models, sandbox='subprocess', timeout_seconds=int(ec['timeout_seconds']),
            verification_timeout_seconds=300, max_time_minutes=float(ec['max_time_minutes']), max_tool_calls=int(ec['max_tool_calls']),
            max_turns=int(ec['max_turns']), limits=limits, generation_constraints=gen_constraints, adapter_manifest=adapters,
            context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
            events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
            graph_dir=GRAPH_DIR, embeddings_dir=EMBEDDINGS_DIR, wheels_dir=DATA_DIR / 'wheels', verbose=False)
        ev = Evaluator(cfg)
        async def run_all():
            sem = asyncio.Semaphore(CONCURRENCY)
            async def one(idx, task):
                async with sem:
                    t0 = time.time()
                    try:
                        r = await ev.evaluate_task(task=task, task_index=idx, total_tasks=len(SAMPLE_TASKS))
                        patch = (r.agent_patch or '').strip()
                        row = dict(agent=name, task=task.instance_id, resolved=r.resolved, patch_chars=len(patch), tool_calls=r.tool_calls,
                                   exit_code=r.test_exit_code, seconds=round(r.duration_seconds, 1), error=None,
                                   harness_error=(r.error or '')[:400])
                        (WORKING_DIR / 'test_output').mkdir(exist_ok=True)
                        (WORKING_DIR / 'test_output' / f'{name}__{task.instance_id}.txt').write_text((r.test_output or '')[-6000:])
                        (WORKING_DIR / 'test_output' / f'{name}__{task.instance_id}.patch').write_text(patch)
                    except Exception as e:
                        row = dict(agent=name, task=task.instance_id, resolved=None, patch_chars=None, tool_calls=None, exit_code=None,
                                   seconds=round(time.time() - t0, 1), error=f'{type(e).__name__}: {str(e)[:300]}')
                    print(row, flush=True)
                    pd.DataFrame(ROWS + [row]).to_csv(WORKING_DIR / 'diag_summary_partial.csv', index=False)
                    return row
            return await asyncio.gather(*[one(i, t) for i, t in enumerate(SAMPLE_TASKS, 1)])
        def _go():
            return asyncio.run(run_all())
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            ROWS += pool.submit(_go).result()
    df = pd.DataFrame(ROWS); df.to_csv(WORKING_DIR / 'diag_summary.csv', index=False); print(df.to_string())

    for a in AGENTS:
        s = df[df.agent == a]
        print(a, '| resolved', int(s.resolved.fillna(False).sum()), 'of', len(s), '| no patch', int((s.patch_chars.fillna(0) == 0).sum()), '| errors', int(s.error.notna().sum()))


######################################################################
# CELL 14
######################################################################
if not SELFTEST:  # needs a GPU
    # Per-task readout: tool calls by name, tool errors by type, and the end of each agent transcript.
    import re, json, glob, collections
    for name in AGENTS:
        base = WORKING_DIR / f'results_{name}'
        print('\n' + '=' * 90 + f'\nAGENT {name}\n' + '=' * 90)
        for tr in sorted(glob.glob(str(base / 'traces' / '*.json'))):
            txt = open(tr, errors='ignore').read()
            names = collections.Counter(re.findall(r'"name"\s*:\s*"(run_command|read_file|edit_file|write_file|get_status|submit_patch|get_code_neighbors|search_similar_code|get_code_subgraph|run_skill_script|load_skill|code_analyzer[a-z_]*)"', txt))
            errs = collections.Counter(re.findall(r'error_type\\?"\s*:\s*\\?"([A-Za-z_]+)', txt))
            msgs = re.findall(r'error_message\\?"\s*:\s*\\?"(.{0,200}?)\\?"', txt)[:5]
            print(f'\n--- {tr.split("/")[-1]}  tool calls: {dict(names)}  errors: {dict(errs)}')
            for m in msgs: print('    error:', m)
        for lg in sorted(glob.glob(str(base / 'logs' / '*.log'))):
            lines = open(lg, errors='ignore').read().splitlines()
            print(f'\n--- transcript tail {lg.split("/")[-1]} ({len(lines)} lines)')
            print('\n'.join(l[:220] for l in lines[-45:]))
        for p in sorted(glob.glob(str(base / 'patches' / '*.patch'))):
            s = open(p, errors='ignore').read(); print(f'\n--- patch {p.split("/")[-1]}: {len(s)} chars\n{s[:800]}')


######################################################################
# CELL 16
######################################################################
if not SELFTEST:  # needs a GPU
    server_instance.stop(); print('server stopped')

