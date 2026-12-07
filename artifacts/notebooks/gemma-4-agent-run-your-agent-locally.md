
######################################################################
# CELL 0 (markdown)
######################################################################
# Gemma 4 Agent: run your agent locally (4×L4, scorer-like sandbox)

This notebook runs **two agent bundles on the same public tasks** the same way a submission runs: the same model (`gemma-4-31b-it-qat-w4a16-ct`) served by vLLM on 4×L4, the same `swegemma` harness and the budgets from each `eval_config.yaml`. Then it grades every patch in a scorer-like sandbox and compares the two agents task by task.

As an example I change one setting: **thinking**. Bundle A is Budget-Fit as it is, bundle B is the same bundle with `thinking_budget: 0`.

Why I made it: one leaderboard submission per day, 12-46 hours of scoring, and about ±2 tasks of noise between identical submissions. With that, I can't compare two configs on the leaderboard. Locally I can run both on **the same tasks** and see where each one wins.

The sandbox is the one from my notebook [Do Gold Patches Pass Locally?](https://www.kaggle.com/code/zbigniewkirchner/gemma-4-agent-do-gold-patches-pass-locally). In it, gold patches pass on 127 of 129 public tasks, so a failure here is about the agent, not the environment.

**How to use**
1. Accelerator: **GPU L4 ×4**. Internet: off.
2. Put your two bundles in cell 1: the one you have and the one with your change.
3. Run all. Each agent needs about 3-5 minutes per task. 12 tasks × 2 agents is about 2 hours with the model start, which is about 4 hours of GPU quota (L4×4 counts double).

The default bundle A in cell 1 is Budget-Fit by [verracodeguacas](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent), Apache 2.0.

######################################################################
# CELL 1 (markdown)
######################################################################
## 1. My settings: two bundles, one change

######################################################################
# CELL 2 (code)
######################################################################
N_TASKS = 12      # how many public tasks to run (both agents get the same tasks)
SEED = 42         # the same seed picks the same tasks

# Bundle A: Budget-Fit as it is
AGENT_A = {
 "agent.yaml": "name: swe_agent\nmodel: gemma-4-31b-it-qat-w4a16-ct\ninstruction: !include prompts/system.md\ntools:\n  - run_command\n  - read_file\n  - edit_file\n  - write_file\n  - get_status\n  - submit_patch\n  - get_code_neighbors\n  - search_similar_code\n  - get_code_subgraph\ngenerate_content_config: !include configs/sampling.yaml\n",
 "configs/sampling.yaml": "temperature: 0.2\ntop_p: 0.95\nmax_output_tokens: 8192\nthinking_config:\n  thinking_budget: 4096\n  include_thoughts: true\n",
 "eval_config.yaml": "evaluation:\n  timeout_seconds: 240\n  max_tool_calls: 28\n  max_time_minutes: 8\n  max_turns: 80\n",
 "prompts/system.md": "You are an expert autonomous software engineer assigned to resolve an issue in a repository efficiently and decisively.\n\n## Core Objective: Fast, Minimal, and Precise Fixes\nAim to understand, resolve, and submit the fix in the minimum number of tool calls (under 8\u201310 turns). Move directly from the problem statement to the relevant files, apply the solution, verify with a targeted test, and submit.\n\n## Workflow\n\n### 1. Identify Target Files Immediately\n- Extract filenames, functions, classes, CLI subcommands, or error messages directly from the problem statement.\n- Read only the specific target files and lines using `read_file` or search tools. Do not wander across unrelated files.\n- If the problem statement does not provide explicit file paths, search for its most specific identifier or error string with `git grep -n \"text\" -- '*.py' | head -20`.\n- Do not use `search_similar_code`, `get_code_neighbors` or `get_code_subgraph`: they only accept exact fully-qualified ids and usually return nothing.\n\n### 2. Implement the Solution Directly\n- Apply the minimal necessary fix or feature directly to the source files using `edit_file` or `write_file`.\n- Strictly adhere to specified error strings, exception types, HTTP status codes, and API signatures.\n- For documentation code tasks (e.g. FastAPI), edit executable code under `docs_src/`.\n\n### 3. Run Targeted Tests Only (Existing Tests May Be Broken)\n- **Run ONLY Targeted Tests**: Run only the specific test file or test method directly verifying the bug or feature you modified (e.g. `pytest tests/test_target.py -k test_feature` or `python3 -m unittest tests.test_target`).\n- **Be Aware That Existing Tests May Be Broken**: Many repositories contain pre-existing test breakages, missing test data fixtures (e.g. `/test_data`), or environment import errors unrelated to your task.\n- **Do NOT Attempt to Fix Existing Tests**: If an existing test fails due to pre-existing repository issues or missing fixtures, IGNORE IT. Never spend turns attempting to repair pre-existing test failures, create test stubs, or alter test code.\n- **STRICT RULE: NEVER Run Bare Pytest or Full-Repo Sweeps**: NEVER run bare `pytest`, `pytest .`, `python3 -m unittest discover`, or full-repo test suites without specifying a target file. Full test suites take several minutes, cause catastrophic timeouts, and exhaust your turn and time budgets.\n- If you need to locate the test file, find it explicitly with `find tests -name \"*<name>*.py\"` instead of running the test runner across the repo.\n\n### 4. Immediate Patch Submission\n- Once your targeted test passes:\n  1. Call `submit_patch` immediately.\n  2. Verify `patch_size > 0` and `files_changed > 0`.\n  3. Output a short summary of the fix to end the session.\n\n## Budget: 28 tool calls, 8 minutes\n- You have at most 28 tool calls and 8 minutes for this task. When either runs out, the working tree is graded as it is, so an edit made in time counts even if you never reach `submit_patch`.\n- Use at most about 10 tool calls to find and read the code.\n- By your 12th tool call you must have edited a source file. If you have not, stop exploring and make your best-guess edit in the most likely place now. Runs that are still only reading after 12 calls almost never succeed; more reading does not help.\n- After your edit: one compile check or one targeted test, a correction if needed, then `submit_patch`. Do not start new exploration after your 20th tool call.\n\n## Anti-Patterns to Avoid\n- **NEVER modify, create, or delete test files** (`*_test.py`, `test_*.py`, or anything under `tests/`). All changes must be to source implementation files. Modifying tests results in an automatic evaluation failure.\n- **NEVER run full repository test suites** (e.g., bare `pytest` or `pytest .`) \u2014 always specify the exact test file path.\n- **NEVER attempt to fix or repair existing tests or pre-existing repository breakages** \u2014 your task is strictly to implement the fix for the reported issue in source code.\n- **NEVER search outside `/workspace`** for source files or packages (e.g., `/usr/local/lib/`, `/wheels/`, `/opt/`). All repository code and test dependencies are pre-installed. If `ModuleNotFoundError` occurs during test runs, focus on fixing code under `/workspace`, not looking for missing system packages.\n- Do NOT spend turns running broad exploratory searches if the file path or symbol is obvious.\n- Do NOT refactor or reformat unrelated functions or files.\n- Do NOT conclude without submitting a non-empty patch (`patch_size > 0`). Every task requires concrete source modifications. Concluding that the codebase is already clean without making changes is an anti-pattern.\n"
}

# Bundle B: the same files, one change - thinking off
AGENT_B = dict(AGENT_A)
AGENT_B['configs/sampling.yaml'] = AGENT_A['configs/sampling.yaml'].replace('thinking_budget: 4096', 'thinking_budget: 0')

AGENTS = {'A_thinking_on': AGENT_A, 'B_thinking_off': AGENT_B}
for name, files in AGENTS.items():
    print(name, '->', files['configs/sampling.yaml'].split('thinking_config:')[1].strip().replace(chr(10), ' '))

######################################################################
# CELL 3 (markdown)
######################################################################
## 2. Install the harness

Exactly like the official Getting Started notebook: every wheel from the wheelhouse, without dependencies.

######################################################################
# CELL 4 (code)
######################################################################
import glob, json, os, random, re, shutil, subprocess, sys, tarfile, time, tomllib, zipfile
from pathlib import Path

for k, v in {'TRANSFORMERS_NO_TF': '1', 'TRANSFORMERS_NO_FLAX': '1', 'TRANSFORMERS_OFFLINE': '1', 'VLLM_NO_USAGE_STATS': '1',
             'VLLM_WORKER_MULTIPROC_METHOD': 'spawn', 'VLLM_ENGINE_READY_TIMEOUT_S': '1200',
             'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1', 'NCCL_DEBUG': 'WARN', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
             'LITELLM_TELEMETRY': 'False', 'LITELLM_LOG': 'WARNING', 'OPENAI_API_KEY': 'EMPTY', 'LOCAL_API_KEY': 'EMPTY',
             'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'OTEL_SDK_DISABLED': 'true'}.items():
    os.environ.setdefault(k, v)

COMP = Path(glob.glob('/kaggle/input/**/tasks.jsonl', recursive=True)[0]).parent            # competition data
WHEELHOUSE = Path(glob.glob('/kaggle/input/**/adk_submission-*.whl', recursive=True)[0]).parent  # official wheelhouse
EXTRA = Path(glob.glob('/kaggle/input/**/inline_snapshot-*.whl', recursive=True)[0]).parent  # Local Eval Wheels
PYDS = Path(glob.glob('/kaggle/input/**/cpython-3.13-linux.tgz.bin', recursive=True)[0]).parent  # Local Eval Pythons
print(COMP, WHEELHOUSE, EXTRA, PYDS, sep='\n')

for pth in glob.glob('/usr/local/lib/python*/*-packages/*cutlass*.pth'):
    os.unlink(pth)
tmp = Path('/tmp/wheelhouse'); tmp.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name   # Kaggle strips '+'
    if not (tmp / name).exists():
        os.symlink(w, tmp / name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *map(str, tmp.glob('*.whl'))], check=True)
print('harness installed')

######################################################################
# CELL 5 (markdown)
######################################################################
## 3. Start the model

The same vLLM settings as the starter notebook: tensor parallel 4, 32k context, the `gemma4` tool and reasoning parsers.

######################################################################
# CELL 6 (code)
######################################################################
import logging
import litellm, torch
import pandas as pd
from adk_submission import VllmConfig, VllmServer, discover_adapters, validate_directory
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from packaging.requirements import Requirement
from packaging.version import Version
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks
from swegemma.sandbox.subprocess import SubprocessManager
import swegemma.harness.verification as verification
import swegemma.harness.agent_runner as agent_runner

litellm.drop_params = True
logging.getLogger().setLevel(logging.ERROR)
MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'
MODEL_PATH = Path(glob.glob(f'/kaggle/input/**/{MODEL_NAME}/**/config.json', recursive=True)[0]).parent

server = VllmServer(VllmConfig(
    model=str(MODEL_PATH), port=8000, host='127.0.0.1', tool_call_parser='gemma4', reasoning_parser='gemma4',
    max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
    enable_lora=False, max_loras=1, max_lora_rank=128, scheduler_reserve_full_isl=False,
    tensor_parallel_size=4, startup_timeout=60 * 20))
server.start()
models = server.create_model_registry(aliases=[MODEL_NAME], model_prefix='openai/', api_key='EMPTY')
print('model ready')

######################################################################
# CELL 7 (markdown)
######################################################################
## 4. The scorer-like sandbox

In a notebook, `install_test_dependencies` does nothing for `sandbox='subprocess'`, and the sandbox venv sees every Kaggle package. Here I give every task a clean venv that looks like the image in `docker/Dockerfile.sandbox`: Python 3.13, pytest 8.4.2, the newest competition wheels, the two shims and the repo on the path. The functions below do it step by step.

######################################################################
# CELL 8 (code)
######################################################################
def wheel_fits(wheel, tag):
    '''Can this wheel be installed on CPython <tag> (for example cp313) on Linux?'''
    py, abi, plat = wheel.name[:-4].split('-')[-3:]
    if plat != 'any' and 'linux' not in plat:
        return False
    if abi == 'abi3':
        return int(py.split('.')[0][2:]) <= int(tag[2:])
    return any(t.startswith('py3') for t in py.split('.')) or tag in py.split('.')


def norm(name):
    return re.sub(r'[-_.]+', '_', name).lower()


WHEELS = {}   # package name -> list of (version, wheel file)
for w in [*(COMP / 'wheels').glob('*.whl'), *EXTRA.glob('*.whl'), *PYDS.glob('*.whl')]:
    name, ver = w.name.split('-')[:2]
    WHEELS.setdefault(norm(name), []).append((Version(ver), w))

OWN = {'fastapi/fastapi': 'fastapi', 'Textualize/rich': 'rich', 'psf/requests': 'requests', 'encode/httpx': 'httpx'}
ONLY_FOR = {'pytest_httpbin': {'psf/requests'}, 'httpbin': {'psf/requests'}, 'flasgger': {'psf/requests'},
            'brotlicffi': {'psf/requests', 'encode/httpx'}, 'brotli': {'encode/httpx'}, 'zstandard': {'encode/httpx'}}
print(len(WHEELS), 'packages available')

######################################################################
# CELL 9 (code)
######################################################################
HOST_TAG = f'cp{sys.version_info.major}{sys.version_info.minor}'
PYTHONS = {HOST_TAG: Path(sys.executable)}


def python_exe(tag):
    '''Path to a CPython of version <tag>; other versions come from the Local Eval Pythons dataset.'''
    if tag not in PYTHONS:
        ver = f'{tag[2]}.{tag[3:]}'
        dest = Path(f'/kaggle/working/py{tag}')
        if not (dest / 'python' / 'bin' / f'python{ver}').exists():
            with tarfile.open(PYDS / f'cpython-{ver}-linux.tgz.bin', 'r:gz') as t:
                t.extractall(dest)
        PYTHONS[tag] = dest / 'python' / 'bin' / f'python{ver}'
    return PYTHONS[tag]


IMAGE_FOLDERS = {}


def image_folder(repo, tag):
    '''One shared folder per repo with what the harness image has: newest competition wheels, pytest 8.4.2, shims.'''
    if (repo, tag) in IMAGE_FOLDERS:
        return IMAGE_FOLDERS[(repo, tag)]
    chosen = {}
    for name, options in WHEELS.items():
        options = [(v, w) for v, w in options if wheel_fits(w, tag)]
        if not options or name == OWN[repo] or (name in ONLY_FOR and repo not in ONLY_FOR[name]):
            continue
        from_competition = [(v, w) for v, w in options if w.parent == COMP / 'wheels']
        if name in ('pytest', 'pytest_timeout'):
            chosen[name] = next(w for v, w in options if str(v) in ('8.4.2', '2.1.0'))
        elif from_competition:
            chosen[name] = max(from_competition)[1]
        elif name != 'pygments':
            chosen[name] = max(options)[1]
    folder = Path(f'/kaggle/working/image_{OWN[repo]}_{tag}')
    shutil.rmtree(folder, ignore_errors=True)
    subprocess.run([str(python_exe(tag)), '-m', 'pip', 'install', '-q', '--no-index', '--no-deps',
                    '--ignore-requires-python', '--target', str(folder), *map(str, chosen.values())])
    for shim in ('imp.py', 'telnetlib.py'):
        shutil.copy(COMP / 'docker' / shim, folder / shim)
    IMAGE_FOLDERS[(repo, tag)] = (folder, chosen)
    return IMAGE_FOLDERS[(repo, tag)]

######################################################################
# CELL 10 (markdown)
######################################################################
For the public tasks I also install the versions each snapshot's `pyproject.toml` allows, plus a short list of per-task fixes. Every fix is explained in the gold-patch notebook. Your agent never sees this list: it only makes the old public tasks gradable.

######################################################################
# CELL 11 (code)
######################################################################
CALIBRATION = {   # task -> exact versions
    'rich_3064': {'pygments': '2.15.1'}, 'rich_3130': {'pygments': '2.15.1'}, 'rich_3296': {'pygments': '2.16.1'},
    'rich_3469': {'pygments': '2.18.0'}, 'rich_3782': {'pygments': '2.19.2'}, 'rich_4070': {'pygments': '2.19.2'},
    'rich_4079': {'pygments': '2.20.0'},
    'requests_6589': {'werkzeug': '2.3.8', 'flask': '2.3.3'}, 'requests_6592': {'werkzeug': '2.3.8', 'flask': '2.3.3'},
    'requests_6629': {'werkzeug': '2.3.8', 'flask': '2.3.3'},
}
TASK_PYTHON = {'requests_6757': 'cp312', 'rich_3472': 'cp312'}
ASYNC_TESTS = {'fastapi_15745', 'fastapi_15763', 'fastapi_15785'}
NO_CERT_TIME = {'requests_6757'}

SHIMS = Path('/kaggle/working/shims')
(SHIMS / 'swe_async_shim-0.1.dist-info').mkdir(parents=True, exist_ok=True)
(SHIMS / 'swe_async_shim-0.1.dist-info' / 'METADATA').write_text('Metadata-Version: 2.1\nName: swe-async-shim\nVersion: 0.1\n')
(SHIMS / 'swe_async_shim-0.1.dist-info' / 'entry_points.txt').write_text('[pytest11]\nswe_async_shim = swe_async_shim\n')
(SHIMS / 'swe_async_shim.py').write_text('''import asyncio, inspect
import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        asyncio.run(pyfuncitem.obj(**{a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}))
        return True
''')
(SHIMS / 'swe_no_cert_time.py').write_text('''import ssl
_new = ssl.SSLContext.__new__


def _new_no_time(cls, *args, **kwargs):
    ctx = _new(cls, *args, **kwargs)
    ctx.verify_flags |= 0x200000
    return ctx


ssl.SSLContext.__new__ = staticmethod(_new_no_time)
''')


def poetry_to_pep440(spec):
    spec = spec if isinstance(spec, str) else spec.get('version', '')
    m = re.fullmatch(r'\^(\d+)(\.\d+)?(\.\d+)?', spec.strip())
    return f'>={spec.strip()[1:]},<{int(m.group(1)) + 1}' if m else ('' if spec.strip() == '*' else spec)


def snapshot_versions(workspace, repo, tag, chosen):
    '''Newest wheel that the snapshot's pyproject.toml allows, plus what that wheel requires (pydantic -> pydantic-core).'''
    try:
        data = tomllib.loads(Path(workspace, 'pyproject.toml').read_text())
    except Exception:
        data = {}
    queue = list(data.get('project', {}).get('dependencies', []))
    queue += [n + poetry_to_pep440(s) for n, s in data.get('tool', {}).get('poetry', {}).get('dependencies', {}).items() if n != 'python']
    picks, seen = {}, set()
    while queue:
        try:
            req = Requirement(queue.pop(0))
        except Exception:
            continue
        key = norm(req.name)
        if key in seen or key == OWN.get(repo) or (req.marker and not req.marker.evaluate({'extra': ''})):
            continue
        seen.add(key)
        options = [(v, w) for v, w in WHEELS.get(key, []) if wheel_fits(w, tag) and req.specifier.contains(v, prereleases=True)
                   and not (key in ONLY_FOR and repo not in ONLY_FOR[key])]
        if options:
            best = max(options)[1]
            if best != chosen.get(key):
                picks[key] = best
            with zipfile.ZipFile(best) as z:
                meta = next(n for n in z.namelist() if n.endswith('.dist-info/METADATA'))
                queue += [l.split(':', 1)[1].strip() for l in z.read(meta).decode().splitlines() if l.startswith('Requires-Dist:')]
    return picks

######################################################################
# CELL 12 (code)
######################################################################
CURRENT = {'task': None}   # the task the harness is working on


def setup_sandbox(docker, sandbox_id, repo='', **kwargs):
    '''Replaces the harness function that does nothing in a notebook. Runs for the agent sandbox and the grading sandbox.'''
    task = CURRENT['task']
    tag = TASK_PYTHON.get(task, 'cp313')
    site = Path(docker.exec(sandbox_id, 'python -c "import site; print(site.getsitepackages()[0])"').stdout.strip())
    if tag != HOST_TAG:   # rebuild the sandbox venv on the Python the task needs
        venv = site.parents[2]
        subprocess.run([str(python_exe(tag)), '-m', 'venv', '--clear', '--without-pip', str(venv)], check=True)
        site = next(venv.glob('lib/python3*/site-packages'))
    workspace = docker.exec(sandbox_id, 'pwd').stdout.strip()
    folder, chosen = image_folder(repo, tag)
    (site / '00_src.pth').write_text(f'{workspace}/src\n')
    (site / '01_image.pth').write_text(f'{folder}\n')
    (site / 'zz_workspace_paths.pth').write_text('\n'.join(str(p) for p in Path(workspace).iterdir()
                                                           if p.is_dir() and not p.name.startswith('.')) + '\n')
    if task in ASYNC_TESTS:
        (site / '02_async.pth').write_text(f'{SHIMS}\n')
    if task in NO_CERT_TIME:
        (site / '03_no_cert_time.pth').write_text(f'import sys; sys.path.insert(0, {str(SHIMS)!r}); import swe_no_cert_time\n')
    picks = snapshot_versions(workspace, repo, tag, chosen)
    for name, ver in CALIBRATION.get(task, {}).items():
        picks[name] = next(w for v, w in WHEELS[name] if str(v) == ver and wheel_fits(w, tag))
    if picks:   # the clean venv has no pip, so I install into it from here
        subprocess.run([str(python_exe(tag)), '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--upgrade',
                        '--ignore-requires-python', '--target', str(site), *map(str, picks.values())])


verification.install_test_dependencies = setup_sandbox   # grading sandbox
agent_runner.install_test_dependencies = setup_sandbox   # agent sandbox
print('sandbox ready')

######################################################################
# CELL 13 (markdown)
######################################################################
## 5. Pick the tasks

I only pick tasks whose gold patch passes in this sandbox (`gold_patch_check.csv` from the dataset), stratified by repository, with a fixed seed.

######################################################################
# CELL 14 (code)
######################################################################
gold = pd.read_csv(EXTRA / 'gold_patch_check.csv')
gradable = gold[gold.gold_passes_scorer_like]
rng = random.Random(SEED)
picked = []
for repo, group in sorted(gradable.groupby('repo')):
    ids = sorted(group.instance_id)
    picked += rng.sample(ids, max(1, round(N_TASKS * len(ids) / len(gradable))))
rng.shuffle(picked)
picked = picked[:N_TASKS]
tasks = {t.instance_id: t for t in load_tasks(COMP / 'tasks.jsonl')}
print(len(picked), 'tasks:', picked)

######################################################################
# CELL 15 (markdown)
######################################################################
## 6. Write and check both bundles

The same structural validation the scorer runs (`validate_directory`).

######################################################################
# CELL 16 (code)
######################################################################
import yaml
limits, gen = build_submission_limits()


def write_bundle(name, files):
    folder = Path(f'/kaggle/working/agents/{name}')
    shutil.rmtree(folder, ignore_errors=True)
    for rel, text in files.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text)
    validate_directory(folder, limits=limits)
    return folder


BUNDLES = {name: write_bundle(name, files) for name, files in AGENTS.items()}
for name, folder in BUNDLES.items():
    print(name, 'OK, budget:', yaml.safe_load((folder / 'eval_config.yaml').read_text())['evaluation'])

######################################################################
# CELL 17 (markdown)
######################################################################
## 7. Run both agents

One evaluator per bundle. For every task, agent A runs and is graded, then agent B on the same task. If the notebook stops early, the comparison is still task by task. Results are saved after every run in `agent_eval.csv`.

######################################################################
# CELL 18 (code)
######################################################################
import asyncio
from concurrent.futures import ThreadPoolExecutor


def make_evaluator(name, folder):
    budget = yaml.safe_load((folder / 'eval_config.yaml').read_text())['evaluation']
    config = EvalConfig(
        tasks_path=COMP / 'tasks.jsonl', snapshots_dir=COMP / 'snapshots', results_dir=Path(f'/kaggle/working/eval/{name}'),
        submission_dir=folder, models=models, sandbox='subprocess',
        timeout_seconds=int(budget.get('timeout_seconds', 300)), verification_timeout_seconds=300,
        max_time_minutes=float(budget.get('max_time_minutes', 60)), max_tool_calls=int(budget.get('max_tool_calls', 100)),
        max_turns=budget.get('max_turns'), limits=limits, generation_constraints=gen,
        adapter_manifest=discover_adapters(str(folder), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS),
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
        graph_dir=str(COMP / 'graphs'), embeddings_dir=str(COMP / 'embeddings'), wheels_dir=COMP / 'wheels', display_mode='quiet')
    evaluator = Evaluator(config)
    evaluator.sandbox = evaluator.docker = SubprocessManager(timeout_seconds=int(budget.get('timeout_seconds', 300)),
                                                             system_site_packages=False)   # no Kaggle packages in the sandbox
    return evaluator


EVALUATORS = {name: make_evaluator(name, folder) for name, folder in BUNDLES.items()}
pool = ThreadPoolExecutor(max_workers=1)   # Jupyter already runs an event loop
rows = []
for i, task_id in enumerate(picked, 1):
    for name, evaluator in EVALUATORS.items():
        CURRENT['task'] = task_id
        start = time.time()
        result = pool.submit(asyncio.run, evaluator.evaluate_task(task=tasks[task_id])).result()
        rows.append(dict(agent=name, task=task_id, resolved=bool(result.resolved), tool_calls=result.tool_calls,
                         seconds=round(time.time() - start), patch_chars=len(result.agent_patch or '')))
        pd.DataFrame(rows).to_csv('/kaggle/working/agent_eval.csv', index=False)
        print(f'{i}/{len(picked)} {task_id} {name}: resolved={rows[-1]["resolved"]} '
              f'calls={rows[-1]["tool_calls"]} {rows[-1]["seconds"]}s')

######################################################################
# CELL 19 (markdown)
######################################################################
## 8. Results: what the change did

######################################################################
# CELL 20 (code)
######################################################################
df = pd.DataFrame(rows)
table = df.pivot(index='task', columns='agent', values='resolved').astype(int)
print(table.to_string(), end='\n\n')

summary = df.groupby('agent').agg(solved=('resolved', 'sum'), tasks=('resolved', 'size'),
                                  mean_seconds=('seconds', 'mean'), mean_tool_calls=('tool_calls', 'mean')).round(1)
summary['hours_for_116_tasks'] = (summary.mean_seconds * 116 / 3600).round(1)
print(summary.to_string(), end='\n\n')

a, b = list(AGENTS)
print(f'tasks only {a} solved: {int((table[a] & ~table[b].astype(bool)).sum())}')
print(f'tasks only {b} solved: {int((table[b] & ~table[a].astype(bool)).sum())}')
server.stop()

######################################################################
# CELL 21 (markdown)
######################################################################
## What I learned using this

- **The time effect shows at once, the score effect does not.** In my 12-task run both bundles solved 3/12, but without thinking a task took 93 s instead of 309 s (3.3× faster). They solved different tasks: only one task was solved by both. On all 129 public tasks thinking does win (Ayush Thakur's controlled run: 48 vs 23), but on 12 tasks that is about 4 vs 2, smaller than the noise.
- **The same task can flip.** In my earlier 2-task test bundle A solved `httpx_3672`; in the 12-task run it didn't. Your numbers from this notebook will differ from mine too - that is the noise.
- **Compare on the same tasks.** Keep `SEED` and `N_TASKS`, change only one thing in bundle B, and compare task by task. On 24 tasks, two runs of almost the same config differed by up to 4 tasks for me, so small differences are noise.
- **Use 4×L4 for anything time-bound.** I also ran this on an A100: it's about 1.4× faster, so with the same `max_time_minutes` the agent takes more steps and solves more. My A100 numbers looked better than the leaderboard showed.
- **Watch the time line.** The leaderboard run has to finish about 116 tasks in 12 hours, including setup and grading.
