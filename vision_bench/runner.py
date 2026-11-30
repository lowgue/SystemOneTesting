"""Serial, resumable comparison runner with frozen input and machine identity."""
from __future__ import annotations

from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import sys
import threading
import time

from PIL import Image
import psutil

from .adapters import REGISTRY, create_adapter, endpoint
from .core import (
    ROOT,
    fingerprint,
    finalize,
    load_json,
    resolve_image,
    sha256,
    validate_manifest,
    write_json,
)
from .gpu import resolve_concurrency
from .protocols import (
    describe,
    item_contract,
    output_diagnostics,
    validate_question_plan,
)
from .runtime import resolve_device, resolve_thread_count


def environment():
    """Capture hardware, Python, and installed-package details for a reproducible run."""
    packages = {}
    package_names = [
        'torch',
        'torchvision',
        'transformers',
        'huggingface-hub',
        'pillow',
        'psutil',
        'numpy',
        'matplotlib',
    ]
    for package_name in package_names:
        try:
            packages[package_name] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            packages[package_name] = None

    cpu = platform.processor()
    cpu_info_path = Path('/proc/cpuinfo')
    if cpu_info_path.exists():
        cpu = next(
            (
                line.split(':', 1)[1].strip()
                for line in cpu_info_path.read_text().splitlines()
                if line.startswith('model name')
            ),
            cpu,
        )

    installed_packages = dict(
        sorted(
            (distribution.metadata['Name'], distribution.version)
            for distribution in importlib.metadata.distributions()
            if distribution.metadata.get('Name')
        )
    )
    return dict(
        hostname=platform.node(),
        platform=platform.platform(),
        python=platform.python_version(),
        cpu=cpu,
        logical_cpus=psutil.cpu_count(),
        physical_cpus=psutil.cpu_count(logical=False),
        ram_bytes=psutil.virtual_memory().total,
        packages=packages,
        installed_packages=installed_packages,
    )


def validate_config(config, selected=None):
    """Validate model IDs, adapter names, revisions, and credential configuration."""
    specs = config.get('models', [])
    model_ids = {spec['id'] for spec in specs}
    if not specs or len(model_ids) != len(specs):
        raise ValueError('Config needs models with unique IDs')

    if selected:
        unknown_ids = set(selected) - model_ids
        if unknown_ids:
            raise ValueError(f'Unknown model IDs: {sorted(unknown_ids)}')
        specs = [spec for spec in specs if spec['id'] in selected]

    for spec in specs:
        model_id = spec['id']
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', model_id):
            raise ValueError('Model ID must be a filename-safe label')

        adapter = spec['adapter']
        if adapter not in REGISTRY and not adapter.startswith('python:'):
            raise ValueError(f'Unsupported adapter: {adapter}')

        credential_fields = ['token', 'api_key', 'password', 'authorization']
        if any(field in spec for field in credential_fields):
            raise ValueError(
                'Use token_env, never literal credentials in the configuration'
            )

        local_hub_adapters = {'blip', 'laya', 'd1_omni'}
        if adapter in local_hub_adapters and not re.fullmatch(
            r'[a-f0-9]{40}', spec.get('revision', '')
        ):
            raise ValueError('Pin local Hub models to a full commit SHA')

        token_env = spec.get('token_env')
        if token_env and not re.fullmatch(r'[A-Z_][A-Z0-9_]*', token_env):
            raise ValueError('token_env must name an environment variable')

        image_encoding = spec.get('image_encoding', 'data_url')
        if image_encoding not in {'data_url', 'base64'}:
            raise ValueError('image_encoding must be data_url or base64')

    return specs


def preflight(
    config,
    manifest,
    contract,
    data_root,
    selected=None,
    require_dependencies=True,
):
    """Check model configuration, dataset integrity, dependencies, endpoints, and known limits."""
    specs = validate_config(config, selected)
    document = validate_manifest(manifest, data_root, contract)
    issues = []
    current_environment = environment()

    for spec in specs:
        adapter = spec['adapter']
        choice_limit = spec.get('max_choices')
        if choice_limit:
            for domain in contract['domains'].values():
                for question_key, question in domain['questions'].items():
                    if (
                        question['type'] == 'choice'
                        and len(question['criteria']) > choice_limit
                    ):
                        issues.append(
                            f'{spec["id"]}: {question_key} exceeds {choice_limit} '
                            'choices; use the shared description_ollama_v1.json '
                            'contract for all compared models'
                        )

        local_hub_adapters = {'blip', 'laya', 'd1_omni'}
        if adapter in local_hub_adapters:
            if require_dependencies:
                required_packages = [
                    'torch',
                    'torchvision',
                    'transformers',
                    'huggingface-hub',
                ]
                for package_name in required_packages:
                    if not current_environment['packages'].get(package_name):
                        issues.append(
                            f'{spec["id"]}: missing {package_name}; install '
                            'requirements/cpu.txt or GPU environment'
                        )
            if adapter == 'laya' and not (
                ROOT / 'models/laya/laya_vision/laya/vlm.py'
            ).is_file():
                issues.append(
                    'Initialize models/laya/laya_vision with '
                    'git submodule update --init --recursive'
                )

        token_env = spec.get('token_env')
        if adapter == 'systemone_http':
            try:
                endpoint(spec)
            except ValueError as exc:
                issues.append(f'{spec["id"]}: {exc}')
            if token_env and not os.environ.get(token_env):
                issues.append(f'{spec["id"]}: set {token_env}')

        if adapter == 'vllm_openai':
            try:
                endpoint(spec)
            except ValueError as exc:
                issues.append(f'{spec["id"]}: {exc}')
            model_variable = spec.get('model_env')
            if model_variable and (
                not isinstance(model_variable, str)
                or not re.fullmatch(r'[A-Z_][A-Z0-9_]*', model_variable)
            ):
                issues.append(
                    f'{spec["id"]}: model_env must name an environment variable'
                )
            resolved_model = (
                os.environ.get(model_variable, '')
                if isinstance(model_variable, str)
                else spec.get('model')
            )
            if not isinstance(resolved_model, str) or not resolved_model:
                issues.append(f'{spec["id"]}: set the vLLM served model name')
            if token_env and not os.environ.get(token_env):
                issues.append(f'{spec["id"]}: set {token_env}')

    return specs, document, issues


def gpu_sample(device: int = 0) -> tuple[float | None, float | None]:
    """Return GPU utilization percentage and used MiB from one nvidia-smi query."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None, None
    command = [
        executable,
        f"--id={device}",
        "--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        values = [float(value.strip()) for value in result.stdout.split(",", maxsplit=1)]
    except (OSError, subprocess.SubprocessError, TypeError, ValueError):
        return None, None
    return values[0], values[1]


class Resources:
    """Sample CPU, resident memory, and GPU use during one measured operation."""

    def __init__(
        self, server_pid: int | None = None, sample_gpu: bool = True, device: int = 0
    ) -> None:
        """Initialize the process set and optional GPU sampler for one operation."""
        self.processes = [psutil.Process()]
        if server_pid is not None:
            server_process = psutil.Process(int(server_pid))
            self.processes.extend(
                [server_process, *server_process.children(recursive=True)]
            )
        self.stop = threading.Event()
        self.peak = 0
        self.samples: list[dict] = []
        self._device = device
        self._gpu_sampler = shutil.which("nvidia-smi") if sample_gpu else None
        self._last_gpu_sample = 0.0
        self._last_cpu = 0.0
        self._last_sample_at = 0.0
        self._started_at = 0.0
        self.cpu_s = 0.0
        self.cpu_pct_mean = 0.0
        self.cpu_pct_peak = 0.0
        self.gpu_util_mean = None
        self.gpu_util_peak = None
        self.gpu_mem_peak_mib = None
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def cpu(self) -> float:
        """Return accumulated CPU time for the monitored processes."""
        total_cpu_seconds = 0
        for process in self.processes:
            try:
                times = process.cpu_times()
                total_cpu_seconds += times.user + times.system
            except psutil.NoSuchProcess:
                pass
        return total_cpu_seconds

    def rss(self) -> int:
        """Return the combined resident memory of the monitored processes."""
        total_rss_bytes = 0
        for process in self.processes:
            try:
                total_rss_bytes += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total_rss_bytes

    def poll(self) -> None:
        """Sample process and GPU use until the stop signal is set."""
        while not self.stop.is_set():
            now = time.perf_counter()
            self.peak = max(self.peak, self.rss())
            cpu_total = self.cpu()
            if self._last_sample_at:
                elapsed = now - self._last_sample_at
                cpu_pct = ((cpu_total - self._last_cpu) / elapsed) * 100 if elapsed else 0
                gpu_util, gpu_mem = None, None
                if self._gpu_sampler and now - self._last_gpu_sample >= .25:
                    gpu_util, gpu_mem = gpu_sample(self._device)
                    self._last_gpu_sample = now
                self.samples.append(
                    dict(
                        ts_rel_ms=(now - self._started_at) * 1000,
                        cpu_pct_total=cpu_pct,
                        cpu_cores_equiv=cpu_pct / 100,
                        gpu_util_pct=gpu_util,
                        gpu_mem_used_mib=gpu_mem,
                    )
                )
            self._last_cpu = cpu_total
            self._last_sample_at = now
            self.stop.wait(.05)

    def _summarize(self) -> None:
        """Reduce collected samples to scalar fields for one benchmark row."""
        cpu_values = [sample["cpu_pct_total"] for sample in self.samples]
        gpu_values = [
            sample["gpu_util_pct"]
            for sample in self.samples
            if sample["gpu_util_pct"] is not None
        ]
        memory_values = [
            sample["gpu_mem_used_mib"]
            for sample in self.samples
            if sample["gpu_mem_used_mib"] is not None
        ]
        self.cpu_pct_mean = sum(cpu_values) / len(cpu_values) if cpu_values else 0
        self.cpu_pct_peak = max(cpu_values, default=0)
        self.gpu_util_mean = sum(gpu_values) / len(gpu_values) if gpu_values else None
        self.gpu_util_peak = max(gpu_values, default=None)
        self.gpu_mem_peak_mib = max(memory_values, default=None)

    def __enter__(self) -> Resources:
        """Start sampling and return the active resource object."""
        self.peak = self.rss()
        self.before = self.cpu()
        self._last_cpu = self.before
        self._started_at = time.perf_counter()
        self._last_sample_at = self._started_at
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        """Stop sampling and publish final scalar resource metrics."""
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.rss())
        self.cpu_s = max(0, self.cpu() - self.before)
        self._summarize()


def server_metadata(spec):
    """Load and verify provenance for a locally managed HTTP inference server."""
    metadata_env = spec.get('server_metadata_env')
    metadata_path = os.environ.get(metadata_env, '') if metadata_env else ''
    if not metadata_path:
        return None

    metadata = load_json(metadata_path)
    if metadata.get('revision') != spec.get('revision'):
        raise ValueError('Clef server metadata revision differs from model config')

    from urllib.parse import urlsplit

    requested_endpoint = urlsplit(endpoint(spec))
    observed_endpoint = urlsplit(metadata.get('endpoint', ''))
    is_localhost = requested_endpoint.hostname in {'localhost', '127.0.0.1', '::1'}
    endpoint_matches = (
        requested_endpoint.port == observed_endpoint.port
        and requested_endpoint.path == observed_endpoint.path
    )
    if not is_localhost or not endpoint_matches:
        raise ValueError(
            'Local server resource metadata does not match the requested endpoint'
        )

    if metadata.get('pid'):
        process = psutil.Process(int(metadata['pid']))
        # Reject stale PID metadata after PID reuse.
        if abs(process.create_time() - metadata.get('process_created_s', 0)) > .5:
            raise ValueError('Server PID metadata is stale')
    return metadata


def _validate_run_arguments(args):
    """Reject invalid repetition, thread, item-limit, image, and question-plan settings."""
    if args.repetitions < 1 or args.threads < 1:
        raise ValueError('threads and repetitions must be positive')
    if args.limit is not None and args.limit < 1:
        raise ValueError('limit must be positive')
    if args.questions_per_request not in {None, 2, 4, 8, 16}:
        raise ValueError('questions_per_request must be 2, 4, 8, or 16')
    if getattr(args, 'max_edge', 1024) < 1:
        raise ValueError('max-edge must be positive')
    image_size = getattr(args, 'image_size', None)
    if image_size is not None and (
        len(image_size) != 2 or any(dimension < 1 for dimension in image_size)
    ):
        raise ValueError('image-size dimensions must be positive')
    image_quality = getattr(args, 'image_quality', None)
    if image_quality is not None and (
        isinstance(image_quality, bool) or not 1 <= image_quality <= 95
    ):
        raise ValueError('image-quality must be between 1 and 95')
    args.concurrency = resolve_concurrency(args.concurrency)


def _items_for_run(manifest, limit):
    """Apply the optional item limit to the validated manifest."""
    return manifest['items'][:limit] if limit else manifest['items']


def _dry_run_result(specs, items, repetitions, questions_per_request=None):
    """Summarize the planned requests without loading models or sending inference."""
    return dict(
        status='validated-no-inference',
        models=[spec['id'] for spec in specs],
        events=len(items),
        requests=len(items) * len(specs) * repetitions,
        questions_per_request=questions_per_request,
        domains=sorted({item['domain'] for item in items}),
        note=(
            'No weights loaded and no HTTP inference sent. Runtime protocol '
            'support is checked by an actual smoke run.'
        ),
    )


def _enable_offline_mode(offline):
    """Set offline model-cache flags when the run requests offline operation."""
    if offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def _code_fingerprints():
    """Hash project Python files so a resumed run can detect code changes."""
    return {
        str(path.relative_to(ROOT)): sha256(path)
        for path in sorted((ROOT / 'vision_bench').rglob('*.py'))
    }


def _frozen_configuration(args, specs, contract, manifest, items):
    """Freeze model, dataset, machine, protocol, and environment inputs for a run."""
    current_environment = environment()
    machine_id = args.machine_id or current_environment['hostname']
    code = _code_fingerprints()

    local_hub_adapters = {'blip', 'laya', 'd1_omni'}
    if args.device.startswith('cuda') and any(
        spec['adapter'] in local_hub_adapters for spec in specs
    ):
        import torch

        current_environment['cuda'] = dict(
            torch_runtime=torch.version.cuda,
            tf32_matmul=True,
            tf32_cudnn=True,
            devices=[
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
        )

    external_metadata = {
        spec['id']: server_metadata(spec)
        for spec in specs
        if spec['adapter'] == 'systemone_http'
    }
    image_size = getattr(args, 'image_size', None)
    frozen = dict(
        schema_version=1,
        models=specs,
        contract=contract,
        manifest=manifest,
        item_ids=[item['id'] for item in items],
        repetitions=args.repetitions,
        questions_per_request=args.questions_per_request,
        concurrency=args.concurrency,
        threads=args.threads,
        device=args.device,
        max_edge=args.max_edge,
        image_size=list(image_size) if image_size is not None else None,
        image_quality=getattr(args, 'image_quality', None),
        offline=args.offline,
        seed=args.seed,
        machine_id=machine_id,
        environment=current_environment,
        code=code,
        resolved_http_endpoints={
            spec['id']: endpoint(spec)
            for spec in specs
            if spec['adapter'] in {'systemone_http', 'vllm_openai'}
        },
        resolved_vllm_models={
            spec['id']: os.environ.get(spec.get('model_env', ''), spec.get('model', ''))
            for spec in specs
            if spec['adapter'] == 'vllm_openai'
        },
        external_provenance={
            model_id: {
                key: value
                for key, value in metadata.items()
                if key not in {'pid', 'process_created_s'}
            }
            if metadata
            else None
            for model_id, metadata in external_metadata.items()
        },
    )
    return machine_id, current_environment, frozen


def _create_output_directory(output_path, resume, frozen, identity):
    """Create a new run directory or verify that an existing run is safe to resume."""
    output_directory = Path(output_path).resolve()
    if output_directory.exists() and not resume:
        raise ValueError('Output exists; use a new run directory or --resume')
    if resume and not (output_directory / 'frozen_config.json').exists():
        raise ValueError('Cannot resume: frozen config missing')

    output_directory.mkdir(parents=True, exist_ok=True)
    if resume:
        existing_identity = fingerprint(
            load_json(output_directory / 'frozen_config.json')
        )
        if existing_identity != identity:
            raise ValueError(
                'Resume rejected: code, data, machine, dependencies or configuration changed'
            )
    else:
        write_json(output_directory / 'frozen_config.json', frozen)
    return output_directory


def _write_run_metadata(output_directory, identity, machine_id, environment_data,
                        contract, manifest, items, specs, questions_per_request=None):
    """Write the immutable run identity, hardware snapshot, and dataset hashes."""
    dataset_fields = {
        'id',
        'domain',
        'sha256',
        'expected',
        'annotations',
        'group_id',
    }
    dataset_hash = fingerprint(
        [
            {key: value for key, value in item.items() if key in dataset_fields}
            for item in items
        ]
    )
    write_json(
        output_directory / 'run.json',
        dict(
            started_utc=datetime.now(timezone.utc).isoformat(),
            identity=identity,
            machine_id=machine_id,
            hardware=environment_data,
            contract_hash=fingerprint(contract),
            dataset_hash=dataset_hash,
            questions_per_request=questions_per_request,
            label_status=manifest.get(
                'label_status', 'exploratory_unadjudicated'
            ),
            resource_note=(
                'CPU/RSS scope is explicit per record; HTTP client resources are '
                'not server resources. Energy and monetary cost not measured.'
            ),
            simulated=any(spec['adapter'] == 'mock' for spec in specs),
        ),
    )


def _load_existing_results(output_directory):
    """Read completed request keys and error totals before resuming a run."""
    predictions_path = output_directory / 'predictions.jsonl'
    completed_requests = set()
    measured_errors = 0
    if predictions_path.exists():
        for line in predictions_path.read_text().splitlines():
            row = json.loads(line)
            request_key = row['request_key']
            if request_key in completed_requests:
                raise ValueError('Duplicate request key in existing results')
            completed_requests.add(request_key)
            measured_errors += bool(row.get('error'))
    return completed_requests, measured_errors


def _append_jsonl(output_directory, filename, row):
    """Append and flush one durable JSON record to a run artifact."""
    with (output_directory / filename).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def _initialize_torch(specs, threads, seed, device):
    """Set local Torch thread count and random seed when a Torch adapter is used."""
    local_hub_adapters = {'laya', 'blip', 'd1_omni'}
    if any(spec['adapter'] in local_hub_adapters for spec in specs):
        import torch

        torch.set_num_threads(threads)
        torch.manual_seed(seed)
        if device.startswith('cuda'):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True


def _ordered_specs(specs, block):
    """Rotate and reverse adapter order to reduce order-related measurement bias."""
    rotation = block % len(specs)
    ordered = specs[rotation:] + specs[:rotation]
    if block % 2:
        ordered = list(reversed(ordered))
    return ordered


def _prepare_image(source, max_edge, image_size=None):
    """Return an RGB image with the configured exact or proportional size."""
    image = source.convert('RGB')
    if image_size is not None:
        return image.resize(tuple(image_size), Image.Resampling.LANCZOS)
    image.thumbnail((max_edge, max_edge))
    return image


def _warm_up_adapter(
    adapter,
    spec,
    contract,
    data_root,
    items,
    max_edge,
    questions_per_request=None,
    image_size=None,
):
    """Warm each adapter once per domain and record domains whose warm-up failed."""
    warmup_errors = []
    domains = sorted({item['domain'] for item in items})
    for domain in domains:
        item = next(item for item in items if item['domain'] == domain)
        try:
            image_path = resolve_image(data_root, item['rel_path'])
            with Image.open(image_path) as source:
                image = _prepare_image(source, max_edge, image_size)
            adapter.contract = item_contract(contract, item, questions_per_request)
            adapter.predict(image, domain)
            adapter.synchronize()
        except Exception:
            warmup_errors.append(domain)
            print(
                f'Warm-up failed for {spec["id"]}/{domain}; '
                'recording all measured attempts.',
                flush=True,
            )
    return warmup_errors


def _redact_error(error, specs):
    """Remove configured secret values from an error message before persisting it."""
    for spec in specs:
        token = os.environ.get(spec.get('token_env', ''), '')
        if token:
            error = error.replace(token, '[REDACTED]')
    return error


def _adapter_context(args, spec):
    """Build adapter options, including image quality for HTTP transports."""
    context = dict(device=args.device, offline=args.offline)
    if spec['adapter'] in {'systemone_http', 'vllm_openai'}:
        context['image_quality'] = getattr(args, 'image_quality', None)
    return context


def _run_measured_request(
    adapter,
    spec,
    item,
    effective_contract,
    args,
    specs,
    block,
    resource_scope,
    server_pid,
    shared_batch=False,
):
    """Run one timed request and collect predictions, resource metrics, and diagnostics."""
    if shared_batch:
        adapter = create_adapter(spec, effective_contract, **_adapter_context(args, spec))
    adapter.contract = effective_contract
    request_key = f'{block}/{spec["id"]}/{item["id"]}'
    uses_gpu = (
        args.device.startswith('cuda')
        and spec['adapter'] in {'blip', 'laya', 'd1_omni'}
    )
    if uses_gpu:
        sys.modules['torch'].cuda.reset_peak_memory_stats(args.device)

    adapter.synchronize()
    timer_start = time.perf_counter()
    preproc_start = timer_start
    preproc_ms = 0.0
    with (nullcontext(None) if shared_batch else Resources(server_pid)) as resources:
        try:
            image_path = resolve_image(args.data_root, item['rel_path'])
            with Image.open(image_path) as source:
                image = _prepare_image(
                    source,
                    args.max_edge,
                    getattr(args, 'image_size', None),
                )
            preproc_ms = (time.perf_counter() - preproc_start) * 1000
            answers, raw = adapter.predict(image, item['domain'])
            result = finalize(effective_contract, item['domain'], answers)
            adapter.synchronize()
            error = None
        except Exception as exc:
            raw = {}
            result = finalize(effective_contract, item['domain'], {})
            error = _redact_error(f'{type(exc).__name__}: {exc}', specs)

    row = dict(
        request_key=request_key,
        model=spec['id'],
        adapter=spec['adapter'],
        block=block,
        id=item['id'],
        domain=item['domain'],
        image_sha256=item['sha256'],
        elapsed_ms=(time.perf_counter() - timer_start) * 1000,
        preproc_ms=preproc_ms,
        cpu_s=resources.cpu_s if resources else 0,
        cpu_pct_mean=resources.cpu_pct_mean if resources else 0,
        cpu_pct_peak=resources.cpu_pct_peak if resources else 0,
        gpu_util_mean=resources.gpu_util_mean if resources else None,
        gpu_util_peak=resources.gpu_util_peak if resources else None,
        gpu_mem_peak_mib=resources.gpu_mem_peak_mib if resources else None,
        resource_samples=len(resources.samples) if resources else 0,
        peak_rss_bytes=resources.peak if resources else 0,
        resource_scope=resource_scope,
        error=error,
        raw=raw,
        **result,
    )
    row['protocol_metrics'] = (
        dict(getattr(adapter, 'last_metrics', {})) if not error else {}
    )
    row['request'] = describe(spec, effective_contract, item['domain'])
    if spec['adapter'] in {'blip', 'laya', 'd1_omni'}:
        row['output_diagnostics'] = output_diagnostics(
            spec, effective_contract, item['domain'], raw
        )
    if uses_gpu:
        row['gpu_peak_allocated_bytes'] = (
            sys.modules['torch'].cuda.max_memory_allocated(args.device)
        )
    if item.get('expected') is not None:
        row.update(
            expected=item['expected'],
            exploratory_exact=(
                not error and result['predicted'] == item['expected']
            ),
        )
    if shared_batch:
        adapter.close()
    return request_key, row, error


def _run_model_block(
    output_directory,
    args,
    specs,
    contract,
    items,
    block,
    ordered_specs,
    completed_requests,
    measured_errors,
    total_requests,
):
    """Load one adapter, warm it up, run its pending items, and persist progress."""
    for spec in ordered_specs:
        pending_items = [
            item
            for item in items
            if f'{block}/{spec["id"]}/{item["id"]}' not in completed_requests
        ]
        if not pending_items:
            continue

        metadata = (
            server_metadata(spec) if spec['adapter'] == 'systemone_http' else None
        )
        server_pid = metadata.get('pid') if metadata else None
        if server_pid:
            resource_scope = 'client_plus_local_server'
        elif spec['adapter'] == 'systemone_http':
            resource_scope = 'client_only'
        else:
            resource_scope = 'in_process_model'

        write_json(
            output_directory / 'status.json',
            dict(
                status='running',
                phase='warmup',
                model=spec['id'],
                completed=len(completed_requests),
                planned=total_requests,
                errors=measured_errors,
            ),
        )
        load_start = time.perf_counter()
        adapter = create_adapter(
            spec,
            contract,
            **_adapter_context(args, spec),
        )
        try:
            adapter.synchronize()
            load_seconds = time.perf_counter() - load_start
            warmup_start = time.perf_counter()
            warmup_errors = _warm_up_adapter(
                adapter,
                spec,
                contract,
                args.data_root,
                items,
                args.max_edge,
                args.questions_per_request,
                getattr(args, 'image_size', None),
            )
            _append_jsonl(
                output_directory,
                'loads.jsonl',
                dict(
                    model=spec['id'],
                    block=block,
                    load_or_client_init_s=load_seconds,
                    warmup_s=time.perf_counter() - warmup_start,
                    warmup_failed_domains=warmup_errors,
                    server_metadata=metadata,
                    resource_scope=resource_scope,
                ),
            )

            random.Random(args.seed + block).shuffle(pending_items)
            concurrency = (
                args.concurrency
                if spec['adapter'] in {'systemone_http', 'vllm_openai'}
                else 1
            )
            batches = (
                [
                    pending_items[index:index + concurrency]
                    for index in range(0, len(pending_items), concurrency)
                ]
                if concurrency > 1
                else [[item] for item in pending_items]
            )
            for batch_number, batch in enumerate(batches):
                if concurrency > 1:
                    print(
                        f'Batch {batch_number + 1}/{len(batches)} '
                        f'{spec["id"]}: {len(batch)} imagens concorrentes',
                        flush=True,
                    )
                batch_started = time.perf_counter()
                batch_resource = Resources() if concurrency > 1 else nullcontext()
                with batch_resource as resources:
                    if concurrency > 1:
                        with ThreadPoolExecutor(max_workers=concurrency) as executor:
                            futures = [
                                executor.submit(
                                    _run_measured_request,
                                    adapter,
                                    spec,
                                    item,
                                    item_contract(contract, item, args.questions_per_request),
                                    args,
                                    specs,
                                    block,
                                    'client_batch_shared',
                                    None,
                                    True,
                                )
                                for item in batch
                            ]
                            measured = [
                                future.result()
                                for future in as_completed(futures)
                            ]
                    else:
                        item = batch[0]
                        measured = [
                            _run_measured_request(
                                adapter,
                                spec,
                                item,
                                item_contract(contract, item, args.questions_per_request),
                                args,
                                specs,
                                block,
                                resource_scope,
                                server_pid,
                            )
                        ]
                batch_elapsed_ms = (time.perf_counter() - batch_started) * 1000
                batch_items = {item['id']: item for item in batch}
                for request_key, row, error in measured:
                    if concurrency > 1:
                        row.update(
                            cpu_s=resources.cpu_s,
                            cpu_pct_mean=resources.cpu_pct_mean,
                            cpu_pct_peak=resources.cpu_pct_peak,
                            gpu_util_mean=resources.gpu_util_mean,
                            gpu_util_peak=resources.gpu_util_peak,
                            gpu_mem_peak_mib=resources.gpu_mem_peak_mib,
                            resource_samples=len(resources.samples),
                            peak_rss_bytes=resources.peak,
                            resource_scope='client_batch_shared',
                            batch_id=f'{block}/{spec["id"]}/{batch_number}',
                            batch_size=len(batch),
                            batch_elapsed_ms=batch_elapsed_ms,
                        )
                    _append_jsonl(output_directory, 'predictions.jsonl', row)
                    completed_requests.add(request_key)
                    measured_errors += bool(error)
                    write_json(
                        output_directory / 'status.json',
                        dict(
                            status='running',
                            phase='predict',
                            model=spec['id'],
                            current_filename=batch_items[row['id']].get(
                                'filename', row['id']
                            ),
                            completed=len(completed_requests),
                            planned=total_requests,
                            errors=measured_errors,
                        ),
                    )
                    error_text = f' ERROR: {error}' if error else ''
                    print(
                        f'{len(completed_requests)}/{total_requests} '
                        f'{spec["id"]} {row["id"]}{error_text}',
                        flush=True,
                    )
        finally:
            adapter.close()
            del adapter
            gc.collect()
            if 'torch' in sys.modules and args.device.startswith('cuda'):
                sys.modules['torch'].cuda.empty_cache()
    return measured_errors


def run(args):
    """Execute or resume a serial benchmark and persist its frozen inputs and results."""
    contract = load_json(args.contract)
    config = load_json(args.config)
    specs, manifest, issues = preflight(
        config, args.manifest, contract, args.data_root, args.models
    )
    if issues:
        raise ValueError('\n'.join(issues))

    local_torch_adapters = {'blip', 'laya', 'd1_omni'}
    has_local_torch_models = any(
        spec['adapter'] in local_torch_adapters for spec in specs
    )
    args.device = resolve_device(args.device, has_local_torch_models)
    args.threads = resolve_thread_count(args.threads)
    if args.concurrency > 1 and any(
        spec['adapter'] not in {'systemone_http', 'vllm_openai'}
        for spec in specs
    ):
        raise ValueError(
            '--concurrency greater than 1 requires only HTTP models '
            '(systemone_http or vllm_openai)'
        )
    print(
        f"Runtime selecionado: dispositivo={args.device}, "
        f"threads PyTorch={args.threads}"
    )

    _validate_run_arguments(args)
    items = _items_for_run(manifest, args.limit)
    for domain in {item['domain'] for item in items}:
        validate_question_plan(contract, args.questions_per_request, domain)
    if args.dry_run:
        return _dry_run_result(
            specs, items, args.repetitions, args.questions_per_request
        )

    _enable_offline_mode(args.offline)
    machine_id, current_environment, frozen = _frozen_configuration(
        args, specs, contract, manifest, items
    )
    identity = fingerprint(frozen)
    output_directory = _create_output_directory(
        args.output, args.resume, frozen, identity
    )
    if not args.resume:
        _write_run_metadata(
            output_directory,
            identity,
            machine_id,
            current_environment,
            contract,
            manifest,
            items,
            specs,
            args.questions_per_request,
        )

    completed_requests, measured_errors = _load_existing_results(output_directory)
    _initialize_torch(specs, args.threads, args.seed, args.device)
    total_requests = len(items) * len(specs) * args.repetitions

    for block in range(args.repetitions):
        measured_errors = _run_model_block(
            output_directory,
            args,
            specs,
            contract,
            items,
            block,
            _ordered_specs(specs, block),
            completed_requests,
            measured_errors,
            total_requests,
        )

    write_json(
        output_directory / 'status.json',
        dict(
            status='complete',
            completed=len(completed_requests),
            planned=total_requests,
            finished_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    return dict(
        status='complete',
        output=str(output_directory),
        completed=len(completed_requests),
    )
