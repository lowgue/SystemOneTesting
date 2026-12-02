"""Run unit tests and batch GPU benchmarks for every configured vLLM model."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
sys.path.insert(0, str(ROOT))

from vision_bench.infrastructure.env import load_dotenv  # noqa: E402
from vision_bench.infrastructure.gpu import resolve_concurrency  # noqa: E402
from vision_bench.infrastructure.process import (  # noqa: E402
    check_gpu_availability,
    find_free_port,
    load_vllm_manifest,
    metrics_url_from_endpoint,
    start_gpu_monitor,
    start_vllm_server,
    stop_gpu_monitor,
    stop_process_tree,
    write_model_config,
)
from vision_bench.infrastructure.storage import load_json  # noqa: E402
from vision_bench.presentation.cli import parse_image_size  # noqa: E402


def run(command: list[str]) -> None:
    """Run a command from the repository root and stop when it fails."""
    subprocess.run(command, cwd=ROOT, check=True)


def resolve_contract_path(args: argparse.Namespace, entry: dict) -> Path:
    """Return the contract that declares the requested question plan."""
    if getattr(args, "questions_per_request", None) in {2, 4, 8, 16}:
        return (
            ROOT
            / "benchmarks"
            / "contracts"
            / "description_ollama_complexity_v1.json"
        )
    return ROOT / "benchmarks" / "contracts" / entry["contract"]


def _append_runner_overrides(
    command: list[str], args: argparse.Namespace
) -> None:
    """Forward optional image-preprocessing and question-plan flags to vision_bench."""
    max_edge = getattr(args, "max_edge", None)
    if max_edge is not None:
        command.extend(["--max-edge", str(max_edge)])
    image_size = getattr(args, "image_size", None)
    if image_size is not None:
        command.extend(["--image-size", f"{image_size[0]}x{image_size[1]}"])
    image_quality = getattr(args, "image_quality", None)
    if image_quality is not None:
        command.extend(["--image-quality", str(image_quality)])
    question_plan = getattr(args, "questions_per_request", None)
    if question_plan is not None:
        command.extend(["--questions-per-request", str(question_plan)])


def benchmark_model(
    args: argparse.Namespace,
    entry: dict,
    manifest: dict,
    concurrency: int,
    run_root: Path,
    external: bool = False,
) -> Path:
    """Benchmark one model, using a warmed external server when requested."""
    config_path = run_root / "configs" / f"{entry['id']}.json"
    write_model_config(config_path, entry)
    log_path = run_root / f"{entry['id']}-vllm.log"
    with log_path.open("w", encoding="utf-8") as log_stream:
        if external:
            print(
                f"Reutilizando servidor vLLM externo: {os.environ.get(entry['url_env'], '')}",
                file=log_stream,
                flush=True,
            )
            server = None
        else:
            port = find_free_port()
            os.environ[entry["url_env"]] = (
                f"http://127.0.0.1:{port}/v1/{entry['route']}"
            )
            server = start_vllm_server(
                args.vllm_executable, entry, manifest, concurrency, port, log_stream
            )
        monitor = None
        try:
            monitor = start_gpu_monitor(run_root / f"{entry['id']}-gpu.csv")
            output = run_root / entry["id"]
            runner_command = [
                str(PYTHON),
                "-m",
                "vision_bench",
                "run",
                "--config",
                str(config_path),
                "--contract",
                str(resolve_contract_path(args, entry)),
                "--models",
                entry["id"],
                "--device",
                "cpu",
                "--threads",
                "auto",
                "--repetitions",
                str(args.repetitions),
                "--concurrency",
                str(concurrency),
                "--output",
                str(output),
            ]
            _append_runner_overrides(runner_command, args)
            run(runner_command)
            status = load_json(output / "status.json")
            if status.get("status") != "complete":
                raise RuntimeError(f"Execução incompleta: {output}")
            return output
        finally:
            stop_gpu_monitor(monitor)
            if server is not None:
                stop_process_tree(server)


def _ensure_venv(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate or create ``.venv`` and install requested test/model packages."""
    venv_usable = PYTHON.is_file()
    if venv_usable:
        try:
            subprocess.run(
                [str(PYTHON), "-c", "import encodings"],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.CalledProcessError):
            venv_usable = False

    if args.no_install and not venv_usable:
        parser.error(
            "O ambiente .venv está ausente ou quebrado; remova .venv e rode "
            "novamente sem --no-install para recriá-lo."
        )
    if not venv_usable:
        shutil.rmtree(VENV, ignore_errors=True)
        venv.EnvBuilder(with_pip=True).create(VENV)
    if args.no_install:
        return

    if args.gpu and args.include_local_benchmarks:
        run(["git", "submodule", "update", "--init", "--recursive"])
        run(
            [
                str(PYTHON),
                "-m",
                "pip",
                "install",
                "torch",
                "torchvision",
                "--index-url",
                args.torch_index_url,
            ]
        )
        run(
            [
                str(PYTHON),
                "-m",
                "pip",
                "install",
                "-r",
                str(ROOT / "requirements" / "test.txt"),
                "-r",
                str(ROOT / "requirements" / "models.txt"),
                "-e",
                str(ROOT),
                "-e",
                str(ROOT / "models" / "laya" / "laya_vision"),
            ]
        )
    else:
        run(
            [
                str(PYTHON),
                "-m",
                "pip",
                "install",
                "-r",
                str(ROOT / "requirements" / "test.txt"),
                "-e",
                str(ROOT),
            ]
        )


def _verify_cuda(args: argparse.Namespace, external: bool) -> None:
    """Confirm CUDA visibility before launching GPU benchmarks."""
    if args.gpu and args.include_local_benchmarks:
        target_python = str(PYTHON)
    elif args.gpu and not args.skip_benchmark and not external:
        target_python = str(args.vllm_executable.parent / "python")
    else:
        return
    run(
        [
            target_python,
            "-c",
            "import torch; assert torch.cuda.is_available(), "
            "'PyTorch não encontrou CUDA; confira driver e instalação.'; "
            "print('GPU:', torch.cuda.get_device_name(0), "
            "'CUDA runtime:', torch.version.cuda)",
        ]
    )


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for test and GPU benchmark orchestration."""
    default_vllm_dir = os.environ.get("VLLM_ENV")
    default_vllm = (
        Path(default_vllm_dir) / "bin" / "vllm"
        if default_vllm_dir
        else Path.home() / "venvs" / "systemone-vllm" / "bin" / "vllm"
    )
    parser = argparse.ArgumentParser(
        description="Prepara o ambiente, executa os testes e gera gráficos de benchmark."
    )
    parser.add_argument("--no-install", action="store_true", help="Usa .venv existente sem instalar pacotes.")
    parser.add_argument("--gpu", action="store_true", help="Roda os modelos do manifesto vLLM em batch.")
    parser.add_argument("--include-local-benchmarks", action="store_true", help="Inclui BLIP, Laya e D1 em processo.")
    parser.add_argument("--questions-per-request", type=int, choices=(2, 4, 8, 16), help="Plano de perguntas por request.")
    parser.add_argument("--torch-index-url", default="https://download.pytorch.org/whl/cu130")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--max-edge", type=int, default=1024)
    parser.add_argument("--image-size", type=parse_image_size, help="Tamanho exato WxH (ex.: 100x100).")
    parser.add_argument("--image-quality", type=int, help="Qualidade JPEG 1..95 para imagens HTTP.")
    parser.add_argument("--concurrency", default="auto")
    parser.add_argument("--max-concurrency", type=int, default=64)
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--vllm-models-config", type=Path, default=ROOT / "benchmarks" / "configs" / "vllm-models.json")
    parser.add_argument("--vllm-executable", type=Path, default=default_vllm)
    parser.add_argument("--external-model", help="ID do manifesto servido por um vLLM externo aquecido.")
    parser.add_argument("--external-url", help="URL do servidor externo; preenche url_env do modelo.")
    parser.add_argument("--skip-benchmark", action="store_true", help="Roda só a suíte unitária.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Install dependencies, run tests, and batch benchmark every selected model."""
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.repetitions < 1:
        parser.error("--repetitions precisa ser positivo.")
    if args.max_edge < 1:
        parser.error("--max-edge precisa ser positivo.")
    if args.image_quality is not None and not 1 <= args.image_quality <= 95:
        parser.error("--image-quality precisa estar entre 1 e 95.")
    if args.max_concurrency < 1:
        parser.error("--max-concurrency precisa ser positivo.")
    if args.external_model and args.models:
        parser.error("--external-model não pode ser combinado com --models.")
    if sys.version_info < (3, 12):
        parser.error("Python 3.12 ou superior é necessário.")

    manifest = load_vllm_manifest(args.vllm_models_config)
    known_models = {entry["id"] for entry in manifest["models"]}
    selected = set(args.models or [])
    unknown_models = selected - known_models
    if unknown_models:
        parser.error(
            f"Modelos desconhecidos: {', '.join(sorted(unknown_models))}. "
            f"Disponíveis: {', '.join(sorted(known_models))}"
        )

    external = bool(args.external_model)
    metrics_url = None
    if external:
        if args.external_model not in known_models:
            parser.error(
                f"Modelo externo desconhecido: {args.external_model}. "
                f"Disponíveis: {', '.join(sorted(known_models))}"
            )
        selected = {args.external_model}
        external_entry = next(
            entry for entry in manifest["models"] if entry["id"] == args.external_model
        )
        if args.external_url:
            os.environ[external_entry["url_env"]] = args.external_url
        endpoint_url = os.environ.get(external_entry["url_env"], "")
        if not endpoint_url:
            parser.error(
                f"Defina {external_entry['url_env']} ou use --external-url para o servidor externo."
            )
        metrics_url = metrics_url_from_endpoint(endpoint_url)
    elif args.gpu and not args.skip_benchmark:
        check_gpu_availability(args.allow_busy_gpu)

    try:
        concurrency = resolve_concurrency(
            args.concurrency,
            args.max_concurrency,
            metrics_url=metrics_url,
            server_max_num_seqs=manifest.get("max_num_seqs"),
        )
    except ValueError as error:
        parser.error(str(error))

    if (
        args.gpu
        and not args.skip_benchmark
        and not external
        and not args.vllm_executable.is_file()
    ):
        parser.error(
            f"vLLM não encontrado em {args.vllm_executable}; "
            "instale-o no ambiente dedicado ou informe --vllm-executable."
        )

    _ensure_venv(args, parser)
    _verify_cuda(args, external)
    run([str(PYTHON), "-m", "unittest", "discover", "-s", "tests", "-v"])

    if not args.gpu or args.skip_benchmark:
        run([str(PYTHON), str(ROOT / "scripts" / "report_runs.py")])
        return 0

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_root = ROOT / ".artifacts" / "runs" / f"gpu-{timestamp}"
    run_root.mkdir(parents=True, exist_ok=True)
    print(
        f"Batch automático: {concurrency} imagens simultâneas "
        f"(limite configurado: {args.max_concurrency}; "
        f"servidor: {'externo aquecido' if external else 'gerenciado'}).",
        flush=True,
    )
    completed_runs: list[Path] = []
    if args.include_local_benchmarks:
        local_output = run_root / "local-models"
        try:
            local_command = [
                str(PYTHON),
                "-m",
                "vision_bench",
                "run",
                "--config",
                str(ROOT / "benchmarks" / "configs" / "local.json"),
                "--contract",
                str(resolve_contract_path(args, {"contract": "description_ollama_v1.json"})),
                "--models",
                "blip-vqa",
                "laya-vision-head512",
                "d1-omni-600M",
                "--device",
                "auto",
                "--threads",
                "auto",
                "--repetitions",
                str(args.repetitions),
                "--output",
                str(local_output),
            ]
            _append_runner_overrides(local_command, args)
            run(local_command)
            completed_runs.append(local_output)
        except subprocess.CalledProcessError as error:
            print(f"Baseline local falhou: {error}", file=sys.stderr)

    for entry in manifest["models"]:
        if selected and entry["id"] not in selected:
            continue
        print(
            f"{'Reutilizando vLLM externo' if external else 'Iniciando vLLM'} "
            f"para {entry['id']}...",
            flush=True,
        )
        try:
            completed_runs.append(
                benchmark_model(args, entry, manifest, concurrency, run_root, external)
            )
        except (
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
            TimeoutError,
            ValueError,
            KeyError,
        ) as error:
            print(
                f"Benchmark {entry['id']} falhou: {error}; "
                f"detalhes em {run_root / (entry['id'] + '-vllm.log')}",
                file=sys.stderr,
            )

    if completed_runs:
        run(
            [
                str(PYTHON),
                str(ROOT / "scripts" / "report_runs.py"),
                *(str(path) for path in completed_runs),
            ]
        )
    else:
        print("Nenhuma execução GPU terminou; não há gráficos para gerar.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
