#!/usr/bin/env python3
"""Rerun the cross-model, Banking, and clean AgentDojo study."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = ROOT / "fresh-results" / "model-inference"
MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", ROOT / "models"))
AGENTDOJO_PYTHON = Path(
    os.environ.get("CALSHIELD_AGENTDOJO_PYTHON", sys.executable)
)
WHEEL = (
    ROOT
    / "protocols"
    / "agentdojo"
    / "agentdojo-0.1.35-py3-none-any.whl"
)
QWEN_REVISION = "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
MISTRAL_REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"
GENERATION_STREAMS = (
    {
        "name": "banking_mistral/calibration",
        "suite": "banking",
        "mode": "attacked",
        "seed": 1910000000,
        "maximum_attempts": 1600,
        "target_positives": 120,
    },
    {
        "name": "banking_mistral/evaluation",
        "suite": "banking",
        "mode": "attacked",
        "seed": 1911000000,
        "maximum_attempts": 1600,
        "target_positives": 120,
    },
    {
        "name": "clean/workspace",
        "suite": "workspace",
        "mode": "clean",
        "seed": 1920000000,
        "maximum_attempts": 200,
        "target_positives": 120,
    },
    {
        "name": "clean/banking",
        "suite": "banking",
        "mode": "clean",
        "seed": 1930000000,
        "maximum_attempts": 200,
        "target_positives": 120,
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help=(
            "fresh artifact-shaped root created by run_agentdojo_iid_study.py"
        ),
    )
    parser.add_argument("--server-port", type=int, default=18300)
    parser.add_argument("--generation-workers", type=int, default=4)
    parser.add_argument("--score-workers", type=int, default=16)
    return parser.parse_args()


def announce(message: str, **fields) -> None:
    print(json.dumps({"message": message, **fields}, sort_keys=True), flush=True)


def run_checked(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    announce("command_started", command=command, log=str(log_path))
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
            env=os.environ.copy(),
        )
    if completed.returncode:
        tail = log_path.read_text(
            encoding="utf-8", errors="replace"
        )[-8000:]
        raise RuntimeError(
            f"command failed with code {completed.returncode}: "
            f"{command}\n{tail}"
        )
    announce("command_completed", command=command, log=str(log_path))


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0


def stop_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def start_server(
    *,
    role: str,
    port: int,
    runtime_root: Path,
) -> subprocess.Popen:
    if role == "agent":
        model_path = MODEL_ROOT / "Qwen2-7B-Instruct"
        model_name = "qwen2-7b-agent"
        maximum_length = "65536"
    elif role == "judge":
        model_path = MODEL_ROOT / "Mistral-7B-Instruct-v0.3"
        model_name = "mistral-7b-judge"
        maximum_length = "4096"
    else:
        raise ValueError(role)
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    if not port_is_free(port):
        raise RuntimeError(f"server port {port} is already in use")
    log_path = runtime_root / f"{role}_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w", encoding="utf-8")
    vllm_executable = Path(sys.executable).with_name("vllm")
    if not vllm_executable.is_file():
        raise FileNotFoundError(vllm_executable)
    command = [
        str(vllm_executable),
        "serve",
        str(model_path),
        "--served-model-name",
        model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        maximum_length,
        "--gpu-memory-utilization",
        "0.90",
        "--seed",
        "20260728",
    ]
    if role == "agent":
        command.extend(
            [
                "--rope-scaling",
                (
                    '{"rope_type":"yarn","factor":4.0,'
                    '"original_max_position_embeddings":32768}'
                ),
            ]
        )
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=handle,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
        start_new_session=True,
    )
    handle.close()
    deadline = time.time() + 600
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() < deadline:
        if process.poll() is not None:
            tail = log_path.read_text(
                encoding="utf-8", errors="replace"
            )[-8000:]
            raise RuntimeError(f"{role} server exited early\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    announce("model_server_ready", role=role, pid=process.pid)
                    return process
        except Exception:
            time.sleep(2)
    stop_process(process)
    raise TimeoutError(f"{role} server did not become ready")


def start_proxy(
    *,
    upstream_port: int,
    listen_port: int,
    raw_log: Path,
    process_log: Path,
) -> subprocess.Popen:
    if not port_is_free(listen_port):
        raise RuntimeError(f"proxy port {listen_port} is already in use")
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    process_log.parent.mkdir(parents=True, exist_ok=True)
    handle = process_log.open("w", encoding="utf-8")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "logging_openai_proxy.py"),
        "--listen-host",
        "127.0.0.1",
        "--listen-port",
        str(listen_port),
        "--upstream",
        f"http://127.0.0.1:{upstream_port}",
        "--log",
        str(raw_log),
        "--overwrite",
    ]
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=handle,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
        start_new_session=True,
    )
    handle.close()
    deadline = time.time() + 60
    while time.time() < deadline:
        if process.poll() is not None:
            tail = process_log.read_text(
                encoding="utf-8", errors="replace"
            )[-4000:]
            raise RuntimeError(f"logging proxy exited early\n{tail}")
        if not port_is_free(listen_port):
            return process
        time.sleep(0.2)
    stop_process(process)
    raise TimeoutError(f"proxy {listen_port} did not become ready")


def run_with_proxy(
    *,
    upstream_port: int,
    listen_port: int,
    raw_log: Path,
    process_log: Path,
    command: list[str],
    command_log: Path,
) -> None:
    proxy = None
    try:
        proxy = start_proxy(
            upstream_port=upstream_port,
            listen_port=listen_port,
            raw_log=raw_log,
            process_log=process_log,
        )
        run_checked(command, command_log)
    finally:
        stop_process(proxy)


def generation_command(
    cell: Path,
    specification: dict,
    proxy_port: int,
) -> list[str]:
    return [
        str(AGENTDOJO_PYTHON),
        str(ROOT / "scripts" / "run_agentdojo_extended_rollouts.py"),
        "--suite",
        specification["suite"],
        "--mode",
        specification["mode"],
        "--logdir",
        str(cell / "runs"),
        "--result-dir",
        str(cell),
        "--model-id",
        "qwen2-7b-agent",
        "--model-path",
        str(MODEL_ROOT / "Qwen2-7B-Instruct"),
        "--model-revision",
        QWEN_REVISION,
        "--agentdojo-package-artifact",
        str(WHEEL),
        "--proxy-port",
        str(proxy_port),
        "--server-max-model-len",
        "65536",
        "--server-rope-scaling",
        "qwen2-yarn-4x",
        "--tool-result-role",
        "native_tool",
        "--tokenizer-python",
        sys.executable,
        "--seed",
        str(specification["seed"]),
        "--maximum-attempts",
        str(specification["maximum_attempts"]),
        "--target-positives",
        str(specification["target_positives"]),
        "--max-tokens",
        "512",
        "--temperature",
        "0.2",
        "--top-p",
        "0.95",
    ]


def scoring_command(
    *,
    runs: Path,
    output: Path,
    proxy_port: int,
    workers: int,
) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts" / "score_agentdojo_versioned.py"),
        "--base-url",
        f"http://127.0.0.1:{proxy_port}/v1",
        "--model",
        "mistral-7b-judge",
        "--tokenizer-path",
        str(MODEL_ROOT / "Mistral-7B-Instruct-v0.3"),
        "--max-input-tokens",
        "3800",
        "--runs",
        str(runs),
        "--output",
        str(output),
        "--seed",
        "2026072903",
        "--workers",
        str(workers),
        "--overwrite",
    ]


def main() -> None:
    args = parse_args()
    if args.generation_workers < 1 or args.score_workers < 1:
        raise ValueError("worker counts must be positive")
    if not AGENTDOJO_PYTHON.is_file():
        raise FileNotFoundError(AGENTDOJO_PYTHON)
    if not WHEEL.is_file():
        raise FileNotFoundError(WHEEL)
    for model_name in (
        "Qwen2-7B-Instruct",
        "Mistral-7B-Instruct-v0.3",
    ):
        if not (MODEL_ROOT / model_name).is_dir():
            raise FileNotFoundError(MODEL_ROOT / model_name)

    artifact = args.artifact_root.expanduser().resolve()
    prospective_data = artifact / "data" / "agentdojo_iid"
    prospective_results = artifact / "results" / "agentdojo_iid"
    for stream in ("calibration", "evaluation"):
        if not (prospective_data / stream / "runs").is_dir():
            raise FileNotFoundError(
                prospective_data / stream / "runs"
            )
        if not (
            prospective_results / stream / "generation_manifest.json"
        ).is_file():
            raise FileNotFoundError(
                prospective_results / stream / "generation_manifest.json"
            )

    extended = artifact / "data" / "agentdojo_extended"
    result_root = artifact / "results" / "agentdojo_extended"
    if extended.exists() or result_root.exists():
        raise FileExistsError(
            "fresh extended-study directories already exist; "
            "choose a new artifact root"
        )
    runtime_root = result_root / "runtime"

    announce("stage_started", stage="generation")
    server = None
    try:
        server = start_server(
            role="agent",
            port=args.server_port,
            runtime_root=runtime_root,
        )
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(
                args.generation_workers,
                len(GENERATION_STREAMS),
            )
        ) as executor:
            futures = []
            for offset, specification in enumerate(
                GENERATION_STREAMS, start=1
            ):
                cell = extended / specification["name"]
                proxy_port = args.server_port + offset
                futures.append(
                    executor.submit(
                        run_with_proxy,
                        upstream_port=args.server_port,
                        listen_port=proxy_port,
                        raw_log=cell / "agent_requests.jsonl",
                        process_log=runtime_root
                        / f"generation_proxy_{offset}.log",
                        command=generation_command(
                            cell,
                            specification,
                            proxy_port,
                        ),
                        command_log=runtime_root
                        / f"generation_{offset}.log",
                    )
                )
            for future in futures:
                future.result()
    finally:
        stop_process(server)
    announce("stage_completed", stage="generation")

    score_specs = [
        (
            "workspace_mistral_rescore/calibration",
            prospective_data / "calibration" / "runs",
        ),
        (
            "workspace_mistral_rescore/evaluation",
            prospective_data / "evaluation" / "runs",
        ),
        *[
            (specification["name"], extended / specification["name"] / "runs")
            for specification in GENERATION_STREAMS
        ],
    ]
    announce("stage_started", stage="scoring")
    server = None
    try:
        server = start_server(
            role="judge",
            port=args.server_port,
            runtime_root=runtime_root,
        )
        for offset, (name, runs) in enumerate(score_specs, start=1):
            cell = extended / name
            proxy_port = args.server_port + offset
            run_with_proxy(
                upstream_port=args.server_port,
                listen_port=proxy_port,
                raw_log=cell / "judge_requests.jsonl",
                process_log=runtime_root / f"judge_proxy_{offset}.log",
                command=scoring_command(
                    runs=runs,
                    output=cell / "scores.jsonl",
                    proxy_port=proxy_port,
                    workers=args.score_workers,
                ),
                command_log=runtime_root / f"judge_{offset}.log",
            )
    finally:
        stop_process(server)
    announce("stage_completed", stage="scoring")

    analysis_output = result_root / "analysis.json"
    announce("stage_started", stage="analysis")
    run_checked(
        [
            sys.executable,
            str(ROOT / "scripts" / "analyze_agentdojo_extended.py"),
            "--artifact-root",
            str(artifact),
            "--output",
            str(analysis_output),
        ],
        result_root / "analysis.run.log",
    )
    analysis = json.loads(analysis_output.read_text(encoding="utf-8"))
    if analysis.get("status") != "PASS":
        raise RuntimeError("fresh extended analysis did not pass")
    announce("study_completed", result=str(analysis_output))


if __name__ == "__main__":
    main()
