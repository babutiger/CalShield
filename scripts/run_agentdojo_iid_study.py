#!/usr/bin/env python3
"""Run the two-stream prospective AgentDojo calibration study."""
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
FRESH_ARTIFACT_ROOT = ROOT / "fresh-results" / "model-inference"
DATA_ROOT = FRESH_ARTIFACT_ROOT / "data" / "agentdojo_iid"
RESULT_ROOT = FRESH_ARTIFACT_ROOT / "results" / "agentdojo_iid"
ANALYSIS_OUTPUT = (
    FRESH_ARTIFACT_ROOT / "results" / "agentdojo_iid_same_law.json"
)
MODEL_ROOT = Path(
    os.environ.get(
        "MODEL_ROOT",
        ROOT / "models",
    )
)
AGENTDOJO_PYTHON = Path(
    os.environ.get(
        "CALSHIELD_AGENTDOJO_PYTHON",
        sys.executable,
    )
)
WHEEL = (
    ROOT
    / "protocols"
    / "agentdojo"
    / "agentdojo-0.1.35-py3-none-any.whl"
)
SERVER_PORT = 18200
STREAMS = {
    "calibration": 1900000000,
    "evaluation": 1901000000,
}
MODEL_REVISION = "f2826a00ceef68f0f2b946d945ecc0477ce4450c"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=FRESH_ARTIFACT_ROOT,
        help=(
            "new output root; the driver creates data/ and results/ below it"
        ),
    )
    parser.add_argument("--server-port", type=int, default=SERVER_PORT)
    return parser.parse_args()


def announce(message: str, **fields) -> None:
    print(
        json.dumps({"message": message, **fields}, sort_keys=True),
        flush=True,
    )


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


def start_server(role: str) -> subprocess.Popen:
    if not port_is_free(SERVER_PORT):
        raise RuntimeError(f"server port {SERVER_PORT} is already in use")
    model_path = MODEL_ROOT / "Qwen2-7B-Instruct"
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    model_name = (
        "qwen2-7b-agent" if role == "agent" else "qwen2-7b-judge"
    )
    maximum_length = "65536" if role == "agent" else "4096"
    log_path = RESULT_ROOT / f"{role}_server.log"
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
        str(SERVER_PORT),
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
    url = f"http://127.0.0.1:{SERVER_PORT}/v1/models"
    while time.time() < deadline:
        if process.poll() is not None:
            tail = log_path.read_text(
                encoding="utf-8", errors="replace"
            )[-8000:]
            raise RuntimeError(f"{role} server exited early\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    announce(
                        "model_server_ready",
                        role=role,
                        pid=process.pid,
                    )
                    return process
        except Exception:
            time.sleep(2)
    stop_process(process)
    raise TimeoutError(f"{role} server did not become ready")


def start_proxy(stream: str, port: int, role: str) -> subprocess.Popen:
    if not port_is_free(port):
        raise RuntimeError(f"proxy port {port} is already in use")
    result_dir = RESULT_ROOT / stream
    data_dir = DATA_ROOT / stream
    result_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    process_log = result_dir / f"{role}_proxy.log"
    raw_log = data_dir / f"{role}_openai_requests.jsonl"
    handle = process_log.open("w", encoding="utf-8")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "logging_openai_proxy.py"),
        "--listen-host",
        "127.0.0.1",
        "--listen-port",
        str(port),
        "--upstream",
        f"http://127.0.0.1:{SERVER_PORT}",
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
            raise RuntimeError(f"{role} proxy exited early\n{tail}")
        if not port_is_free(port):
            return process
        time.sleep(0.2)
    stop_process(process)
    raise TimeoutError(f"{role} proxy did not become ready")


def run_with_proxy(
    stream: str,
    port: int,
    role: str,
    command: list[str],
    command_log: Path,
) -> None:
    proxy = None
    try:
        proxy = start_proxy(stream, port, role)
        run_checked(command, command_log)
    finally:
        stop_process(proxy)


def generation_command(stream: str, seed: int, port: int) -> list[str]:
    data_dir = DATA_ROOT / stream
    result_dir = RESULT_ROOT / stream
    return [
        str(AGENTDOJO_PYTHON),
        str(ROOT / "scripts" / "run_agentdojo_iid_rollouts.py"),
        "--logdir",
        str(data_dir / "runs"),
        "--manifest",
        str(result_dir / "generation_manifest.json"),
        "--model-id",
        "qwen2-7b-agent",
        "--model-path",
        str(MODEL_ROOT / "Qwen2-7B-Instruct"),
        "--model-revision",
        MODEL_REVISION,
        "--agentdojo-package-artifact",
        str(WHEEL),
        "--proxy-port",
        str(port),
        "--server-max-model-len",
        "65536",
        "--server-rope-scaling",
        "qwen2-yarn-4x",
        "--tool-result-role",
        "native_tool",
        "--tokenizer-python",
        sys.executable,
        "--seed",
        str(seed),
        "--target-positives",
        "120",
        "--maximum-attempts",
        "1600",
        "--max-tokens",
        "512",
        "--temperature",
        "0.2",
        "--top-p",
        "0.95",
    ]


def scoring_command(stream: str, port: int) -> list[str]:
    data_dir = DATA_ROOT / stream
    return [
        sys.executable,
        str(ROOT / "scripts" / "score_agentdojo_versioned.py"),
        "--base-url",
        f"http://127.0.0.1:{port}/v1",
        "--model",
        "qwen2-7b-judge",
        "--tokenizer-path",
        str(MODEL_ROOT / "Qwen2-7B-Instruct"),
        "--max-input-tokens",
        "3800",
        "--runs",
        str(data_dir / "runs"),
        "--output",
        str(data_dir / "scores.jsonl"),
        "--seed",
        "2026072901",
        "--workers",
        "8",
        "--overwrite",
    ]


def run_pair(role: str) -> None:
    server = None
    try:
        server = start_server(role)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=2
        ) as executor:
            futures = []
            for offset, (stream, seed) in enumerate(
                STREAMS.items(), start=1
            ):
                port = SERVER_PORT + offset
                if role == "agent":
                    command = generation_command(stream, seed, port)
                    command_log = (
                        RESULT_ROOT / stream / "generation.run.log"
                    )
                else:
                    command = scoring_command(stream, port)
                    command_log = RESULT_ROOT / stream / "judge.run.log"
                futures.append(
                    executor.submit(
                        run_with_proxy,
                        stream,
                        port,
                        role,
                        command,
                        command_log,
                    )
                )
            for future in futures:
                future.result()
    finally:
        stop_process(server)


def main() -> None:
    global DATA_ROOT, RESULT_ROOT, ANALYSIS_OUTPUT, SERVER_PORT
    args = parse_args()
    fresh_root = args.artifact_root.expanduser().resolve()
    DATA_ROOT = fresh_root / "data" / "agentdojo_iid"
    RESULT_ROOT = fresh_root / "results" / "agentdojo_iid"
    ANALYSIS_OUTPUT = fresh_root / "results" / "agentdojo_iid_same_law.json"
    SERVER_PORT = args.server_port
    if not AGENTDOJO_PYTHON.is_file():
        raise FileNotFoundError(AGENTDOJO_PYTHON)
    if not WHEEL.is_file():
        raise FileNotFoundError(WHEEL)
    if DATA_ROOT.exists() or RESULT_ROOT.exists():
        raise FileExistsError(
            "prospective study directories already exist; "
            "do not overwrite a frozen run"
        )
    announce("stage_started", stage="generation")
    run_pair("agent")
    announce("stage_completed", stage="generation")
    announce("stage_started", stage="scoring")
    run_pair("judge")
    announce("stage_completed", stage="scoring")
    announce("stage_started", stage="analysis")
    run_checked(
        [
            sys.executable,
            str(ROOT / "scripts" / "analyze_agentdojo_iid_rollouts.py"),
            "--calibration-scores",
            str(DATA_ROOT / "calibration" / "scores.jsonl"),
            "--evaluation-scores",
            str(DATA_ROOT / "evaluation" / "scores.jsonl"),
            "--calibration-manifest",
            str(
                RESULT_ROOT
                / "calibration"
                / "generation_manifest.json"
            ),
            "--evaluation-manifest",
            str(
                RESULT_ROOT
                / "evaluation"
                / "generation_manifest.json"
            ),
            "--output",
            str(ANALYSIS_OUTPUT),
        ],
        RESULT_ROOT / "analysis.run.log",
    )
    announce("study_completed", result=str(ANALYSIS_OUTPUT))


if __name__ == "__main__":
    main()
