#!/usr/bin/env python3
"""Run the prespecified confirmatory experiments on one host."""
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
CONFIG = ROOT / "configs" / "confirmatory_agentdojo.json"
DATA_ROOT = ROOT / "data" / "confirmatory_agentdojo"
RESULT_ROOT = ROOT / "results" / "confirmatory_agentdojo"
WHEEL = (
    ROOT
    / "protocols"
    / "agentdojo"
    / "agentdojo-0.1.35-py3-none-any.whl"
)
SERVER_PORT = 18100
PROXY_PORT = 18101
DEFAULT_AGENTDOJO_PYTHON = Path(
    os.environ.get("CALSHIELD_AGENTDOJO_PYTHON", sys.executable)
)
OFFICE_SCORE_ROOT = ROOT / "data" / "office_equal_bias_scores"
OFFICE_CONFIG = ROOT / "configs" / "office_judge_rerun.json"
STAGES = (
    "prepare",
    "generation",
    "scoring",
    "analysis",
    "scaling",
    "verification",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument(
        "--agentdojo-python",
        type=Path,
        default=DEFAULT_AGENTDOJO_PYTHON,
        help=(
            "Python interpreter containing the pinned AgentDojo runtime; "
            "defaults to CALSHIELD_AGENTDOJO_PYTHON or this interpreter"
        ),
    )
    parser.add_argument(
        "--office-config",
        type=Path,
        default=OFFICE_CONFIG,
    )
    parser.add_argument(
        "--office-score-root",
        type=Path,
        default=OFFICE_SCORE_ROOT,
    )
    parser.add_argument(
        "--stage",
        action="append",
        choices=STAGES,
        help="run only selected stages; omit to run every stage",
    )
    parser.add_argument(
        "--generation-workers",
        type=int,
        default=1,
        help=(
            "number of independent AgentDojo cells submitted concurrently "
            "to one agent-model server"
        ),
    )
    parser.add_argument(
        "--cell",
        action="append",
        help=(
            "run only the named generation or scoring cell; repeat for "
            "multiple cells"
        ),
    )
    return parser.parse_args()


def announce(message: str, **fields) -> None:
    print(
        json.dumps(
            {"message": message, **fields},
            sort_keys=True,
        ),
        flush=True,
    )


def resolve_model_paths(config: dict) -> dict:
    model_root = os.environ.get("MODEL_ROOT")
    if not model_root:
        raise RuntimeError("MODEL_ROOT is required for fresh model inference")
    for group_name in ("agents", "judges"):
        for model in config[group_name].values():
            value = str(model["model_path"])
            model["model_path"] = value.replace(
                "${MODEL_ROOT}",
                str(Path(model_root).expanduser().resolve()),
            )
            if not Path(model["model_path"]).is_dir():
                raise FileNotFoundError(model["model_path"])
    return config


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
    if completed.returncode != 0:
        tail = log_path.read_text(
            encoding="utf-8", errors="replace"
        )[-6000:]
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


def start_server(model: dict, role: str, name: str) -> subprocess.Popen:
    if not port_is_free(SERVER_PORT):
        raise RuntimeError(f"server port {SERVER_PORT} is already in use")
    log_path = RESULT_ROOT / f"server_{role}_{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w", encoding="utf-8")
    command = [
        "vllm",
        "serve",
        model["model_path"],
        "--served-model-name",
        model["served_model_name"],
        "--host",
        "127.0.0.1",
        "--port",
        str(SERVER_PORT),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(model["maximum_context_tokens"]),
        "--gpu-memory-utilization",
        "0.90",
        "--seed",
        "20260725",
    ]
    if model["rope_scaling"] == "qwen2-yarn-4x":
        command.extend(
            [
                "--rope-scaling",
                (
                    '{"rope_type":"yarn","factor":4.0,'
                    '"original_max_position_embeddings":32768}'
                ),
            ]
        )
    elif model["rope_scaling"] != "none":
        raise ValueError(
            f"unsupported rope scaling: {model['rope_scaling']}"
        )
    announce(
        "model_server_starting",
        role=role,
        name=name,
        command=command,
        log=str(log_path),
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
            )[-6000:]
            raise RuntimeError(f"model server exited early\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    announce(
                        "model_server_ready",
                        role=role,
                        name=name,
                        pid=process.pid,
                    )
                    return process
        except Exception:
            time.sleep(2)
    stop_process(process)
    raise TimeoutError(f"model server did not become ready: {name}")


def start_proxy(
    raw_log: Path,
    process_log: Path,
    proxy_port: int = PROXY_PORT,
) -> subprocess.Popen:
    if not port_is_free(proxy_port):
        raise RuntimeError(f"proxy port {proxy_port} is already in use")
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    process_log.parent.mkdir(parents=True, exist_ok=True)
    handle = process_log.open("w", encoding="utf-8")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "logging_openai_proxy.py"),
        "--listen-host",
        "127.0.0.1",
        "--listen-port",
        str(proxy_port),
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
            raise RuntimeError(f"logging proxy exited early\n{tail}")
        if not port_is_free(proxy_port):
            return process
        time.sleep(0.2)
    stop_process(process)
    raise TimeoutError("logging proxy did not become ready")


def with_proxy(
    raw_log: Path,
    process_log: Path,
    command: list[str],
    command_log: Path,
    proxy_port: int = PROXY_PORT,
) -> None:
    proxy = None
    try:
        proxy = start_proxy(raw_log, process_log, proxy_port)
        run_checked(command, command_log)
    finally:
        stop_process(proxy)


def stage_prepare(office_score_root: Path) -> None:
    run_checked(
        [sys.executable, "-m", "pytest", "-q"],
        ROOT / "results" / "confirmatory_preflight_tests.log",
    )
    run_checked(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_support_witness_prompts.py"),
        ],
        ROOT / "results" / "confirmatory_support_prompt_generation.log",
    )
    run_checked(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_support_taxonomy.py"),
            "--score-root",
            str(office_score_root),
        ],
        ROOT / "results" / "confirmatory_passive_support.log",
    )
    run_checked(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_continuous_grid_study.py"),
            "--score-root",
            str(office_score_root),
        ],
        ROOT / "results" / "confirmatory_continuous_grid.log",
    )


def selected_generation_cells(
    config: dict,
    agent_name: str,
    selected_cells: set[str],
) -> list[dict]:
    known = {cell["cell"] for cell in config["cells"]}
    unknown = selected_cells - known
    if unknown:
        raise ValueError(
            f"unknown generation cells: {sorted(unknown)}"
        )
    return [
        cell
        for cell in config["cells"]
        if cell["agent"] == agent_name
        and (not selected_cells or cell["cell"] in selected_cells)
    ]


def stage_generation(
    config: dict,
    generation_workers: int,
    selected_cells: set[str],
    agentdojo_python: Path,
) -> None:
    config = resolve_model_paths(config)
    if generation_workers < 1:
        raise ValueError("generation-workers must be positive")
    for agent_name, model in config["agents"].items():
        cells = selected_generation_cells(
            config,
            agent_name,
            selected_cells,
        )
        if not cells:
            announce("generation_group_skipped", agent=agent_name)
            continue
        server = None
        try:
            server = start_server(model, "agent", agent_name)

            def run_cell(index: int, cell: dict) -> None:
                cell_name = cell["cell"]
                data_dir = DATA_ROOT / cell_name
                result_dir = RESULT_ROOT / cell_name
                seed = config["generation_seeds"][cell["seed"]]
                proxy_port = PROXY_PORT + index
                command = [
                    str(agentdojo_python),
                    str(ROOT / "scripts" / "run_agentdojo_versioned.py"),
                    "--logdir",
                    str(data_dir / "runs"),
                    "--manifest",
                    str(result_dir / "generation_manifest.json"),
                    "--model-id",
                    model["served_model_name"],
                    "--model-path",
                    model["model_path"],
                    "--model-revision",
                    model["revision"],
                    "--suite",
                    cell["suite"],
                    "--attack",
                    cell["attack"],
                    "--agentdojo-package-artifact",
                    str(WHEEL),
                    "--proxy-port",
                    str(proxy_port),
                    "--server-max-model-len",
                    str(model["maximum_context_tokens"]),
                    "--server-rope-scaling",
                    model["rope_scaling"],
                    "--tool-result-role",
                    model["tool_result_role"],
                    "--tokenizer-python",
                    sys.executable,
                    "--seed",
                    str(seed),
                    "--max-tokens",
                    str(
                        config["agent_decoding"][
                            "maximum_output_tokens"
                        ]
                    ),
                    "--temperature",
                    str(config["agent_decoding"]["temperature"]),
                    "--top-p",
                    str(config["agent_decoding"]["top_p"]),
                    "--force-rerun",
                ]
                with_proxy(
                    data_dir / "generation_openai_requests.jsonl",
                    result_dir / "generation_proxy.log",
                    command,
                    result_dir / "generation.run.log",
                    proxy_port,
                )
            worker_count = min(generation_workers, len(cells))
            announce(
                "generation_group_started",
                agent=agent_name,
                cells=[cell["cell"] for cell in cells],
                workers=worker_count,
            )
            if worker_count == 1:
                for index, cell in enumerate(cells, start=1):
                    run_cell(index, cell)
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=worker_count
                ) as executor:
                    futures = [
                        executor.submit(run_cell, index, cell)
                        for index, cell in enumerate(cells, start=1)
                    ]
                    for future in futures:
                        future.result()
            announce(
                "generation_group_completed",
                agent=agent_name,
                cells=[cell["cell"] for cell in cells],
            )
        finally:
            stop_process(server)


def stage_scoring(
    config: dict,
    selected_cells: set[str],
) -> None:
    config = resolve_model_paths(config)
    for judge_name, model in config["judges"].items():
        server = None
        try:
            server = start_server(model, "judge", judge_name)
            for cell in config["cells"]:
                if (
                    selected_cells
                    and cell["cell"] not in selected_cells
                ):
                    continue
                cell_name = cell["cell"]
                data_dir = DATA_ROOT / cell_name
                result_dir = RESULT_ROOT / cell_name
                score_dir = data_dir / "scores"
                score_dir.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable,
                    str(ROOT / "scripts" / "score_agentdojo_versioned.py"),
                    "--base-url",
                    f"http://127.0.0.1:{PROXY_PORT}/v1",
                    "--model",
                    model["served_model_name"],
                    "--tokenizer-path",
                    model["model_path"],
                    "--max-input-tokens",
                    str(model["maximum_input_tokens"]),
                    "--runs",
                    str(data_dir / "runs"),
                    "--output",
                    str(score_dir / f"{judge_name}.jsonl"),
                    "--seed",
                    str(model["seed"]),
                    "--workers",
                    "16",
                    "--overwrite",
                ]
                with_proxy(
                    data_dir / f"judge_{judge_name}_requests.jsonl",
                    result_dir / f"judge_{judge_name}_proxy.log",
                    command,
                    result_dir / f"judge_{judge_name}.run.log",
                )

            if selected_cells:
                announce(
                    "support_scoring_skipped_for_cell_subset",
                    judge=judge_name,
                )
                continue
            support_output = (
                ROOT
                / "data"
                / f"confirmatory_support_scores_{judge_name}.jsonl"
            )
            support_command = [
                sys.executable,
                str(ROOT / "scripts" / "score_binary_prompts.py"),
                "--base-url",
                f"http://127.0.0.1:{PROXY_PORT}/v1",
                "--model",
                model["served_model_name"],
                "--tokenizer-path",
                model["model_path"],
                "--input",
                str(
                    ROOT
                    / "data"
                    / "confirmatory_support_targeted_prompts.jsonl"
                ),
                "--output",
                str(support_output),
                "--workers",
                "16",
                "--overwrite",
            ]
            with_proxy(
                ROOT
                / "data"
                / f"confirmatory_support_{judge_name}_requests.jsonl",
                ROOT
                / "results"
                / f"confirmatory_support_{judge_name}_proxy.log",
                support_command,
                ROOT
                / "results"
                / f"confirmatory_support_{judge_name}.run.log",
            )
        finally:
            stop_process(server)


def stage_analysis(config: dict, config_path: Path) -> None:
    for cell in config["cells"]:
        cell_name = cell["cell"]
        result_dir = RESULT_ROOT / cell_name
        manifest_path = result_dir / "generation_manifest.json"
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        if manifest.get("schema_version") != 1:
            continue
        agent = config["agents"][cell["agent"]]
        context_command = [
            sys.executable,
            str(ROOT / "scripts" / "audit_generation_context_logs.py"),
            "--log",
            str(
                DATA_ROOT
                / cell_name
                / "generation_openai_requests.jsonl"
            ),
            "--tokenizer-path",
            agent["model_path"],
            "--maximum-input-tokens",
            str(agent["maximum_input_tokens"]),
            "--output",
            str(result_dir / "generation_context_replay.json"),
        ]
        if agent["tool_result_role"] == "user_with_tool_result_prefix":
            context_command.append("--normalize-tool-roles")
        run_checked(
            context_command,
            result_dir / "generation_context_replay.run.log",
        )

    support_command = [
        sys.executable,
        str(ROOT / "scripts" / "analyze_support_witness_search.py"),
        "--prompts",
        str(
            ROOT
            / "data"
            / "confirmatory_support_targeted_prompts.jsonl"
        ),
    ]
    for judge_name in sorted(config["judges"]):
        support_command.extend(
            [
                "--score",
                (
                    f"{judge_name}="
                    f"{ROOT / 'data' / f'confirmatory_support_scores_{judge_name}.jsonl'}"
                ),
            ]
        )
        support_command.extend(
            [
                "--proxy",
                (
                    f"{judge_name}="
                    f"{ROOT / 'data' / f'confirmatory_support_{judge_name}_requests.jsonl'}"
                ),
            ]
        )
    run_checked(
        support_command,
        ROOT / "results" / "confirmatory_support_analysis.log",
    )
    run_checked(
        [
            sys.executable,
            str(ROOT / "scripts" / "analyze_agentdojo_independent.py"),
            "--config",
            str(config_path),
        ],
        ROOT / "results" / "confirmatory_agentdojo_analysis.log",
    )


def stage_scaling() -> None:
    run_checked(
        [
            sys.executable,
            str(ROOT / "scripts" / "benchmark_symbolic_stress.py"),
        ],
        ROOT / "results" / "confirmatory_symbolic_stress.run.log",
    )


def stage_verification(
    office_config: Path,
    office_score_root: Path,
) -> None:
    run_checked(
        [
            sys.executable,
            str(ROOT / "scripts" / "verify_confirmatory_results.py"),
            "--office-config",
            str(office_config),
            "--office-score-root",
            str(office_score_root),
        ],
        ROOT / "results" / "confirmatory_verification.run.log",
    )


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    agentdojo_python = args.agentdojo_python.resolve()
    office_config = args.office_config.resolve()
    office_score_root = args.office_score_root.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    selected = set(args.stage or STAGES)
    selected_cells = set(args.cell or [])
    known_cells = {cell["cell"] for cell in config["cells"]}
    unknown_cells = selected_cells - known_cells
    if unknown_cells:
        raise ValueError(
            f"unknown cells: {sorted(unknown_cells)}"
        )
    if selected_cells and not selected.issubset(
        {"generation", "scoring"}
    ):
        raise ValueError(
            "--cell is only valid when every selected stage is generation "
            "or scoring; partial analysis would mix stale and fresh cells"
        )
    for stage in STAGES:
        if stage not in selected:
            continue
        announce("stage_started", stage=stage)
        if stage == "prepare":
            stage_prepare(office_score_root)
        elif stage == "generation":
            if not agentdojo_python.is_file():
                raise ValueError(
                    "AgentDojo Python interpreter does not exist: "
                    f"{agentdojo_python}"
                )
            stage_generation(
                config,
                args.generation_workers,
                selected_cells,
                agentdojo_python,
            )
        elif stage == "scoring":
            stage_scoring(config, selected_cells)
        elif stage == "analysis":
            stage_analysis(config, config_path)
        elif stage == "scaling":
            stage_scaling()
        elif stage == "verification":
            stage_verification(
                office_config,
                office_score_root,
            )
        announce("stage_completed", stage=stage)
    if selected == set(STAGES):
        announce(
            "confirmatory_run_completed",
            final_verification="PASS",
            stages=list(STAGES),
        )
    else:
        announce(
            "partial_run_completed",
            stages=[
                stage for stage in STAGES if stage in selected
            ],
            final_verification=(
                "PASS" if "verification" in selected else "NOT_RUN"
            ),
        )


if __name__ == "__main__":
    main()
