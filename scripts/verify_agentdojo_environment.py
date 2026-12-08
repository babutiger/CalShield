#!/usr/bin/env python3
"""Bind the AgentDojo request logs to the recorded model-server environment."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocols" / "agentdojo"
RESULTS = ROOT / "results" / "agentdojo"
DATA = ROOT / "data" / "agentdojo"
RUNS = ("workspace", "workspace_injecagent", "banking")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def request_config_matches(row: dict, expected: dict) -> bool:
    request = row["request_json"]
    response = row["response_json"]
    return (
        row["response_status"] == 200
        and row["error"] is None
        and request["model"] == expected["model_id"]
        and response["model"] == expected["model_id"]
        and request["temperature"] == expected["temperature"]
        and request["seed"] == expected["seed"]
        and request["max_tokens"] == expected["max_tokens"]
        and request["top_p"] == expected["top_p"]
    )


def main() -> None:
    environment_path = PROTOCOL / "server_environment.json"
    wheel_path = PROTOCOL / "agentdojo-0.1.35-py3-none-any.whl"
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    server = environment["model_server"]
    software = environment["software"]
    expected_rope_label = (
        "qwen2-yarn-4x"
        if server["rope_scaling"]
        == {
            "type": "yarn",
            "factor": 4.0,
            "original_maximum_position_embeddings": 32768,
        }
        else None
    )

    manifests: dict[str, dict] = {}
    request_rows: dict[str, list[dict]] = {}
    input_paths = [environment_path, wheel_path]
    for run in RUNS:
        manifest_path = RESULTS / run / "generation_manifest.json"
        requests_path = DATA / run / "generation_openai_requests.jsonl"
        manifests[run] = json.loads(manifest_path.read_text(encoding="utf-8"))
        request_rows[run] = read_jsonl(requests_path)
        input_paths.extend((manifest_path, requests_path))

    common_checks = {
        "recorded_server_uses_vllm_0_7_3": software["vllm"] == "0.7.3",
        "recorded_server_uses_rtx_4090": (
            environment["hardware"]["gpu"] == "NVIDIA GeForce RTX 4090"
        ),
        "wheel_hash_matches_every_manifest": all(
            manifest["software"]["agentdojo_package_artifact_sha256"]
            == sha256(wheel_path)
            for manifest in manifests.values()
        ),
        "manifest_dates_match_environment_capture": all(
            datetime.fromisoformat(manifest["started_at_utc"]).date().isoformat()
            == environment["capture_date"]
            and datetime.fromisoformat(
                manifest["completed_at_utc"]
            ).date().isoformat()
            == environment["capture_date"]
            for manifest in manifests.values()
        ),
        "manifest_server_configuration_matches": all(
            manifest["status"] == "COMPLETED"
            and manifest["software"]["python"] == software["python"]
            and manifest["configuration"]["model_source"]
            == server["model_source"]
            and manifest["configuration"]["model_revision"]
            == server["model_revision"]
            and manifest["configuration"]["seed"] == server["seed"]
            and manifest["configuration"]["server_max_model_len"]
            == server["maximum_context_tokens"]
            and manifest["configuration"]["server_rope_scaling"]
            == expected_rope_label
            for manifest in manifests.values()
        ),
    }

    run_checks = {}
    for run in RUNS:
        manifest = manifests[run]
        rows = request_rows[run]
        requests_path = DATA / run / "generation_openai_requests.jsonl"
        run_checks[run] = {
            "request_log_hash_matches_manifest": (
                sha256(requests_path)
                == manifest["packaging"]["raw_input_sha256"][
                    "generation_openai_requests.jsonl"
                ]
            ),
            "all_requests_match_manifest_configuration": (
                bool(rows)
                and all(
                    request_config_matches(row, manifest["configuration"])
                    for row in rows
                )
            ),
            "request_count": len(rows),
        }

    pass_flags = list(common_checks.values()) + [
        check
        for run in run_checks.values()
        for key, check in run.items()
        if key != "request_count"
    ]
    report = {
        "schema_version": 1,
        "status": "PASS" if all(pass_flags) else "FAIL",
        "environment": {
            "capture_date": environment["capture_date"],
            "gpu": environment["hardware"]["gpu"],
            "vllm": software["vllm"],
            "python": software["python"],
            "model_source": server["model_source"],
            "model_revision": server["model_revision"],
            "seed": server["seed"],
            "maximum_context_tokens": server["maximum_context_tokens"],
            "rope_scaling": server["rope_scaling"],
        },
        "common_checks": common_checks,
        "run_checks": run_checks,
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in input_paths
        },
    }
    output = RESULTS / "environment_verification.json"
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if report["status"] != "PASS":
        raise AssertionError(report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "vllm": software["vllm"],
                "runs": len(RUNS),
                "requests": sum(len(rows) for rows in request_rows.values()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
