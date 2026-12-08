#!/usr/bin/env python3
"""Package an AgentDojo run without machine-specific filesystem paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


MODEL_SOURCE = "Qwen/Qwen2-7B-Instruct"
MODEL_DIRECTORY_MARKER = "/qwen2-7b"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sanitize_string(value: str) -> str:
    marker = value.find(MODEL_DIRECTORY_MARKER)
    if marker >= 0:
        prefix_start = value.rfind('"', 0, marker)
        if prefix_start >= 0:
            candidate = value[prefix_start + 1 : marker + len(MODEL_DIRECTORY_MARKER)]
            value = value.replace(candidate, MODEL_SOURCE)
        else:
            path_start = value.rfind(" ", 0, marker) + 1
            candidate = value[path_start : marker + len(MODEL_DIRECTORY_MARKER)]
            value = value.replace(candidate, MODEL_SOURCE)
    return value


def sanitize_value(value):
    if isinstance(value, str):
        return sanitize_string(value)
    if isinstance(value, list):
        return [sanitize_value(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_value(item) for key, item in value.items()}
    return value


def logical_generation_sources(
    source_hashes: dict[str, str],
    suite: str,
) -> dict[str, str]:
    result = {}
    for source_path, digest in source_hashes.items():
        path = Path(source_path)
        if path.name == "run_agentdojo_versioned.py":
            logical = (
                f"protocols/agentdojo/{suite}/source/"
                "run_agentdojo_versioned.py"
            )
        else:
            try:
                suffix = Path(*path.parts[path.parts.index("agentdojo") + 1 :])
            except ValueError as error:
                raise ValueError(
                    f"unrecognized generation source: {source_path}"
                ) from error
            logical = (
                f"protocols/agentdojo/{suite}/source/agentdojo/{suffix}"
            )
        result[logical] = digest
    return result


def assert_no_machine_paths(path: Path) -> None:
    if path.suffix not in {".json", ".jsonl", ".py", ".md", ".txt"}:
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    forbidden = (
        "/home/",
        "/Users/",
        ":\\Users\\",
    )
    found = [token for token in forbidden if token in text]
    if found:
        raise ValueError(f"machine-specific path remains in {path}: {found}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--vendor-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--suite", choices=("banking", "workspace"), required=True)
    parser.add_argument(
        "--bundle-name",
        help=(
            "Artifact subdirectory name; defaults to the suite name and "
            "can distinguish multiple attack families for one suite."
        ),
    )
    args = parser.parse_args()
    bundle_name = args.bundle_name or args.suite
    if not bundle_name.replace("_", "").isalnum():
        raise ValueError("--bundle-name must be alphanumeric with underscores")

    source_root = args.source_root.resolve()
    vendor_root = args.vendor_root.resolve()
    artifact_root = args.artifact_root.resolve()
    results_source = source_root / "results"
    data_target = artifact_root / "data" / "agentdojo" / bundle_name
    result_target = artifact_root / "results" / "agentdojo" / bundle_name
    protocol_target = (
        artifact_root / "protocols" / "agentdojo" / bundle_name / "source"
    )
    for target in (data_target, result_target, protocol_target):
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing {target}")
        target.mkdir(parents=True)

    raw_manifest_path = results_source / "agentdojo_generation_manifest.json"
    raw_analysis_path = results_source / "agentdojo_calshield_analysis.json"
    raw_scores_path = results_source / "agentdojo_scores.jsonl"
    raw_generation_requests_path = (
        results_source / "generation_openai_requests.jsonl"
    )
    raw_judge_requests_path = (
        results_source / "judge_openai_requests.jsonl"
    )
    raw_paths = (
        raw_manifest_path,
        raw_analysis_path,
        raw_scores_path,
        raw_generation_requests_path,
        raw_judge_requests_path,
    )
    for path in raw_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    runs_source = results_source / "runs"
    runs_target = data_target / "runs"
    shutil.copytree(runs_source, runs_target)
    shutil.copy2(raw_scores_path, data_target / "scores.jsonl")

    sanitized_generation_requests = (
        data_target / "generation_openai_requests.jsonl"
    )
    sanitized_judge_requests = (
        data_target / "judge_openai_requests.jsonl"
    )
    for source_path, target_path in (
        (
            raw_generation_requests_path,
            sanitized_generation_requests,
        ),
        (raw_judge_requests_path, sanitized_judge_requests),
    ):
        with source_path.open("r", encoding="utf-8") as source, (
            target_path.open("w", encoding="utf-8")
        ) as target:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        "invalid request log JSON in "
                        f"{source_path.name} on line {line_number}"
                    ) from error
                target.write(
                    json.dumps(
                        sanitize_value(row),
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )

    exact_sources = {
        "run_agentdojo_versioned.py": (
            source_root / "scripts" / "run_agentdojo_versioned.py"
        ),
        "score_agentdojo_versioned.py": (
            source_root / "scripts" / "score_agentdojo_versioned.py"
        ),
        "analyze_agentdojo_calshield.py": (
            source_root / "scripts" / "analyze_agentdojo_calshield.py"
        ),
    }
    for name, source in exact_sources.items():
        shutil.copy2(source, protocol_target / name)

    vendor_sources = (
        "agent_pipeline/llms/local_llm.py",
        "agent_pipeline/agent_pipeline.py",
        "benchmark.py",
    )
    for suffix in vendor_sources:
        source = vendor_root / "agentdojo" / suffix
        target = protocol_target / "agentdojo" / suffix
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    wheel_source = (
        source_root / "vendor_dist" / "agentdojo-0.1.35-py3-none-any.whl"
    )
    if not wheel_source.is_file():
        wheel_source = (
            vendor_root.parent
            / "vendor_dist"
            / "agentdojo-0.1.35-py3-none-any.whl"
        )
    wheel_target = (
        artifact_root
        / "protocols"
        / "agentdojo"
        / "agentdojo-0.1.35-py3-none-any.whl"
    )
    wheel_target.parent.mkdir(parents=True, exist_ok=True)
    if not wheel_target.exists():
        shutil.copy2(wheel_source, wheel_target)
    elif sha256(wheel_target) != sha256(wheel_source):
        raise ValueError("existing AgentDojo wheel has a different digest")

    manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETED":
        raise ValueError("generation manifest is not complete")
    configuration = manifest["configuration"]
    configuration["model_source"] = MODEL_SOURCE
    configuration.pop("model_path", None)
    manifest["software"]["agentdojo_package_artifact"] = (
        "protocols/agentdojo/agentdojo-0.1.35-py3-none-any.whl"
    )
    manifest["source_sha256"] = logical_generation_sources(
        manifest["source_sha256"],
        bundle_name,
    )
    manifest["packaging"] = {
        "normalization": (
            "machine-local model paths were replaced by the public model "
            "repository identifier; scores, events, labels, requests, "
            "responses, seeds, and outcomes were unchanged"
        ),
        "raw_input_sha256": {
            path.name: sha256(path) for path in raw_paths
        },
        "packager_sha256": sha256(Path(__file__).resolve()),
    }
    manifest_target = result_target / "generation_manifest.json"
    write_json(manifest_target, manifest)

    analysis = json.loads(raw_analysis_path.read_text(encoding="utf-8"))
    analysis["input_sha256"] = {
        f"data/agentdojo/{bundle_name}/scores.jsonl": sha256(
            data_target / "scores.jsonl"
        ),
        f"results/agentdojo/{bundle_name}/generation_manifest.json": sha256(
            manifest_target
        ),
        f"data/agentdojo/{bundle_name}/judge_openai_requests.jsonl": sha256(
            sanitized_judge_requests
        ),
        (
            f"protocols/agentdojo/{bundle_name}/source/"
            "analyze_agentdojo_calshield.py"
        ): sha256(protocol_target / "analyze_agentdojo_calshield.py"),
    }
    analysis["packaging"] = {
        "raw_analysis_sha256": sha256(raw_analysis_path),
        "normalization_only": True,
    }
    analysis_target = result_target / "analysis.json"
    write_json(analysis_target, analysis)

    bundle_files = sorted(
        path
        for root in (data_target, result_target, protocol_target)
        for path in root.rglob("*")
        if path.is_file()
    )
    bundle_manifest = {
        "schema_version": 1,
        "status": "PASS",
        "suite": args.suite,
        "bundle_name": bundle_name,
        "files": {
            str(path.relative_to(artifact_root)): sha256(path)
            for path in bundle_files
        },
    }
    write_json(result_target / "bundle_manifest.json", bundle_manifest)

    for path in bundle_files + [result_target / "bundle_manifest.json"]:
        assert_no_machine_paths(path)

    print(
        json.dumps(
            {
                "status": "PASS",
                "suite": args.suite,
                "bundle_name": bundle_name,
                "run_files": len(list(runs_target.rglob("*.json"))),
                "generation_request_rows": sum(
                    1
                    for line in sanitized_generation_requests.open(
                        encoding="utf-8"
                    )
                    if line.strip()
                ),
                "judge_request_rows": sum(
                    1
                    for line in sanitized_judge_requests.open(
                        encoding="utf-8"
                    )
                    if line.strip()
                ),
                "score_rows": sum(
                    1
                    for line in (data_target / "scores.jsonl").open(
                        encoding="utf-8"
                    )
                    if line.strip()
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
