#!/usr/bin/env python3
"""Unified entry point for CalShield artifact reproduction."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent
PLAN_PATH = ROOT / "reproduction_plan.json"
MANIFEST_PATH = ROOT / "MANIFEST.sha256"
MODE_RANK = {"quick": 0, "verify": 1, "full": 2, "all": 3}
COPY_EXCLUDES = {
    ".git",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "reproduction-runs",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_plan() -> dict:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if plan.get("schema_version") != 1:
        raise ValueError("unsupported reproduction-plan schema")
    tasks = plan.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("reproduction plan contains no tasks")
    task_ids = [task.get("id") for task in tasks]
    if any(not value for value in task_ids) or len(task_ids) != len(set(task_ids)):
        raise ValueError("reproduction task identifiers are missing or repeated")
    declared = set(plan.get("paper_items", []))
    covered = {
        item
        for task in tasks
        for item in task.get("paper_items", [])
    }
    if declared != covered:
        raise ValueError(
            "paper-item coverage differs: "
            f"missing={sorted(declared - covered)}, "
            f"extra={sorted(covered - declared)}"
        )
    for task in tasks:
        mode = task.get("minimum_mode")
        if mode not in MODE_RANK:
            raise ValueError(f"{task['id']}: invalid minimum mode {mode!r}")
        commands = task.get("commands")
        if not isinstance(commands, list) or not commands:
            raise ValueError(f"{task['id']}: no commands")
        if any(not isinstance(command, list) or not command for command in commands):
            raise ValueError(f"{task['id']}: malformed command")
    return plan


def read_manifest() -> dict[str, str]:
    observed: dict[str, str] = {}
    for line_number, line in enumerate(
        MANIFEST_PATH.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        digest, separator, relative = line.partition("  ./")
        if (
            not separator
            or len(digest) != 64
            or relative in observed
        ):
            raise ValueError(f"invalid manifest row {line_number}")
        observed[relative] = digest
    return observed


def verify_manifest() -> int:
    expected = read_manifest()
    failures = []
    for relative, digest in expected.items():
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"missing: {relative}")
        elif sha256(path) != digest:
            failures.append(f"changed: {relative}")
    if failures:
        raise ValueError(
            "archive integrity check failed:\n  " + "\n  ".join(failures)
        )
    return len(expected)


def copy_ignore(_directory: str, names: list[str]) -> set[str]:
    return {
        name
        for name in names
        if name in COPY_EXCLUDES or name.endswith((".pyc", ".pyo"))
    }


def make_workspace(argument: str | None, mode: str) -> Path:
    if argument:
        destination = Path(argument).expanduser().resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        destination = ROOT / "reproduction-runs" / f"{mode}-{stamp}"
    if destination.exists():
        raise FileExistsError(
            f"work directory already exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT, destination, ignore=copy_ignore, symlinks=True)
    return destination


def selected_tasks(
    plan: dict,
    mode: str,
    only: list[str],
) -> list[dict]:
    rank = MODE_RANK[mode]
    tasks = [
        task
        for task in plan["tasks"]
        if MODE_RANK[task["minimum_mode"]] <= rank
    ]
    if only:
        requested = set(only)
        known = {task["id"] for task in plan["tasks"]}
        unknown = requested - known
        if unknown:
            raise ValueError(f"unknown task identifiers: {sorted(unknown)}")
        unavailable = {
            task["id"]
            for task in plan["tasks"]
            if task["id"] in requested
            and MODE_RANK[task["minimum_mode"]] > rank
        }
        if unavailable:
            raise ValueError(
                f"tasks require a higher mode: {sorted(unavailable)}"
            )
        tasks = [task for task in tasks if task["id"] in requested]
    return tasks


def missing_modules(tasks: list[dict]) -> list[str]:
    required = {
        module
        for task in tasks
        for module in task.get("requires_python", [])
    }
    return sorted(
        module
        for module in required
        if importlib.util.find_spec(module) is None
    )


def missing_environment(tasks: list[dict]) -> list[str]:
    required = {
        name
        for task in tasks
        for name in task.get("requires_environment", [])
    }
    return sorted(name for name in required if not os.environ.get(name))


def substitutions(workspace: Path) -> dict[str, str]:
    return {
        "{python}": sys.executable,
        "{root}": str(workspace),
        "{model_root}": os.environ.get("MODEL_ROOT", "${MODEL_ROOT}"),
        "{agentdojo_python}": os.environ.get(
            "CALSHIELD_AGENTDOJO_PYTHON",
            "${CALSHIELD_AGENTDOJO_PYTHON}",
        ),
        "{agentspec_dir}": os.environ.get("AGENTSPEC_DIR", "${AGENTSPEC_DIR}"),
    }


def expand_command(
    command: list[str],
    replacements: dict[str, str],
) -> list[str]:
    expanded = []
    for token in command:
        value = token
        for source, replacement in replacements.items():
            value = value.replace(source, replacement)
        expanded.append(value)
    return expanded


def command_text(command: list[str]) -> str:
    return " ".join(shlex.quote(token) for token in command)


def run_command(
    command: list[str],
    workspace: Path,
    log_handle,
) -> int:
    environment = dict(os.environ)
    python_path = str(workspace / "src")
    if environment.get("PYTHONPATH"):
        python_path += os.pathsep + environment["PYTHONPATH"]
    environment["PYTHONPATH"] = python_path
    process = subprocess.Popen(
        command,
        cwd=workspace,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(line)
        log_handle.write(line)
        log_handle.flush()
    return process.wait()


def list_tasks(plan: dict) -> None:
    for mode in plan["mode_order"]:
        print(f"\n{mode}")
        for task in plan["tasks"]:
            if task["minimum_mode"] == mode:
                print(f"  {task['id']}: {task['title']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Verify or reproduce CalShield results in an isolated copy "
            "of the repository."
        )
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=tuple(MODE_RANK),
        help="quick, verify, full, or all",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="TASK",
        help="run only a named task; repeat for more than one task",
    )
    parser.add_argument(
        "--workdir",
        help="new directory for the isolated run",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="run in the extracted archive instead of an isolated copy",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print commands without running them",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list task identifiers and exit",
    )
    args = parser.parse_args()

    plan = load_plan()
    if args.list:
        list_tasks(plan)
        return
    if args.mode is None:
        parser.error("a mode is required unless --list is used")
    tasks = selected_tasks(plan, args.mode, args.only)
    replacements = substitutions(ROOT)
    if args.dry_run:
        for task in tasks:
            print(f"\n[{task['id']}] {task['title']}")
            for command in task["commands"]:
                print(command_text(expand_command(command, replacements)))
        return

    manifest_files = verify_manifest()
    modules = missing_modules(tasks)
    environment = missing_environment(tasks)
    if modules or environment:
        details = []
        if modules:
            details.append(
                "missing Python modules: " + ", ".join(modules)
            )
        if environment:
            details.append(
                "missing environment variables: " + ", ".join(environment)
            )
        raise RuntimeError("; ".join(details))

    if args.in_place:
        if args.workdir:
            parser.error("--in-place and --workdir cannot be combined")
        workspace = ROOT
    else:
        workspace = make_workspace(args.workdir, args.mode)
    replacements = substitutions(workspace)
    log_path = workspace / "REPRODUCTION_RUN.log"
    report_path = workspace / "REPRODUCTION_RUN.json"
    report = {
        "schema_version": 1,
        "status": "RUNNING",
        "mode": args.mode,
        "source_manifest_files_verified": manifest_files,
        "workspace": str(workspace),
        "tasks": [],
    }
    print(f"verified {manifest_files} packaged files")
    print(f"workspace: {workspace}")
    with log_path.open("w", encoding="utf-8") as log_handle:
        for task in tasks:
            task_record = {
                "id": task["id"],
                "title": task["title"],
                "commands": [],
                "status": "RUNNING",
            }
            report["tasks"].append(task_record)
            print(f"\n[{task['id']}] {task['title']}")
            for raw_command in task["commands"]:
                command = expand_command(raw_command, replacements)
                rendered = command_text(command)
                print(f"$ {rendered}")
                log_handle.write(f"\n$ {rendered}\n")
                exit_code = run_command(command, workspace, log_handle)
                task_record["commands"].append(
                    {
                        "command": command,
                        "exit_code": exit_code,
                    }
                )
                if exit_code != 0:
                    task_record["status"] = "FAIL"
                    report["status"] = "FAIL"
                    report_path.write_text(
                        json.dumps(report, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    raise SystemExit(exit_code)
            missing_outputs = [
                relative
                for relative in task.get("expected_outputs", [])
                if not (workspace / relative).is_file()
            ]
            if missing_outputs:
                task_record["status"] = "FAIL"
                task_record["missing_outputs"] = missing_outputs
                report["status"] = "FAIL"
                report_path.write_text(
                    json.dumps(report, indent=2) + "\n",
                    encoding="utf-8",
                )
                raise FileNotFoundError(
                    f"{task['id']} did not produce {missing_outputs}"
                )
            task_record["status"] = "PASS"

    report["status"] = "PASS"
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    report_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "mode": args.mode,
                "tasks": len(tasks),
                "workspace": str(workspace),
                "report": str(report_path),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
