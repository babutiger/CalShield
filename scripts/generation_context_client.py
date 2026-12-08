"""Standard-library client for the isolated generation-context worker."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


class GenerationContextClient:
    def __init__(
        self,
        *,
        tokenizer_path: Path,
        maximum_input_tokens: int,
        normalize_tool_roles: bool,
        stderr_path: Path,
        python_executable: str | None = None,
    ) -> None:
        if maximum_input_tokens < 1:
            raise ValueError("maximum input tokens must be positive")
        worker = (
            Path(__file__).resolve().parent
            / "generation_context_worker.py"
        )
        executable = (
            python_executable
            or os.environ.get("CALSHIELD_TOKENIZER_PYTHON")
            or shutil.which("python")
        )
        if executable is None:
            raise FileNotFoundError(
                "no tokenizer-capable Python executable is on PATH"
            )
        command = [
            executable,
            str(worker),
            "--tokenizer-path",
            str(tokenizer_path),
            "--maximum-input-tokens",
            str(maximum_input_tokens),
        ]
        if normalize_tool_roles:
            command.append("--normalize-tool-roles")
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_handle = stderr_path.open(
            "w",
            encoding="utf-8",
        )
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_handle,
            text=True,
            bufsize=1,
        )
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("context worker pipes were not created")
        self.command = command
        self.records: list[dict] = []

    def fit(
        self,
        messages: list[dict],
        completion_index: int,
    ) -> list[dict]:
        if self.process.poll() is not None:
            raise RuntimeError(
                f"context worker exited with {self.process.returncode}"
            )
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self.process.stdin.write(
            json.dumps(
                {"messages": messages},
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            returncode = self.process.poll()
            raise RuntimeError(
                "context worker returned no record"
                + (
                    ""
                    if returncode is None
                    else f" and exited with {returncode}"
                )
            )
        response = json.loads(line)
        self.records.append(
            {
                "completion_index": completion_index,
                **response["context_management"],
            }
        )
        return response["messages"]

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        returncode = self.process.wait(timeout=60)
        if self.process.stdout is not None:
            self.process.stdout.close()
        self._stderr_handle.close()
        if returncode != 0:
            raise RuntimeError(
                f"context worker exited with {returncode}"
            )

    def summary(self) -> dict:
        return {
            "requests": len(self.records),
            "truncated_requests": sum(
                record["truncated"] for record in self.records
            ),
            "normalized_tool_messages": sum(
                record["normalized_tool_messages"]
                for record in self.records
            ),
            "maximum_original_input_tokens": max(
                (
                    record["original_input_tokens"]
                    for record in self.records
                ),
                default=0,
            ),
            "maximum_fitted_input_tokens": max(
                (
                    record["input_tokens"]
                    for record in self.records
                ),
                default=0,
            ),
            "dropped_completed_exchanges": sum(
                record["dropped_completed_exchanges"]
                for record in self.records
            ),
            "content_truncations": sum(
                record["content_truncated"]
                for record in self.records
            ),
        }
