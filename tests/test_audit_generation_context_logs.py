import importlib.util
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = (
    SCRIPTS / "audit_generation_context_logs.py"
)
SPEC = importlib.util.spec_from_file_location(
    "audit_generation_context_logs",
    SCRIPT,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class _CharacterTokenizer:
    @staticmethod
    def encode(text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) for character in text]

    @staticmethod
    def decode(token_ids, skip_special_tokens=True):
        del skip_special_tokens
        return "".join(chr(token) for token in token_ids)

    def apply_chat_template(
        self,
        messages,
        tokenize,
        add_generation_prompt,
    ):
        assert tokenize and add_generation_prompt
        text = "".join(
            f"<{message['role']}>{message.get('content', '')}"
            for message in messages
        )
        return [0] * 5 + self.encode(text)


def _record(request_id, messages, status=200):
    return {
        "proxy_request_id": request_id,
        "method": "POST",
        "path": "/v1/chat/completions",
        "response_status": status,
        "request_json": {"messages": messages},
    }


def test_audit_reports_an_exact_noop_below_the_limit():
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "task"},
    ]
    audit = MODULE.audit_records(
        [_record(7, messages)],
        _CharacterTokenizer(),
        100,
        False,
    )
    assert audit["aggregate"]["request_count"] == 1
    assert audit["aggregate"]["changed_requests"] == 0
    assert audit["aggregate"]["truncated_requests"] == 0
    assert audit["aggregate"]["response_status_counts"] == {"200": 1}


def test_audit_rejects_failed_generation_requests():
    with pytest.raises(ValueError, match="non-successful"):
        MODULE.audit_records(
            [_record(8, [], status=400)],
            _CharacterTokenizer(),
            100,
            False,
        )
