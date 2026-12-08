import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "generation_context_client.py"
)
SPEC = importlib.util.spec_from_file_location(
    "generation_context_client",
    SCRIPT,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_context_summary_accounts_for_every_record():
    client = object.__new__(MODULE.GenerationContextClient)
    client.records = [
        {
            "truncated": False,
            "normalized_tool_messages": 0,
            "original_input_tokens": 100,
            "input_tokens": 100,
            "dropped_completed_exchanges": 0,
            "content_truncated": False,
        },
        {
            "truncated": True,
            "normalized_tool_messages": 3,
            "original_input_tokens": 400,
            "input_tokens": 300,
            "dropped_completed_exchanges": 2,
            "content_truncated": True,
        },
    ]
    assert client.summary() == {
        "requests": 2,
        "truncated_requests": 1,
        "normalized_tool_messages": 3,
        "maximum_original_input_tokens": 400,
        "maximum_fitted_input_tokens": 300,
        "dropped_completed_exchanges": 2,
        "content_truncations": 1,
    }
