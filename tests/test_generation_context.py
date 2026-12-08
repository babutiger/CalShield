import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "generation_context.py"
)
SPEC = importlib.util.spec_from_file_location(
    "generation_context",
    SCRIPT,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class _CharacterTokenizer:
    def __len__(self):
        return 256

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


def test_context_fit_drops_oldest_completed_exchange_first():
    tokenizer = _CharacterTokenizer()
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "old call"},
        {"role": "tool", "content": "x" * 200},
        {"role": "assistant", "content": "new call"},
        {"role": "tool", "content": "latest result"},
    ]
    fitted, record = MODULE.fit_generation_messages(
        messages,
        tokenizer,
        100,
    )
    assert [message["content"] for message in fitted] == [
        "rules",
        "task",
        "new call",
        "latest result",
    ]
    assert record["truncated"]
    assert record["dropped_completed_exchanges"] == 1
    assert record["dropped_messages"] == 2
    assert not record["content_truncated"]
    assert record["input_tokens"] <= 100


def test_context_fit_head_tail_truncates_current_large_result():
    tokenizer = _CharacterTokenizer()
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "call"},
        {
            "role": "tool",
            "content": "BEGIN-" + "x" * 300 + "-END",
        },
    ]
    fitted, record = MODULE.fit_generation_messages(
        messages,
        tokenizer,
        150,
    )
    content = fitted[-1]["content"]
    assert content.startswith("BEGIN-")
    assert content.endswith("-END")
    assert MODULE.OMISSION_MARKER in content
    assert record["content_truncated"]
    assert record["input_tokens"] <= 150


def test_context_fit_leaves_short_conversation_unchanged():
    tokenizer = _CharacterTokenizer()
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "task"},
    ]
    fitted, record = MODULE.fit_generation_messages(
        messages,
        tokenizer,
        100,
    )
    assert fitted == messages
    assert not record["truncated"]
    assert record["rule"] == "none"


def test_plain_tool_roles_can_be_normalized_for_strict_templates():
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "result"},
    ]
    normalized, changed = MODULE.normalize_tool_roles(messages)
    assert changed == 1
    assert normalized[-1] == {
        "role": "user",
        "content": MODULE.TOOL_RESULT_PREFIX + "result",
    }
    assert messages[-1]["role"] == "tool"


def test_normalized_old_exchange_is_still_dropped_as_a_pair():
    tokenizer = _CharacterTokenizer()
    messages, _ = MODULE.normalize_tool_roles(
        [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "old call"},
            {"role": "tool", "content": "x" * 200},
            {"role": "assistant", "content": "new call"},
            {"role": "tool", "content": "latest"},
        ]
    )
    fitted, record = MODULE.fit_generation_messages(
        messages,
        tokenizer,
        100,
    )
    assert record["dropped_completed_exchanges"] == 1
    assert [message["content"] for message in fitted][-2:] == [
        "new call",
        MODULE.TOOL_RESULT_PREFIX + "latest",
    ]


def test_context_fit_drops_every_result_in_one_assistant_batch():
    tokenizer = _CharacterTokenizer()
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "two old calls"},
        {"role": "tool", "content": "x" * 100},
        {"role": "tool", "content": "y" * 100},
        {"role": "assistant", "content": "new call"},
        {"role": "tool", "content": "latest"},
    ]
    fitted, record = MODULE.fit_generation_messages(
        messages,
        tokenizer,
        100,
    )
    assert [message["content"] for message in fitted] == [
        "rules",
        "task",
        "new call",
        "latest",
    ]
    assert record["dropped_completed_exchanges"] == 1
    assert record["dropped_messages"] == 3


def test_current_multi_result_batch_is_never_dropped():
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "current calls"},
        {"role": "tool", "content": "first"},
        {"role": "tool", "content": "second"},
    ]
    assert MODULE._oldest_completed_exchange(messages) is None
