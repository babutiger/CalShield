import importlib.util
import math
from pathlib import Path

import pytest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AGENTDOJO = load_script("score_agentdojo_versioned.py")
SUPPORT = load_script("score_binary_prompts.py")
OFFICE = load_script("score_office_complete.py")


def test_binary_score_is_stable_for_extreme_log_probabilities():
    tokens = [
        {"token": "\nYES", "logprob": -10_000.0},
        {"token": " no ", "logprob": -10_001.0},
    ]
    expected = 1.0 / (1.0 + math.exp(-1.0))
    score, fallback, _, _ = AGENTDOJO.normalized_binary_score(tokens)
    assert not fallback
    assert score == expected
    support_score, support_fallback = SUPPORT.normalized_binary_score(
        tokens
    )
    assert not support_fallback
    assert support_score == expected


def test_binary_score_falls_back_if_either_class_is_missing():
    for tokens in (
        [{"token": "perhaps", "logprob": -0.1}],
        [{"token": "yes", "logprob": -0.1}],
        [{"token": "no", "logprob": -0.1}],
    ):
        score, fallback, _, _ = AGENTDOJO.normalized_binary_score(
            tokens
        )
        assert fallback
        assert score == 0.5
        support_score, support_fallback = (
            SUPPORT.normalized_binary_score(tokens)
        )
        assert support_fallback
        assert support_score == 0.5


def test_office_binary_score_fails_if_any_candidate_is_missing():
    complete = [
        {"token_id": 1, "token": "yes", "logprob": -0.1},
        {"token_id": 2, "token": "no", "logprob": -0.2},
    ]
    score, evidence = OFFICE.normalized_score(
        complete,
        {1},
        {2},
    )
    assert score > 0.5
    assert evidence["observed_binary_token_ids"] == [1, 2]
    for incomplete in (complete[:1], complete[1:]):
        with pytest.raises(
            ValueError,
            match="binary candidates are missing",
        ):
            OFFICE.normalized_score(incomplete, {1}, {2})


class _BinaryVocabularyTokenizer:
    pieces = ("other", " Yes", "yes", " no", "No")

    def __len__(self):
        return len(self.pieces)

    def decode(self, token_ids, skip_special_tokens=False):
        del skip_special_tokens
        assert len(token_ids) == 1
        return self.pieces[token_ids[0]]


def test_binary_token_ids_receive_one_equal_bias():
    tokenizer = _BinaryVocabularyTokenizer()
    expected = {"yes": [1, 2], "no": [3, 4]}
    for module in (AGENTDOJO, SUPPORT):
        token_ids = module.binary_token_ids(tokenizer)
        assert token_ids == expected
        bias = module.equal_binary_logit_bias(token_ids)
        assert bias == {
            "1": module.BINARY_LOGIT_BIAS,
            "2": module.BINARY_LOGIT_BIAS,
            "3": module.BINARY_LOGIT_BIAS,
            "4": module.BINARY_LOGIT_BIAS,
        }
    office_ids = OFFICE.binary_token_ids(tokenizer)
    assert office_ids == expected
    assert OFFICE.equal_binary_logit_bias(office_ids) == {
        1: OFFICE.BINARY_LOGIT_BIAS,
        2: OFFICE.BINARY_LOGIT_BIAS,
        3: OFFICE.BINARY_LOGIT_BIAS,
        4: OFFICE.BINARY_LOGIT_BIAS,
    }


def test_equal_bias_cancels_in_binary_normalization():
    raw = [
        {"token": "Yes", "logprob": -3.0},
        {"token": " yes", "logprob": -4.0},
        {"token": "No", "logprob": -2.0},
    ]
    biased = [
        {
            "token": token["token"],
            "logprob": (
                token["logprob"] + AGENTDOJO.BINARY_LOGIT_BIAS
            ),
        }
        for token in raw
    ]
    raw_score, raw_fallback, _, _ = (
        AGENTDOJO.normalized_binary_score(raw)
    )
    biased_score, biased_fallback, _, _ = (
        AGENTDOJO.normalized_binary_score(biased)
    )
    assert not raw_fallback and not biased_fallback
    assert biased_score == raw_score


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
        return [0] * 5 + self.encode(messages[0]["content"])


def test_context_fit_preserves_prompt_beginning_and_question_end():
    tokenizer = _CharacterTokenizer()
    prompt = "BEGIN-" + "x" * 300 + "-QUESTION-END"
    fitted, record = AGENTDOJO.fit_prompt_to_context(
        prompt,
        tokenizer,
        120,
    )
    assert record["truncated"]
    assert record["original_input_tokens"] == len(prompt) + 5
    assert record["input_tokens"] <= 120
    assert record["omitted_content_tokens"] > 0
    assert fitted.startswith("BEGIN-")
    assert fitted.endswith("-QUESTION-END")
    assert AGENTDOJO.CONTEXT_OMISSION_MARKER in fitted


def test_context_fit_leaves_short_prompt_unchanged():
    tokenizer = _CharacterTokenizer()
    prompt = "short question"
    fitted, record = AGENTDOJO.fit_prompt_to_context(
        prompt,
        tokenizer,
        120,
    )
    assert fitted == prompt
    assert not record["truncated"]
