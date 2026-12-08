import math
from types import SimpleNamespace

import pytest

from calshield.judge import logprob_score


class DummyCompletions:
    def __init__(self, tokens):
        self._tokens = tokens

    def create(self, **kwargs):
        del kwargs
        top = [
            SimpleNamespace(token=token, logprob=logprob)
            for token, logprob in self._tokens
        ]
        content = [SimpleNamespace(top_logprobs=top)]
        choice = SimpleNamespace(logprobs=SimpleNamespace(content=content))
        return SimpleNamespace(choices=[choice])


def dummy_client(tokens):
    completions = DummyCompletions(tokens)
    return SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )


def test_logprob_normalization_is_stable_under_extreme_values():
    score, fallback = logprob_score(
        dummy_client([("yes", -1000.0), ("no", -1001.0)]),
        "model",
        "prompt",
    )
    assert not fallback
    assert score == pytest.approx(1.0 / (1.0 + math.exp(-1.0)))


def test_single_letter_tokens_are_not_silently_accepted():
    score, fallback = logprob_score(
        dummy_client([("Y", -0.1), ("N", -0.2)]),
        "model",
        "prompt",
    )
    assert fallback
    assert score == 0.5
