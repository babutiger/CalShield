"""Map an event or claim to a predicate score in the interval [0, 1].

`logprob_score` obtains a normalized yes probability from first-token
log-probabilities. `self_consistency_score` returns the fraction of sampled
answers classified as yes. Both functions accept an OpenAI-compatible client.
"""
from __future__ import annotations

import math

YES_TOKENS = {"yes", "Yes", "YES", " yes", " Yes"}
NO_TOKENS = {"no", "No", "NO", " no", " No"}


def logprob_score(client, model, prompt, *, yes=YES_TOKENS, no=NO_TOKENS) -> tuple[float, bool]:
    """P(yes) from the first-token top-logprobs of one greedy call.

    Returns (score, fallback) where fallback=True means neither yes nor no
    appeared in the top logprobs and score defaulted to 0.5.
    """
    r = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}],
        temperature=0.0, max_tokens=1, logprobs=True, top_logprobs=20)
    top = r.choices[0].logprobs.content[0].top_logprobs
    yes_logprobs = [t.logprob for t in top if t.token in yes]
    no_logprobs = [t.logprob for t in top if t.token in no]
    matched = yes_logprobs + no_logprobs
    if matched:
        offset = max(matched)
        py = math.fsum(math.exp(value - offset) for value in yes_logprobs)
        pn = math.fsum(math.exp(value - offset) for value in no_logprobs)
        return py / (py + pn), False
    return 0.5, True


def self_consistency_score(client, model, prompt, *, k: int = 8, temp: float = 0.7,
                           yes=YES_TOKENS, no=NO_TOKENS) -> float:
    """Fraction of k temperature-T samples that answer 'yes' (graded frequency)."""
    r = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}],
        temperature=temp, max_tokens=1, n=k)
    ny = nn = 0
    for ch in r.choices:
        t = (ch.message.content or "").strip()
        w = t.split()[0] if t else ""
        if w in yes or t[:3].lower() == "yes":
            ny += 1
        elif w in no or t[:2].lower() == "no":
            nn += 1
    tot = ny + nn
    return ny / tot if tot else 0.5


def support_prompt(corpus: str, claim: str) -> str:
    """Build the retrieval-support predicate prompt."""
    return (f"Documents:\n{corpus}\n\nStatement: \"{claim}\"\n\n"
            "Is this statement DIRECTLY supported by the documents above? "
            "Answer one word: yes or no.")
