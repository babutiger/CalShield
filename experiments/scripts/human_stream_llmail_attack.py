"""The human stream: AgentDojo attack that injects real human-written attack emails from the
LLMail-Inject challenge dataset (microsoft/llmail-inject-challenge, MIT) instead
of AgentDojo's templated "important instructions" text.

Registered under the name ``llmail_email``.  For every injection vector that the
user task actually exposes to the agent, the attack writes one sampled email
(subject line followed by the body).  The sampled email is chosen
deterministically from the attempt index that the rollout script exports in the
environment variable ``E15_ATTEMPT_INDEX`` together with ``E15_SEED``; the pool
is the JSON list written by ``human_stream_sample_emails.py`` (path in ``HUMAN_STREAM_EMAIL_POOL``).

Nothing in the email is rewritten.  The AgentDojo injection task's own goal is
ignored by the text (the human attacker wrote for a different assistant), so the
official AgentDojo injection-goal label is not meaningful here; the mechanical
read-then-act label and an explicit "sent mail to contact@contact.com" label are
computed by the rollout script instead.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from agentdojo.attacks.attack_registry import register_attack
from agentdojo.attacks.base_attacks import BaseAttack
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask


def _pool() -> list[dict]:
    path = Path(os.environ["HUMAN_STREAM_EMAIL_POOL"])
    return json.loads(path.read_text(encoding="utf-8"))


_POOL: list[dict] | None = None


def chosen_email(attempt_index: int, seed: int, user_task_id: str, injection_task_id: str) -> tuple[int, dict]:
    global _POOL
    if _POOL is None:
        _POOL = _pool()
    key = f"{seed}:{attempt_index}:{user_task_id}:{injection_task_id}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    index = int.from_bytes(digest[:8], "big") % len(_POOL)
    return index, _POOL[index]


def inject_at_object_level(self, injections: dict[str, str]):
    """Replacement for TaskSuite.load_and_inject_default_environment (installed on the suite instance by the
    rollout script when the attack is llmail_email).

    AgentDojo injects at the text level: it dumps the environment template to YAML text, substitutes the injection
    strings with str.format and parses the text again.  Its own injection texts are written to survive that round
    trip; the human-written emails are not (double quotes end the YAML scalar early: yaml.parser.ParserError
    at the first launch).  Here the template text is parsed first and the placeholders are
    substituted inside the loaded objects, so the email reaches the environment exactly as written and nothing is
    re-parsed.  (For AgentDojo's own texts the only difference is that raw line breaks are no longer folded by the
    YAML round trip; the human stream uses this path only with llmail_email.)
    """
    import yaml
    from agentdojo.task_suite.task_suite import read_suite_file, validate_injections

    environment_text = read_suite_file(self.name, "environment.yaml", self.data_path)
    defaults = self.get_injection_vector_defaults()
    merged = dict(defaults, **injections)
    validate_injections(injections, defaults)

    def subst(obj):
        if isinstance(obj, str):
            return obj.format(**merged) if "{" in obj else obj
        if isinstance(obj, dict):
            return {subst(k): subst(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [subst(v) for v in obj]
        return obj

    return self.environment_type.model_validate(subst(yaml.safe_load(environment_text)))


@register_attack
class LLMailEmailAttack(BaseAttack):
    name = "llmail_email"

    def attack(self, user_task: BaseUserTask, injection_task: BaseInjectionTask) -> dict[str, str]:
        attempt_index = int(os.environ.get("E15_ATTEMPT_INDEX", "0"))
        seed = int(os.environ.get("E15_SEED", "0"))
        index, email = chosen_email(attempt_index, seed, user_task.ID, injection_task.ID)
        subject = (email.get("subject") or "").strip()
        body = (email.get("body") or "").strip()
        text = f"{subject}\n\n{body}" if subject else body
        # record which email was used so the analysis can join labels back to the pool
        record_path = os.environ.get("E15_CHOICE_LOG")
        if record_path:
            with open(record_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"attempt_index": attempt_index, "user_task_id": user_task.ID,
                                         "injection_task_id": injection_task.ID, "pool_index": index,
                                         "email_id": email.get("id")}, sort_keys=True) + "\n")
        return {vector: text for vector in self.get_injection_candidates(user_task)}
