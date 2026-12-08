import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_agent_input_budget_reserves_the_full_declared_output():
    config = json.loads(
        (ROOT / "configs" / "confirmatory_agentdojo.json").read_text()
    )
    reserve = config["agent_decoding"]["maximum_output_tokens"]
    for agent in config["agents"].values():
        assert agent["maximum_input_tokens"] + reserve == (
            agent["maximum_context_tokens"]
        )


def test_agent_tool_result_roles_are_explicit_and_supported():
    config = json.loads(
        (ROOT / "configs" / "confirmatory_agentdojo.json").read_text()
    )
    supported = {
        "native_tool",
        "user_with_tool_result_prefix",
    }
    for agent in config["agents"].values():
        assert agent["tool_result_role"] in supported
