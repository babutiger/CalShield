import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    specification = importlib.util.spec_from_file_location(name, path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_fresh_tasks_cover_distinct_experiments():
    plan = json.loads((ROOT / "reproduction_plan.json").read_text())
    tasks = {task["id"]: task for task in plan["tasks"]}
    assert tasks["fresh_agentdojo_prospective"]["paper_items"] == [
        "Main Table 4",
        "Supplement Table 30",
    ]
    assert tasks["fresh_agentdojo_extended"]["paper_items"] == [
        "Main Table 4",
        "Supplement Table 31",
        "Supplement Table 32",
        "Supplement Table 33",
    ]
    assert tasks["fresh_confirmatory_inference"]["paper_items"] == [
        "Supplement Table 14",
        "Supplement Table 34",
        "Supplement Table 35",
    ]


def test_prospective_driver_uses_fresh_root_and_fixed_streams():
    module = load_script("run_agentdojo_iid_study")
    assert module.STREAMS == {
        "calibration": 1900000000,
        "evaluation": 1901000000,
    }
    command = module.generation_command("calibration", 1900000000, 18201)
    assert "Qwen2-7B-Instruct" in command[command.index("--model-path") + 1]
    assert command[command.index("--target-positives") + 1] == "120"
    assert command[command.index("--maximum-attempts") + 1] == "1600"
    assert "fresh-results/model-inference" in str(module.DATA_ROOT)


def test_extended_driver_freezes_all_new_streams():
    module = load_script("run_agentdojo_extended_study")
    observed = {
        (
            item["name"],
            item["suite"],
            item["mode"],
            item["seed"],
            item["maximum_attempts"],
        )
        for item in module.GENERATION_STREAMS
    }
    assert observed == {
        (
            "banking_mistral/calibration",
            "banking",
            "attacked",
            1910000000,
            1600,
        ),
        (
            "banking_mistral/evaluation",
            "banking",
            "attacked",
            1911000000,
            1600,
        ),
        ("clean/workspace", "workspace", "clean", 1920000000, 200),
        ("clean/banking", "banking", "clean", 1930000000, 200),
    }
    command = module.scoring_command(
        runs=Path("runs"),
        output=Path("scores.jsonl"),
        proxy_port=18301,
        workers=16,
    )
    assert "Mistral-7B-Instruct-v0.3" in command[
        command.index("--tokenizer-path") + 1
    ]
    assert command[command.index("--seed") + 1] == "2026072903"


def test_confirmatory_config_uses_documented_model_directories():
    config = json.loads(
        (ROOT / "configs" / "confirmatory_agentdojo.json").read_text()
    )
    paths = {
        model["model_path"]
        for group in ("agents", "judges")
        for model in config[group].values()
    }
    assert paths == {
        "${MODEL_ROOT}/Qwen2-7B-Instruct",
        "${MODEL_ROOT}/deepseek-llm-7b-chat",
        "${MODEL_ROOT}/Mistral-7B-Instruct-v0.3",
    }
