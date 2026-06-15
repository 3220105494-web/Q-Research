"""Test configuration loading."""
from pathlib import Path

import yaml


def test_app_config_loads():
    path = Path("configs/app.yaml")
    assert path.exists()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["research"]["max_iterations"] == 3
    assert cfg["critic"]["max_valid_to_test_decay"] == 0.70


def test_critic_rules_loads():
    path = Path("configs/critic_rules.yaml")
    assert path.exists()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert "rules" in cfg
    assert "future_leak" in cfg["rules"]


def test_backtest_config_loads():
    path = Path("configs/backtest/daily_topk.yaml")
    assert path.exists()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert "portfolio" in cfg
    assert cfg["portfolio"]["holding_period_days"] == 5
