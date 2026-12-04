"""scripts/sweep_training.pyの条件解析・JSON抽出・表の整形を固定する。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "sweep_training", Path(__file__).resolve().parents[1] / "scripts" / "sweep_training.py"
)
sweep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sweep)

BASE = {"text_match": 0.0, "text_attr": 0.0, "progress": 1.0}


# {"責務": "短縮キーが設定と反復数へ展開される"}
def test_parse_spec_expands_keys():
    name, config, iterations = sweep.parse_spec(
        "g10:enc=multi-e5-lexicon-v1,gain=10,tm=4,attr=2,hidden=64,iter=400", BASE
    )
    assert config["text_encoder_id"] == "multi-e5-lexicon-v1"
    assert name == "g10" and iterations == 400
    assert config["text_gain"] == 10.0 and config["policy_hidden"] == 64
    assert config["reward"]["training_weights"] == {
        "text_match": 4.0,
        "text_attr": 2.0,
        "progress": 1.0,
    }


# {"責務": "キー無しは既定のままで、未知のキーは拒否される"}
def test_parse_spec_default_and_unknown_key():
    assert sweep.parse_spec("base", BASE) == ("base", {}, None)
    with pytest.raises(ValueError):
        sweep.parse_spec("x:bogus=1", BASE)


# {"責務": "ログが混じる出力から最後の評価JSONだけを取り出す"}
def test_last_json_ignores_noise():
    text = 'log {"a": 1}\n{"verdict": "not_learned", "passed": {"M1": true}}\ntail'
    assert sweep.last_json(text)["verdict"] == "not_learned"
    assert sweep.last_json("no json") == {}


# {"責務": "評価結果が比較表の1行になる"}
def test_format_table_row():
    result = {"verdict": "not_learned", "passed": {f"M{i}": i != 5 for i in range(1, 7)},
              "values": {"m3_mean_gain": 0.1, "m5_margin_mean": 0.002}}  # fmt: skip
    row = sweep.format_table([("a", result)]).splitlines()[-1]
    assert "| a | not_learned | ○ | ○ | ○ | ○ | × | ○ | +0.1000 | - | +0.0020 | - |" == row
