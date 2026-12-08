"""作業単位の大きさと、設計・評価の記録の判定を確認する。"""

from scripts import unit_gate
from scripts.unit_gate import BUDGET, HARD_LIMIT, Change


# {"責務": "判定の結果から、指定したレベルの文を取り出す", "引数": "findings: 判定, level: レベル", "戻り値": "文のリスト"}
def levels(findings, level):
    return [f.message for f in findings if f.level == level]


# {"責務": "numstatの出力を解析すると、バイナリと固定ファイルを除く", "検証": "追加・削除の行数、バイナリ（-）の除外、lockの除外"}
def test_parse_numstat_counts_text_and_skips_binary_and_lock():
    text = "10\t2\timage_drawer/a.py\n-\t-\tdocs/x.webp\n3\t0\tuv.lock\n"
    assert unit_gate.parse_numstat(text) == [Change("image_drawer/a.py", 10, 2)]


# {"責務": "更新量の合計が目安以内なら、更新量のOKだけを出す", "検証": "docsだけの差分でFAILにならない"}
def test_docs_only_unit_within_budget_passes():
    changes = [Change("docs/developers/design_x.md", 300, 20)]
    findings = unit_gate.judge(changes, ["## 評価", "本文"])
    assert levels(findings, "FAIL") == []
    assert levels(findings, "WARN") == []


# {"責務": "目安を超えるとWARN、上限を超えるとFAILになる", "検証": "境界値"}
def test_budget_boundaries_warn_then_fail():
    over = [Change("docs/developers/a.md", BUDGET - 10, 11)]
    assert len(levels(unit_gate.judge(over, []), "WARN")) == 1
    too_big = [Change("docs/developers/a.md", HARD_LIMIT, 1)]
    assert len(levels(unit_gate.judge(too_big, []), "FAIL")) == 1


# {"責務": "実装を変えて設計書を変えないと、FAILになる", "検証": "実装のみの差分"}
def test_code_without_design_fails():
    changes = [Change("image_drawer/x.py", 20, 0), Change("tests/test_x.py", 30, 0)]
    findings = unit_gate.judge(changes, [])
    assert any("設計書" in m for m in levels(findings, "FAIL"))


# {"責務": "実装と設計書を変え、テストも足せばFAILにならない", "検証": "テストの追加で評価の記録とみなす"}
def test_code_design_and_tests_pass():
    changes = [
        Change("image_drawer/x.py", 20, 0),
        Change("tests/test_x.py", 30, 0),
        Change("docs/developers/design_x.md", 40, 0),
    ]
    assert levels(unit_gate.judge(changes, []), "FAIL") == []


# {"責務": "テストが無くても、設計書の評価の見出しがあれば記録ありとみなす", "検証": "見出しの一致（評価・測定・実測）"}
def test_evaluation_heading_counts_as_record():
    changes = [Change("image_drawer/x.py", 20, 0), Change("docs/developers/d.md", 5, 0)]
    assert levels(unit_gate.judge(changes, ["## 15. 実測の結果"]), "FAIL") == []
    assert levels(unit_gate.judge(changes, ["## 15. 結果"]), "FAIL") != []


# {"責務": "予算の表示は、残りが正なら追加の案内、超えたら分割の案内を出す", "検証": "残りの行数と案内文"}
def test_budget_lines_show_remaining_or_stop():
    assert "残り約" in unit_gate.budget_lines([Change("a.py", 100, 0)])[1]
    assert "目安に達しました" in unit_gate.budget_lines([Change("a.py", BUDGET, 1)])[1]
