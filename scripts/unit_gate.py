"""作業単位（1回の更新）の大きさと、設計・評価の記録が揃っているかを確認する。

使い方:
  python scripts/unit_gate.py budget [--base origin/main]  # 使った行数と、残りの目安を表示
  python scripts/unit_gate.py check [--base origin/main]   # PR前の条件を確認する（失敗なら終了コード1）

更新量は、origin/mainとの差分の追加行数＋削除行数（テキストのみ、Git管理外は含まない）。
目安は5000行。超えたらWARN（理由をPR本文へ）、1万行を超えたらFAIL（分割する）。
実装（image_drawer/・scripts/・tests/）を変えたら、設計書（docs/developers/）も同じ差分で変える。
実装を変えた差分には、テストの追加か、設計書の「評価・測定・実測」の見出しの追加が必要。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 5000  # 1作業単位の更新量の目安（追加＋削除の行数）
HARD_LIMIT = 10000  # これを超える単位は分割する
CODE_PREFIXES = ("image_drawer/", "scripts/", "tests/")
DESIGN_PREFIX = "docs/developers/"
EVALUATION_HEADING = re.compile(r"^#{1,6} .*(評価|測定|実測)")
LOCK_SUFFIXES = (".lock",)  # 機械生成の固定ファイルは更新量に数えない


# {"責務": "1ファイルの更新量を保持する", "フィールド": "path: リポジトリ相対パス, added: 追加行数, deleted: 削除行数, untracked: 未追跡か"}
@dataclass(frozen=True)
class Change:
    path: str
    added: int
    deleted: int
    untracked: bool = False

    # {"責務": "更新量（追加＋削除）を返す", "戻り値": "行数"}
    @property
    def size(self) -> int:
        return self.added + self.deleted


# {"責務": "判定の1件を保持する", "フィールド": "level: OK/WARN/FAIL, message: 利用者へ示す文"}
@dataclass(frozen=True)
class Finding:
    level: str
    message: str


# {"責務": "gitコマンドを実行して標準出力を返す", "引数": "args: gitの引数", "戻り値": "標準出力（失敗時は空）"}
def run_git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout if result.returncode == 0 else ""


# {"責務": "git diff --numstatの出力を、更新量の一覧にする", "引数": "text: numstatの出力", "戻り値": "Changeのリスト", "処理": "バイナリ（-）は数えない。機械生成の固定ファイルは除く"}
def parse_numstat(text: str) -> list[Change]:
    changes: list[Change] = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) != 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue  # バイナリや空行は数えない
        if parts[2].endswith(LOCK_SUFFIXES):
            continue
        changes.append(Change(parts[2], int(parts[0]), int(parts[1])))
    return changes


# {"責務": "未追跡ファイルを、全行追加の更新量として数える", "引数": "paths: 未追跡ファイルのパス", "戻り値": "Changeのリスト", "処理": "テキストとして読めないファイルは数えない"}
def untracked_changes(paths: list[str]) -> list[Change]:
    changes: list[Change] = []
    for path in paths:
        if path.endswith(LOCK_SUFFIXES):
            continue
        try:
            lines = (ROOT / path).read_text(encoding="utf-8").count("\n")
        except (OSError, UnicodeDecodeError):
            continue  # バイナリは数えない
        changes.append(Change(path, lines, 0, untracked=True))
    return changes


# {"責務": "設計書へ追加された行を集める", "引数": "changes: 更新量の一覧, base: 比較元", "戻り値": "追加行のリスト（先頭の+は除く）", "処理": "追跡済みはgit diffの+行、未追跡は全行"}
def design_added_lines(changes: list[Change], base: str) -> list[str]:
    lines: list[str] = []
    for change in changes:
        if not (change.path.startswith(DESIGN_PREFIX) and change.path.endswith(".md")):
            continue
        if change.untracked:
            lines += (ROOT / change.path).read_text(encoding="utf-8").splitlines()
            continue
        diff = run_git("diff", "--unified=0", base, "--", change.path)
        lines += [
            line[1:]
            for line in diff.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
    return lines


# {"責務": "更新量と記録から、PR前の判定を作る", "引数": "changes: 更新量の一覧, design_lines: 設計書へ追加された行", "戻り値": "判定のリスト（FAILがあれば失敗）"}
def judge(changes: list[Change], design_lines: list[str]) -> list[Finding]:
    total = sum(c.size for c in changes)
    findings: list[Finding] = []
    if total > HARD_LIMIT:
        findings.append(
            Finding("FAIL", f"更新量{total}行が上限{HARD_LIMIT}行を超えています。分割してください")
        )
    elif total > BUDGET:
        findings.append(
            Finding(
                "WARN",
                f"更新量{total}行が目安{BUDGET}行を超えています。理由をPR本文に書いてください",
            )
        )
    else:
        findings.append(Finding("OK", f"更新量{total}行（目安{BUDGET}行以内）"))

    code = [c for c in changes if c.path.startswith(CODE_PREFIXES)]
    if not code:
        findings.append(Finding("OK", "実装の変更がないため、設計と評価の確認は不要です"))
        return findings
    if not any(c.path.startswith(DESIGN_PREFIX) and c.path.endswith(".md") for c in changes):
        findings.append(
            Finding(
                "FAIL",
                "実装を変えたのに設計書（docs/developers/）が変わっていません。同じ差分で更新してください",
            )
        )
    tests = [c for c in changes if c.path.startswith("tests/")]
    has_evaluation = any(EVALUATION_HEADING.match(line) for line in design_lines)
    if tests or has_evaluation:
        findings.append(Finding("OK", "テストの追加または設計書の評価の記録があります"))
    else:
        findings.append(
            Finding(
                "FAIL",
                "評価の記録がありません。テストを足すか、設計書に「評価」の見出しで測定結果を書いてください",
            )
        )
    return findings


# {"責務": "origin/mainとの差分の全体を集める", "引数": "base: 比較元", "戻り値": "Changeのリスト（追跡済み＋未追跡）"}
def collect(base: str) -> list[Change]:
    tracked = parse_numstat(run_git("diff", "--numstat", "--no-renames", base))
    untracked = untracked_changes(
        run_git("ls-files", "--others", "--exclude-standard").splitlines()
    )
    return tracked + untracked


# {"責務": "予算の表示を作る", "引数": "changes: 更新量の一覧", "戻り値": "表示する文のリスト", "処理": "残りの行数を示し、次の小さな作業を同じPRへ足せるかを案内する"}
def budget_lines(changes: list[Change]) -> list[str]:
    used = sum(c.size for c in changes)
    remaining = BUDGET - used
    lines = [f"更新量 {used}行 / 目安 {BUDGET}行（ファイル {len(changes)}件）"]
    if remaining > 0:
        lines.append(f"残り約{remaining}行。関連する小さな作業をこのPRへ足せます")
    else:
        lines.append("目安に達しました。このPRを作成し、次の作業は別のPRにしてください")
    return lines


# {"責務": "コマンドを実行して結果を表示する", "引数": "argv: 引数（省略時は実行時の引数）", "戻り値": "終了コード（checkでFAILがあれば1）", "エラー": "origin/mainが無ければ案内して1"}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=["budget", "check"])
    ap.add_argument("--base", default="origin/main")
    args = ap.parse_args(argv)
    if not run_git("rev-parse", "--verify", "-q", args.base):
        print(f"{args.base}がありません。git fetch origin main を実行してください")
        return 1
    changes = collect(args.base)
    if args.command == "budget":
        print("\n".join(budget_lines(changes)))
        return 0
    findings = judge(changes, design_added_lines(changes, args.base))
    for finding in findings:
        print(f"{finding.level}: {finding.message}")
    return 1 if any(f.level == "FAIL" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
