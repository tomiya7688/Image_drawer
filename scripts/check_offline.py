"""image_drawer配下のPythonソースから通信系のimportと呼び出しを検出し、許可リストと照合する。"""

from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import dataclass
from pathlib import Path

# 通信に使えるモジュール。このプレフィックス（または完全一致）で検出する。
NETWORK_MODULES = (
    "urllib",
    "http",
    "socket",
    "ssl",
    "ftplib",
    "smtplib",
    "requests",
    "httpx",
    "aiohttp",
    "urllib3",
)
# 文字列の解析だけで通信しないモジュール。検出から外す。
NON_NETWORK_MODULES = ("urllib.parse",)
# 通信を開始する関数名（直接呼び出しと属性呼び出しの両方を見る）。
NETWORK_CALL_NAMES = frozenset({"urlopen", "urlretrieve", "create_connection", "getaddrinfo"})
# 外部コマンドで通信させる場合に見る、サブプロセス呼び出しとコマンド名。
SUBPROCESS_CALL_NAMES = frozenset({"run", "Popen", "call", "check_call", "check_output"})
NETWORK_COMMANDS = frozenset({"curl", "wget"})
# 既定の対象と許可リストの場所（リポジトリ直下からの相対パス）。
DEFAULT_SOURCE = "image_drawer"
DEFAULT_ALLOWLIST = "docs/developers/offline_allowlist.txt"


@dataclass(frozen=True)
class Hit:
    """検出1件分の位置と理由を保持する。"""

    # {
    #   責務: [検出箇所を1件表す不変の値],
    #   フィールド: {
    #     path: リポジトリ相対パス（スラッシュ区切り）,
    #     line: 行番号,
    #     kind: "import" または "call",
    #     detail: 検出したモジュール名または関数名
    #   }
    # }
    path: str
    line: int
    kind: str
    detail: str


def is_network_module(name: str) -> bool:
    """モジュール名が通信可能なモジュールかを判定する。

    {
      処理: [解析専用モジュールを除外し、通信系のプレフィックスと照合する],
      引数: {name: import対象のモジュール名},
      戻り値: "通信系なら True"
    }
    """
    # 解析専用モジュール（例: urllib.parse）は通信しないので先に除外する。
    if any(name == safe or name.startswith(safe + ".") for safe in NON_NETWORK_MODULES):
        return False
    return any(name == net or name.startswith(net + ".") for net in NETWORK_MODULES)


def find_hits_in_source(source: str, rel_path: str) -> list[Hit]:
    """Pythonソース文字列から通信系のimportと呼び出しを列挙する。

    {
      処理: [ASTを走査し、import文・関数呼び出し・外部コマンド呼び出しを記録する],
      引数: {
        source: Pythonソースの全文,
        rel_path: 結果に載せるリポジトリ相対パス
      },
      戻り値: "検出箇所のリスト（行番号順）",
      エラー: "構文エラーは SyntaxError をそのまま送出する"
    }
    """
    tree = ast.parse(source, filename=rel_path)
    hits: list[Hit] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if is_network_module(alias.name):
                    hits.append(Hit(rel_path, node.lineno, "import", alias.name))
        elif isinstance(node, ast.ImportFrom):
            # 相対importは同じパッケージ内なので対象外にする。
            module = node.module or ""
            if node.level == 0 and is_network_module(module):
                hits.append(Hit(rel_path, node.lineno, "import", module))
        elif isinstance(node, ast.Call):
            hits.extend(_call_hits(node, rel_path))
    return sorted(hits, key=lambda hit: (hit.line, hit.detail))


def _call_hits(node: ast.Call, rel_path: str) -> list[Hit]:
    """1つの呼び出し式が通信を開始するかを判定する。

    {
      処理: [関数名を照合し、サブプロセスの引数にcurl等の名前があれば検出する],
      引数: {
        node: 呼び出し式のASTノード,
        rel_path: 結果に載せるリポジトリ相対パス
      },
      戻り値: "検出した場合は要素1件のリスト、無ければ空リスト"
    }
    """
    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
    if name in NETWORK_CALL_NAMES:
        return [Hit(rel_path, node.lineno, "call", name)]
    if name in SUBPROCESS_CALL_NAMES:
        for arg in ast.walk(node):
            if isinstance(arg, ast.Constant) and arg.value in NETWORK_COMMANDS:
                return [Hit(rel_path, node.lineno, "call", f"{name}({arg.value})")]
    return []


def load_allowlist(path: Path) -> dict[str, str]:
    """許可リストを読み、パスと理由の対応を返す。

    {
      処理: [空行と#のコメントを飛ばし、1行目の先頭語をパス、残りを理由として読む],
      引数: {path: 許可リストのファイルパス（存在しなければ空の許可）},
      戻り値: "パス（スラッシュ区切り）をキー、理由を値とする辞書",
      エラー: "理由が無い行は ValueError を送出する"
    }
    """
    allowed: dict[str, str] = {}
    if not path.exists():
        return allowed
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            raise ValueError(f"{path}:{number} に理由がありません（形式: パス 理由）")
        allowed[parts[0].replace("\\", "/")] = parts[1]
    return allowed


def scan(root: Path, source: str, allowlist: dict[str, str]) -> tuple[list[Hit], list[Hit], int]:
    """対象フォルダのPythonファイルを走査し、許可リストで分類する。

    {
      処理: [source配下の.pyを列挙し、各ファイルの検出を許可・未許可に分ける],
      引数: {
        root: リポジトリのルートフォルダ,
        source: 走査するフォルダ（root からの相対パス）,
        allowlist: 許可パスと理由の辞書
      },
      戻り値: "(未許可の検出, 許可済みの検出, 走査したファイル数) の3要素タプル",
      エラー: "対象フォルダが無い場合は FileNotFoundError を送出する"
    }
    """
    base = root / source
    if not base.is_dir():
        raise FileNotFoundError(f"対象フォルダがありません: {base}")
    blocked: list[Hit] = []
    allowed: list[Hit] = []
    files = sorted(base.rglob("*.py"))
    for file in files:
        rel = file.relative_to(root).as_posix()
        for hit in find_hits_in_source(file.read_text(encoding="utf-8"), rel):
            (allowed if rel in allowlist else blocked).append(hit)
    return blocked, allowed, len(files)


def main(argv: list[str] | None = None) -> int:
    """コマンドライン引数を解釈し、検査結果を表示して終了コードを返す。

    {
      処理: [走査を行い、未許可の検出を一覧し、件数の要約を表示する],
      引数: {argv: コマンドライン引数（None なら sys.argv[1:]）},
      戻り値: "0は未許可の検出なし、1は未許可の検出あり、2は入力や許可リストの誤り"
    }
    """
    parser = argparse.ArgumentParser(description="通信系のimportと呼び出しを検出する")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--allowlist", default=DEFAULT_ALLOWLIST)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        allowlist = load_allowlist(root / args.allowlist)
        blocked, allowed, count = scan(root, args.source, allowlist)
    except (ValueError, FileNotFoundError, SyntaxError, UnicodeDecodeError) as error:
        print(f"[エラー] {error}")
        return 2
    for hit in blocked:
        print(f"[未許可] {hit.path}:{hit.line} {hit.kind} {hit.detail}")
    for hit in allowed:
        print(f"[許可] {hit.path}:{hit.line} {hit.kind} {hit.detail} 理由: {allowlist[hit.path]}")
    print(f"集計: 対象ファイル {count} 件、未許可 {len(blocked)} 件、許可済み {len(allowed)} 件")
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
