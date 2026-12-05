"""クラウド用hookが、手元の作業を止めず、クラウドでは検査を続けることを確かめる。"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parent.parent / ".claude" / "hooks"
LOCAL = "E:" + "/projects/worktrees/x/repo"  # 手元の作業場所の形
KEY = "gh" + "p_" + "a" * 20  # 秘密の形をした作り物


# {
#   "責務": "run: hookを別プロセスで動かし、終了コードと標準出力を返す",
#   "処理": ["環境変数 CLAUDE_CODE_REMOTE を指定の状態にする", "入力JSONをUTF-8で渡す"],
#   "引数": {"hook": "ファイル名", "payload": "入力", "cloud": "クラウドとして動かすならTrue"},
#   "戻り値": {"result": "(終了コード, 標準出力のbytes)"}
# }
def run(hook: str, payload: dict, cloud: bool) -> tuple[int, bytes]:
    env = dict(os.environ)
    env.pop("CLAUDE_CODE_REMOTE", None)
    env.pop("CLOUD_GUARD_BLOCK_TEXT", None)
    if cloud:
        env["CLAUDE_CODE_REMOTE"] = "true"
    raw = json.dumps(payload).encode("utf-8")
    done = subprocess.run(
        [sys.executable, str(HOOKS / hook)], input=raw, env=env, capture_output=True
    )
    return done.returncode, done.stdout


@pytest.mark.parametrize(
    ("tool", "tool_input"),
    [
        ("mcp__codegraph__codegraph_explore", {"query": "replay", "projectPath": LOCAL}),
        ("Bash", {"command": f"gh pr comment 1 --body-file {LOCAL}/body.md"}),
        ("Bash", {"command": f"git commit -m 'see {LOCAL}'"}),
    ],
)
# {
#   "責務": "test_local_path_is_checked_only_in_cloud: 手元のパスを含む呼び出しは手元で通し、クラウドで拒否する",
#   "処理": ["両方の環境でguardを動かして終了コードを比べる"],
#   "引数": {"tool": "ツール名", "tool_input": "ツール入力"},
#   "戻り値": []
# }
def test_local_path_is_checked_only_in_cloud(tool: str, tool_input: dict) -> None:
    payload = {"tool_name": tool, "tool_input": tool_input}
    assert run("guard_cloud.py", payload, cloud=False)[0] == 0
    assert run("guard_cloud.py", payload, cloud=True)[0] == 2


@pytest.mark.parametrize("cloud", [False, True])
# {
#   "責務": "test_secret_is_refused_everywhere: 秘密の形の文字列を含むcommitはどちらの環境でも拒否する",
#   "処理": ["guardの終了コードを確かめる"],
#   "引数": {"cloud": "クラウドとして動かすか"},
#   "戻り値": []
# }
def test_secret_is_refused_everywhere(cloud: bool) -> None:
    payload = {"tool_name": "Bash", "tool_input": {"command": f"git commit -m {KEY}"}}
    assert run("guard_cloud.py", payload, cloud)[0] == 2


# {
#   "責務": "test_next_word_is_expanded_only_in_cloud: 「次」の読み替えは手元では出さない",
#   "処理": ["両方の環境でpromptのhookを動かして出力を比べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_next_word_is_expanded_only_in_cloud() -> None:
    assert run("prompt_cloud.py", {"prompt": "次"}, cloud=False) == (0, b"")
    code, output = run("prompt_cloud.py", {"prompt": "次"}, cloud=True)
    assert code == 0 and b"additionalContext" in output
