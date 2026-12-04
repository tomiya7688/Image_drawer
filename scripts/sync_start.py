"""作業開始時にクラウドとローカルのGit状態を揃える。標準ライブラリだけで動く。

fetchし、作業ツリーが綺麗で追従だけで済む場合に限り、自分のブランチを早送りする。
破壊的な操作(reset・強制push・stash・ブランチ削除)はしない。結果は短い文で表示する。
"""

from __future__ import annotations

import subprocess
import sys


# {"責務": "gitコマンドを実行する", "引数": "args: gitの引数, timeout: 秒", "戻り値": "(終了コード, 標準出力の文字列)", "エラー": "起動失敗・タイムアウトは(127, 理由)を返す"}
def git(*args: str, timeout: int = 60) -> tuple[int, str]:
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)
    return r.returncode, (r.stdout or r.stderr).strip()


# {"責務": "revの間の差分コミット数を返す", "引数": "spec: 'A..B'形式", "戻り値": "コミット数。取得できなければNone"}
def count(spec: str) -> int | None:
    code, out = git("rev-list", "--count", spec)
    return int(out) if code == 0 and out.isdigit() else None


# {"責務": "同期を実行して結果を表示する", "戻り値": "常に0(同期できなくても作業は止めない)", "副作用": "fetchと、条件を満たす場合のみ早送りmerge"}
def main() -> int:
    if git("rev-parse", "--is-inside-work-tree")[0] != 0:
        print("sync: gitリポジトリではありません")
        return 0
    code, out = git("fetch", "--quiet", "origin")
    if code != 0:
        print(f"sync: fetchできませんでした({out[:120]})。ネットワークや認証を確認してください")
        return 0
    _, branch = git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = bool(git("status", "--porcelain")[1])
    lines = [f"sync: ブランチ {branch}" + ("(未コミットの変更あり)" if dirty else "")]

    up_code, upstream = git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    if up_code == 0:
        behind, ahead = count(f"HEAD..{upstream}"), count(f"{upstream}..HEAD")
        if behind and ahead:
            lines.append(
                f"  {upstream}と分岐しています(遅れ{behind}・先行{ahead})。mergeして統合してください"
            )
        elif behind and dirty:
            lines.append(
                f"  {upstream}より{behind}件遅れていますが、未コミットの変更があるため進めません"
            )
        elif behind:
            m_code, _ = git("merge", "--ff-only", "--quiet", upstream)
            lines.append(
                f"  {upstream}へ{behind}件を取り込みました"
                if m_code == 0
                else "  早送りに失敗しました"
            )
        elif ahead:
            lines.append(f"  未pushのコミットが{ahead}件あります")
        else:
            lines.append("  リモートと一致しています")
    else:
        lines.append("  上流ブランチ未設定(初回は git push -u origin <ブランチ>)")

    if branch != "main":
        behind_main = count("HEAD..origin/main")
        if behind_main:
            lines.append(
                f"  origin/mainより{behind_main}件遅れています。作業前にmainを取り込んでください"
            )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
