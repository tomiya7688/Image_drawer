#!/bin/bash
# クラウドセッション専用の環境準備。ローカルでは何もしない。
set -euo pipefail

if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-.}"

# tkinter(GUIテストに必要)。システムのPython 3.12用パッケージだけを足す
if ! /usr/bin/python3.12 -c "import tkinter" >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y -qq python3-tk
fi

# 3.12のvenvを作る(システムの3.13にはtkinterが無いため)
if [ ! -x .venv/bin/python ]; then
  /usr/bin/python3.12 -m venv --system-site-packages .venv
fi

# 依存定義が変わったときだけ入れ直す
hashes=.venv/.session-start.sha256
if ! sha256sum --check --status "$hashes" 2>/dev/null; then
  rm -f "$hashes"
  .venv/bin/python -m pip install -q -e ".[dev,tagger,text-encoder]"
  sha256sum .claude/hooks/session-start.sh pyproject.toml > "$hashes"
fi
