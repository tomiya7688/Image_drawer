"""処理の完了を利用者へ知らせる（F23）。画面の状態行は画面側が更新し、ここは完了音だけを鳴らす。

標準ライブラリだけを使う（winsound）。Windowsのトースト通知は使わない。
"""

from __future__ import annotations

import logging
import sys

LOGGER = logging.getLogger(__name__)

# 完了音の既定値。True のときだけ鳴らす（利用者が音を切る設定の仕組みは未実装のため、ここで定める）
NOTICE_SOUND_ENABLED = True


# {
#   責務: [ completion_text: 完了時に利用者へ見せる日本語の文を作る ]
#   引数: [ count: 生成できた行動の件数 ]
#   戻り値: [ text: 「完了しました（○件）」の形の文 ]
# }
def completion_text(count: int) -> str:
    return f"完了しました（{count}件）"


# {
#   責務: [ notify_completion: 完了を知らせる。音を鳴らし、失敗は記録して握りつぶす ]
#   処理: [
#     1: sound_enabled が偽、またはWindows以外なら何もしない
#     2: winsound.MessageBeep で完了音を鳴らす（非同期で戻る）
#     3: 例外は logger に記録し、処理結果を変えないよう呼び出し側へ返さない
#   ]
#   引数: [
#     count: 生成できた件数（文の作成に使う。音では使わない）,
#     sound_enabled: 完了音を鳴らすか（既定は NOTICE_SOUND_ENABLED）
#   ]
#   戻り値: [ notified: 完了音を鳴らせた場合 True。鳴らさなかった・失敗した場合 False ]
#   副作用: [ 完了音を1回鳴らす ]
# }
def notify_completion(count: int, *, sound_enabled: bool = NOTICE_SOUND_ENABLED) -> bool:
    if not sound_enabled or sys.platform != "win32":
        return False
    try:
        import winsound

        winsound.MessageBeep(winsound.MB_OK)
    except Exception:  # 通知の失敗で生成結果を失わないよう、記録だけして戻る
        LOGGER.exception("完了音の再生に失敗（%s）", completion_text(count))
        return False
    return True
