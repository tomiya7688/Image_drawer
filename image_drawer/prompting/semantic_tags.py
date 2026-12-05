"""意味の近さでタグを探す索引。英語の同義語・日本語の言い換えを、同じ意味のタグへ寄せる。

タグごとに複数の表層(タグ名・英語の別名・日本語訳)を持ち、問い合わせとのコサイン類似度の最大値でタグを選ぶ。
埋め込みは差し替え可能(Embedder)。確定は、閾値と、2位との差(余白)の両方を満たすときだけにする。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


# {
#   責務: [ Embedder: 文の並びを、L2正規化した埋め込み行列(行=文)にする契約 ]
# }
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> NDArray[np.float32]: ...


# {
#   責務: [ Candidate: 検索で得たタグ1件。タグ名・類似度・一致した表層 ]
# }
@dataclass(frozen=True)
class Candidate:
    tag: str
    score: float
    via: str


# {
#   責務: [ SemanticTagIndex: タグの表層の埋め込みを持ち、問い合わせに近いタグを返す ]
#   フィールド: [ _owners: 表層ごとのタグ名、_surfaces: 表層の文、_matrix: 表層の埋め込み(N, D) ]
# }
class SemanticTagIndex:
    def __init__(
        self,
        embedder: Embedder,
        entries: dict[str, list[str]],
        _prebuilt: tuple[list[str], list[str], NDArray[np.float32]] | None = None,
    ) -> None:
        self._embedder = embedder
        if _prebuilt is not None:
            self._owners, self._surfaces, self._matrix = _prebuilt
            return
        self._owners, self._surfaces = [], []
        for tag, texts in entries.items():
            for text in dict.fromkeys(texts):
                self._owners.append(tag)
                self._surfaces.append(text)
        self._matrix = embedder.embed(self._surfaces)

    # {
    #   責務: [ search: 問い合わせに近いタグを、タグごとの最大類似度の降順で返す ]
    #   引数: [ query: 検索語、k: 返す件数 ]
    #   戻り値: [ candidates: Candidateの並び ]
    # }
    def search(self, query: str, k: int = 5) -> list[Candidate]:
        scores = self._matrix @ self._embedder.embed([query])[0]
        best: dict[str, tuple[float, int]] = {}
        for i in np.argsort(-scores)[: k * 8]:  # 表層が複数あるので多めに見て、タグで束ねる
            tag = self._owners[i]
            if tag not in best:
                best[tag] = (float(scores[i]), int(i))
            if len(best) == k:
                break
        return [Candidate(t, s, self._surfaces[i]) for t, (s, i) in best.items()]

    # {
    #   責務: [ best: 閾値と2位との余白を満たすときだけ、最良のタグを返す ]
    #   引数: [ query: 検索語、threshold: 最低の類似度、margin: 2位との最低の差 ]
    #   戻り値: [ candidate: 確定できればCandidate、できなければNone ]
    # }
    def best(self, query: str, threshold: float = 0.8, margin: float = 0.02) -> Candidate | None:
        found = self.search(query, k=2)
        if not found or found[0].score < threshold:
            return None
        if len(found) > 1 and found[0].score - found[1].score < margin:
            return None
        return found[0]

    # {
    #   責務: [ save / load: 表層と埋め込みをnpzへ保存・読込する(索引の再構築を避ける) ]
    # }
    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            owners=np.array(self._owners),
            surfaces=np.array(self._surfaces),
            matrix=self._matrix,
        )

    @classmethod
    def load(cls, path: Path, embedder: Embedder) -> SemanticTagIndex:
        data = np.load(path)
        prebuilt = (
            [str(x) for x in data["owners"]],
            [str(x) for x in data["surfaces"]],
            data["matrix"],
        )
        return cls(embedder, {}, _prebuilt=prebuilt)
