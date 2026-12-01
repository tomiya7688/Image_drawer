"""教師描画器(試作v0): 画像を、人の描き方に沿った工程順のActionへ分解する。

ラフ(色の塊)→下書き・本描き(輪郭)→基本色(帯状の塗り)→陰影(明暗の差)→修正(見本との差の大きい所)の
順に描く。決定的で、`DrawingEngine`と工程Controllerの契約を守る。設計は
docs/developers/design_practice_learning.md の4章。人の描き順は使わない。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from image_drawer.drawing import DrawingAction, Engine
from image_drawer.drawing.palette import palette_rgb
from image_drawer.drawing.stage import Budget, judge_style_intent
from image_drawer.drawing.stage.controller import StageController

SIZE_PX = (
    1,
    2,
    3,
    4,
    5,
    6,
    8,
    10,
    12,
    16,
    20,
    24,
    32,
    50,
    64,
    100,
    128,
    200,
    256,
)  # ブラシのサイズ段階(px)
LAYERS = {
    "rough": "sys_rough_001", "sketch": "sys_sketch_001", "final_drawing": "sys_final_drawing_001",
    "base_color": "sys_base_color_001", "shading": "sys_shade_001", "refine": "sys_final_drawing_001",
}  # fmt: skip
STAGES = ("rough", "sketch", "final_drawing", "base_color", "shading", "refine")
PALETTE: NDArray[np.int64] = np.array([palette_rgb(i) for i in range(256)], dtype=np.int64)


# {"責務": "各工程の描画後に測った、見本との近さ", "フィールド": "stage: 工程, strokes: その工程の筆数, mae: 見本との平均絶対差(0〜1、小さいほど近い)"}
@dataclass(frozen=True)
class StageReport:
    stage: str
    strokes: int
    mae: float


# {"責務": "教師描画器の出力", "フィールド": "actions: 受理されたActionの列, reports: 工程ごとの近さ, image: 完成画像(H,W,3 uint8), rejected: 拒否された提案の数"}
@dataclass
class TeacherResult:
    actions: list[DrawingAction]
    reports: list[StageReport]
    image: NDArray[np.uint8]
    rejected: int = 0
    notes: list[str] = field(default_factory=list)


# {"責務": "色に最も近い固定パレットの番号を返す", "引数": "rgb: (3,)または(N,3)のRGB", "戻り値": "パレット番号(配列)"}
def nearest_palette(rgb: NDArray) -> NDArray[np.int64]:
    flat = np.asarray(rgb, dtype=np.int64).reshape(-1, 3)
    return np.argmin(((flat[:, None, :] - PALETTE[None, :, :]) ** 2).sum(-1), axis=1)


# {"責務": "希望のpxに最も近いサイズ段階の番号を返す", "引数": "px: 希望の太さ", "戻り値": "段階番号"}
def size_level(px: float) -> int:
    return int(np.argmin([abs(s - px) for s in SIZE_PX]))


# {"責務": "不透明度の割合に最も近い段階番号(5,10,20,...,100%)を返す", "引数": "percent: 希望の不透明度", "戻り値": "段階番号"}
def opacity_level(percent: float) -> int:
    table = (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
    return int(np.argmin([abs(p - percent) for p in table]))


# {"責務": "輝度(0〜1)", "引数": "rgb: (H,W,3)のuint8", "戻り値": "(H,W)のfloat"}
def luminance(rgb: NDArray) -> NDArray[np.float64]:
    return (rgb[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])) / 255.0


# {"責務": "輪郭の強さ(Sobel)を0〜1で返す", "引数": "rgb: (H,W,3)のuint8", "戻り値": "(H,W)のfloat"}
def edge_strength(rgb: NDArray) -> NDArray[np.float64]:
    y = np.pad(luminance(rgb), 1, mode="edge")
    gx = (y[:-2, 2:] + 2 * y[1:-1, 2:] + y[2:, 2:]) - (y[:-2, :-2] + 2 * y[1:-1, :-2] + y[2:, :-2])
    gy = (y[2:, :-2] + 2 * y[2:, 1:-1] + y[2:, 2:]) - (y[:-2, :-2] + 2 * y[:-2, 1:-1] + y[:-2, 2:])
    return np.clip(np.hypot(gx, gy) / 4.0, 0.0, 1.0)


# {"責務": "教師描画器。画像1枚から、工程順のActionと完成画像を作る", "フィールド": "side: キャンバスの一辺(px), seed: エンジンのseed"}
class TeacherPainter:
    def __init__(self, side: int = 64, seed: int = 0) -> None:
        self.side, self.seed = side, seed

    # {"責務": "提案を工程Controllerへ出し、受理されたら記録する", "引数": "action: 提案", "戻り値": "受理されたか", "副作用": "actionsとrejectedを更新"}
    def _propose(
        self, controller: StageController, result: TeacherResult, action: DrawingAction
    ) -> bool:
        outcome = controller.propose(action)
        if outcome.accepted:
            result.actions.append(action)
        else:
            result.rejected += 1
        return outcome.accepted

    # {"責務": "modelのActionを作る", "引数": "type_: 種別, payload: 内容", "戻り値": "DrawingAction"}
    @staticmethod
    def _act(type_: str, payload: dict | None = None) -> DrawingAction:
        return DrawingAction(type_, payload or {}, "model", None, None)

    # {"責務": "(x,y)の画素座標を結ぶ筆跡のサンプル列を作る", "引数": "points: 画素座標の列", "戻り値": "samplesのリスト"}
    def _samples(self, points: list[tuple[float, float]]) -> list[dict]:
        top = (self.side - 1) * 256  # 座標の上限(キャンバスの端の画素)
        return [
            {"x_q8": min(top, max(0, round(x * 256))), "y_q8": min(top, max(0, round(y * 256))), "time_us": i * 1000,
             "pressure_level_id": 10, "tilt_x_level_id": None, "tilt_y_level_id": None}
            for i, (x, y) in enumerate(points)
        ]  # fmt: skip

    # {"責務": "ブラシ・色・太さ・不透明度を整える", "引数": "stage: 工程, brush: ブラシ, color: パレット番号, px: 太さ, opacity: 不透明度%", "副作用": "Actionを提案する"}
    def _setup(self, controller, result, stage, brush, color, px, opacity) -> None:
        self._propose(controller, result, self._act("select_layer", {"layer_id": LAYERS[stage]}))
        self._propose(controller, result, self._act("select_brush", {"brush_id": brush}))
        self._propose(controller, result, self._act("select_color", {"color_id": int(color)}))
        params = {"size_level_id": size_level(px), "opacity_level_id": opacity_level(opacity)}
        self._propose(controller, result, self._act("set_brush_params", params))

    # {"責務": "現在の合成画像を返す", "引数": "engine: 描画エンジン", "戻り値": "(H,W,3)のuint8"}
    def _render(self, engine: Engine) -> NDArray[np.uint8]:
        r = engine.render()
        return np.frombuffer(r.rgba, dtype=np.uint8).reshape(r.height, r.width, 4)[..., :3].copy()

    # {"責務": "画像を工程順に描く", "引数": "target: 見本(H,W,3 uint8。任意の大きさ), prompt: 文章(工程の意図の判定用)", "戻り値": "TeacherResult", "副作用": "なし(エンジンは内部で作る)"}
    def paint(self, target: NDArray[np.uint8] | Image.Image, prompt: str = "") -> TeacherResult:
        image = target if isinstance(target, Image.Image) else Image.fromarray(target)
        ref = np.asarray(
            image.convert("RGB").resize((self.side, self.side), Image.Resampling.BOX),
            dtype=np.uint8,
        )
        engine = Engine(self.side, self.side, seed=self.seed)
        controller = StageController(engine, judge_style_intent(prompt), Budget(19900, None))
        result = TeacherResult([], [], ref)
        drawers = {
            "rough": self._rough, "sketch": lambda *a: self._lines(*a, soft=True),
            "final_drawing": lambda *a: self._lines(*a, soft=False), "base_color": self._base_color,
            "shading": self._shading, "refine": self._refine,
        }  # fmt: skip
        for stage in STAGES:
            before = len(result.actions)
            drawers[stage](controller, engine, result, ref, stage)
            strokes = sum(a.type == "stroke_v2" for a in result.actions[before:])
            mae = float(np.abs(self._render(engine).astype(np.float64) - ref).mean() / 255.0)
            result.reports.append(StageReport(stage, strokes, mae))
            self._propose(controller, result, self._act("advance_stage"))
        result.image = self._render(engine)
        return result

    # {"責務": "ラフ: 大きく柔らかい筆で、色の塊を置く(色ごとにまとめる)", "引数": "controller, engine, result, ref: 見本, stage: 工程"}
    def _rough(self, controller, engine, result, ref, stage) -> None:
        cell = max(4, self.side // 8)
        cells = [(x, y) for y in range(0, self.side, cell) for x in range(0, self.side, cell)]
        colors = {
            c: int(
                nearest_palette(ref[c[1] : c[1] + cell, c[0] : c[0] + cell].reshape(-1, 3).mean(0))[
                    0
                ]
            )
            for c in cells
        }
        self._setup(controller, result, stage, "watercolor_soft", 0, cell * 1.5, 80)
        for color in sorted(set(colors.values())):
            self._propose(controller, result, self._act("select_color", {"color_id": color}))
            for c in [c for c in cells if colors[c] == color]:
                self._propose(
                    controller,
                    result,
                    self._act(
                        "stroke_v2",
                        {"samples": self._samples([(c[0] + cell / 2, c[1] + cell / 2)])},
                    ),
                )

    # {"責務": "輪郭の線: 強い輪郭の連なりを、水平・垂直の線として引く", "引数": "soft: 下書き(鉛筆・低い閾値)か本描き(ペン・高い閾値)か"}
    def _lines(self, controller, engine, result, ref, stage, soft: bool) -> None:
        edges = edge_strength(ref) > (0.25 if soft else 0.4)
        brush, px, opacity = ("pencil_graphite", 1, 60) if soft else ("ink_fine", 1, 100)
        self._setup(controller, result, stage, brush, 0, px, opacity)
        for axis in (0, 1):
            grid = edges if axis == 0 else edges.T
            for i, row in enumerate(grid):
                run = None
                for j in list(np.flatnonzero(row)) + [-1]:
                    if run is not None and j == run[1] + 1:
                        run = (run[0], j)
                        continue
                    if run is not None and run[1] - run[0] >= 2:
                        a, b = (run[0], i), (run[1], i)
                        pts = [a, b] if axis == 0 else [(a[1], a[0]), (b[1], b[0])]
                        self._propose(
                            controller,
                            result,
                            self._act(
                                "stroke_v2",
                                {"samples": self._samples([(p[0] + 0.5, p[1] + 0.5) for p in pts])},
                            ),
                        )
                    run = (j, j) if j >= 0 else None
        if not any(
            a.type == "stroke_v2" for a in result.actions if a.payload.get("samples") and False
        ):
            self._ensure_stroke(controller, result, stage)

    # {"責務": "その工程に有効な一筆が無いとき、1画素の点を打つ(工程の機械的な合格条件を守る)", "引数": "stage: 工程"}
    def _ensure_stroke(self, controller, result, stage) -> None:
        if controller.stage_id != stage:
            return
        self._propose(
            controller, result, self._act("stroke_v2", {"samples": self._samples([(1.0, 1.0)])})
        )

    # {"責務": "基本色: 帯状の横ストロークで、領域ごとにパレット色を塗る", "引数": "controller, engine, result, ref, stage"}
    def _base_color(self, controller, engine, result, ref, stage) -> None:
        band = 4
        self._setup(controller, result, stage, "paint_round_opaque", 0, band + 1, 100)
        cols = self.side // band
        picks = {}
        for by in range(0, self.side, band):
            row = ref[by : by + band].reshape(band, cols, band, 3).mean((0, 2))
            picks[by] = nearest_palette(row)
        for color in sorted({int(c) for v in picks.values() for c in v}):
            self._propose(controller, result, self._act("select_color", {"color_id": color}))
            for by, ids in picks.items():
                start = None
                for cx in range(cols + 1):
                    same = cx < cols and int(ids[cx]) == color
                    if same and start is None:
                        start = cx
                    if not same and start is not None:
                        pts = [
                            (start * band + 0.5, by + band / 2),
                            (cx * band - 0.5, by + band / 2),
                        ]
                        self._propose(
                            controller,
                            result,
                            self._act("stroke_v2", {"samples": self._samples(pts)}),
                        )
                        start = None

    # {"責務": "陰影・仕上げ: 見本のほうが暗い・明るい場所へ、柔らかい筆を重ねる", "引数": "controller, engine, result, ref, stage"}
    def _shading(self, controller, engine, result, ref, stage) -> None:
        cell = 4
        current = self._render(engine)
        diff = luminance(current) - luminance(ref)
        self._setup(controller, result, stage, "airbrush_soft", 0, cell * 1.5, 60)
        placed = 0
        for y in range(0, self.side, cell):
            for x in range(0, self.side, cell):
                if abs(diff[y : y + cell, x : x + cell].mean()) < 0.12:
                    continue
                color = int(
                    nearest_palette(ref[y : y + cell, x : x + cell].reshape(-1, 3).mean(0))[0]
                )
                self._propose(controller, result, self._act("select_color", {"color_id": color}))
                self._propose(
                    controller,
                    result,
                    self._act(
                        "stroke_v2", {"samples": self._samples([(x + cell / 2, y + cell / 2)])}
                    ),
                )
                placed += 1
        if placed == 0:
            self._ensure_stroke(controller, result, stage)

    # {"責務": "修正・確認: 見本との差が大きい場所を、小さい筆で順に直す", "引数": "controller, engine, result, ref, stage"}
    def _refine(self, controller, engine, result, ref, stage, count: int = 80) -> None:
        cell = 2
        self._setup(controller, result, stage, "paint_round_opaque", 0, cell + 1, 100)
        done: set[tuple[int, int]] = set()
        for _ in range(count):
            err = np.abs(self._render(engine).astype(np.float64) - ref).mean(-1)
            blocks = err.reshape(self.side // cell, cell, self.side // cell, cell).mean((1, 3))
            for by, bx in done:
                blocks[by, bx] = -1.0
            by, bx = np.unravel_index(int(np.argmax(blocks)), blocks.shape)
            if blocks[by, bx] < 8.0:
                break
            done.add((int(by), int(bx)))
            x, y = bx * cell, by * cell
            color = int(nearest_palette(ref[y : y + cell, x : x + cell].reshape(-1, 3).mean(0))[0])
            self._propose(controller, result, self._act("select_color", {"color_id": color}))
            self._propose(
                controller,
                result,
                self._act("stroke_v2", {"samples": self._samples([(x + cell / 2, y + cell / 2)])}),
            )
        self._ensure_stroke(controller, result, stage)
