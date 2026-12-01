"""prompt_normalizerと、generate_episodeのprompt_transformのテスト。"""

from image_drawer.prompting.prompt_normalizer import make_transform, normalize_prompt
from image_drawer.prompting.tag_resolver import TagResolver


def _resolver() -> TagResolver:
    vocab = {"1girl", "smile", "red_ribbon", "long_hair"}
    return TagResolver(vocab, {}, {"笑顔": ("smile",)}, None)


def test_japanese_to_tags():
    assert normalize_prompt("笑顔", _resolver()) == "smile"


def test_english_tags_are_joined_like_training():
    text = normalize_prompt("1girl, smile", _resolver())
    assert text == "1girl, smile"


def test_unresolved_keeps_original():
    assert normalize_prompt("ぬるぽ", _resolver()) == "ぬるぽ"


def test_make_transform_is_callable():
    assert make_transform(_resolver())("笑顔") == "smile"


def test_generate_episode_passes_transformed_prompt_but_keeps_original():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from inference_helpers import SIDE, ScriptedSession, complete_actions

    from image_drawer.inference import LoadedPolicy, PolicyRegistry
    from image_drawer.inference.session import DrawRequest, generate_episode

    seen: list[str] = []

    def open_session(prompt, seed):
        seen.append(prompt)
        return ScriptedSession(complete_actions())

    registry = PolicyRegistry()
    registry.register(LoadedPolicy("p", "t", False, "", (SIDE, SIDE), open_session))
    request = DrawRequest("笑顔", "p", width=SIDE, height=SIDE)
    outcome = generate_episode(request, registry, prompt_transform=make_transform(_resolver()))
    assert seen == ["smile"]
    assert outcome.episode is not None and outcome.episode.prompt == "笑顔"
