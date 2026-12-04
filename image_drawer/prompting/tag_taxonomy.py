"""タグ(Danbooru系の語彙)を、学習用promptの区分に分ける決定的な規則。

PixAI・WDのタグは1万語を超え、1語ずつの手分類はできない。語(トークン)と句の一致で分け、
どの規則にも当たらないものは「general」に残す(誤って別の区分へ入れるより安全)。
照合は空白区切りの語単位で行い、「hairband」が「hair」に当たるような部分文字列の誤判定を避ける。
"""

from __future__ import annotations

import re

TAXONOMY_VERSION = "tag-taxonomy-v1"  # 規則を変えたら上げる(抽出結果のキャッシュ鍵に入る)

# promptに並べる順と、日本語の見出し
CATEGORY_ORDER = (
    "person",
    "hair",
    "face",
    "body",
    "clothes",
    "expression",
    "pose",
    "composition",
    "camera",
    "building",
    "background",
    "situation",
    "style",
    "general",
)
CATEGORY_LABELS = {
    "person": "人物",
    "hair": "髪",
    "face": "顔",
    "body": "年齢・体格",
    "clothes": "服装",
    "expression": "表情",
    "pose": "ポーズ",
    "composition": "構図",
    "camera": "カメラ",
    "building": "建物",
    "background": "背景",
    "situation": "状況",
    "style": "絵柄",
    "general": "その他",
}
TAXONOMY_CATEGORIES = (frozenset(CATEGORY_ORDER) - {"general"}) | {"meta"}

_STYLE_SUFFIX = re.compile(r"\((style|medium)\)$")


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# 各規則: (区分, 完全一致する句, 含まれていれば当たる語, 含まれていれば当たる句(2語以上))
# 上にあるほど優先する。服装の小物(hair ribbonなど)は、髪より先に服装へ入れる。
_RULES: tuple[tuple[str, frozenset[str], frozenset[str], tuple[str, ...]], ...] = (
    (
        "meta",
        frozenset(),
        _words("watermark signature username commentary translated translation logo"),
        (
            "artist name",
            "character name",
            "copyright name",
            "english text",
            "dated",
            "speech bubble",
            "web address",
            "text focus",
            "qr code",
            "twitter username",
            "pixiv id",
            "content rating",
        ),
    ),
    (
        "person",
        _words(
            "solo 1girl 2girls 3girls 4girls 5girls 6+girls 1boy 2boys 3boys 4boys 5boys 6+boys "
            "1other 2others multiple girls boys others no humans solo focus couple group"
        )
        | frozenset({"multiple girls", "multiple boys", "no humans", "solo focus"}),
        frozenset(),
        ("multiple girls", "multiple boys", "no humans"),
    ),
    (
        "camera",
        frozenset(),
        _words(
            "blurry pov bokeh fisheye foreshortening perspective flare aberration grain overexposure "
            "underexposure"
        ),
        (
            "from above",
            "from below",
            "from side",
            "from behind",
            "from front",
            "dutch angle",
            "wide angle",
            "depth of field",
            "motion blur",
            "lens flare",
            "chromatic aberration",
            "blurry foreground",
            "vanishing point",
            "film grain",
            "sideways glance",
            "high angle",
            "low angle",
            "bird's eye",
            "worm's eye",
            "straight-on",
            "three quarter view",
            "tilt shift",
        ),
    ),
    (
        "composition",
        frozenset(),
        _words("portrait cropped bust centered symmetry letterboxed pillarboxed"),
        (
            "upper body",
            "full body",
            "lower body",
            "cowboy shot",
            "close-up",
            "head out of frame",
            "out of frame",
            "wide shot",
            "face focus",
            "foot focus",
            "hand focus",
            "breast focus",
            "ass focus",
            "multiple views",
            "split screen",
            "negative space",
            "copy space",
            "head only",
            "eye focus",
            "from outside",
            "profile",
            "border",
            "white border",
            "reference sheet",
            "turnaround",
            "split-screen",
            "straight-on",
        ),
    ),
    (
        "style",
        frozenset(),
        _words(
            "monochrome greyscale sepia chibi lineart sketch pixel photorealistic "
            "watercolor comic manga 4koma vaporwave"
        ),
        (
            "traditional media",
            "official art",
            "anime coloring",
            "partially colored",
            "limited palette",
            "flat color",
            "cel shading",
            "ligne claire",
            "ink wash",
            "oil painting",
            "colored pencil",
            "pixel art",
            "paper texture",
            "soft focus",
            "spot color",
            "high contrast",
            "muted color",
            "pastel colors",
            "gradient",
            "line art",
            "art nouveau",
            "ukiyo-e",
            "sumi-e",
            "no lineart",
        ),
    ),
    (
        "clothes",
        frozenset(),
        _words(
            "dress shirt skirt pants shorts jacket coat uniform hoodie sweater socks thighhighs "
            "pantyhose stockings shoes boots gloves hat cap ribbon bow bowtie necktie tie scarf "
            "belt apron bikini swimsuit bodysuit leotard kimono yukata cape cloak hood armor "
            "choker necklace earrings earring jewelry glasses sunglasses mask bag backpack "
            "headphones headband hairband hairclip ornament sleeves sleeveless bra panties "
            "underwear lingerie collar serafuku maid vest cardigan blazer suit camisole "
            "barefoot frills strapless halterneck neckerchief ascot capelet beret sash highleg "
            "cuffs sneakers buttons nude bottomless topless bandages bandage corset gown robe crown tiara veil bracelet ring watch pendant "
            "sandals slippers loafers heels footwear legwear thighlet garter suspenders "
            "shawl poncho overalls jeans leggings tights trousers sarong tunic miniskirt "
            "turtleneck topwear bottomwear clothes clothing outfit costume swimwear sailor "
            "hakama obi fundoshi pelvic curtain loincloth pasties bandeau brooch badge "
            "eyepatch monocle blindfold hairpin hair-pin barrette scrunchie hairpin "
            "tabi geta kneehighs socks leg warmers wristband armband glove"
        ),
        (
            "hair ornament",
            "hair ribbon",
            "hair bow",
            "hair flower",
            "hair bell",
            "hair tie",
            "hair scrunchie",
            "hair stick",
            "hair rings",
            "hair pin",
            "crop top",
            "tank top",
            "bare shoulders",
            "off shoulder",
            "detached sleeves",
            "see-through",
            "cat ear headphones",
            "animal ear headphones",
            "witch hat",
            "school uniform",
            "wide sleeves",
            "frilled",
            "ribbon-trimmed",
            "lace-trimmed",
            "fur trim",
            "high heels",
            "arm warmers",
            "leg warmers",
            "fingerless gloves",
            "elbow gloves",
            "no bra",
            "no panties",
            "no pants",
            "covered nipples",
            "open clothes",
            "open shirt",
            "open jacket",
            "unbuttoned",
            "pleated skirt",
            "plaid skirt",
            "side-tie",
            "waist apron",
            "mini hat",
            "top hat",
            "sun hat",
            "cat ears hat",
        ),
    ),
    (
        "hair",
        frozenset(),
        _words(
            "hair ahoge bangs twintails ponytail braid braids bun sidelocks hime cut bob "
            "hairstyle pigtails drills drill curls curly updo mohawk undercut afro bald"
        ),
        (
            "two side up",
            "one side up",
            "hime cut",
            "bob cut",
            "crossed bangs",
            "twin braids",
            "side ponytail",
            "low twintails",
        ),
    ),
    (
        "expression",
        _words(
            "trembling smile grin laughing crying tears angry sad blush embarrassed surprised scared "
            "expressionless serious smirk pout frown happy annoyed nervous shy worried "
            "disgust drunk sleepy tired excited determined jitome tsundere yandere "
            ":d :o :3 ;) :) :( :< >:( ;d :p ;p ^^ ^_^ o_o @_@ x_x"
        ),
        _words("smile smiling grin laugh crying tears blush wink winking sweat sweatdrop"),
        (
            "flying sweatdrops",
            "open mouth",
            "closed mouth",
            "closed eyes",
            "half-closed eyes",
            "one eye closed",
            "looking at viewer",
            "looking away",
            "looking back",
            "looking to the side",
            "looking up",
            "looking down",
            "looking at another",
            "looking afar",
            "looking ahead",
            "looking at phone",
            "looking at hand",
            "eye contact",
            "parted lips",
            "tongue out",
            "nose blush",
            "wide-eyed",
            "light smile",
            "evil smile",
            "seductive smile",
            "crazy smile",
            "head tilt",
            "sticking out tongue",
            "naughty face",
            "ahegao",
            "glaring",
            "gloom",
            "teary eyes",
            "furrowed brow",
            "raised eyebrow",
            "cheek bulge",
            "puffy cheeks",
            "biting lip",
            "clenched teeth",
            "gritted teeth",
            "no expression",
            "blank eyes",
            "empty eyes",
            "heart-shaped pupils",
            "spiral eyes",
            "constricted pupils",
            "slit pupils",
        ),
    ),
    (
        "pose",
        _words(
            "standing sitting lying kneeling walking running jumping squatting crouching "
            "leaning dancing waving pointing reaching stretching saluting flying floating "
            "falling swimming sleeping resting crawling bowing hugging holding carrying "
            "straddling lifting spread"
        ),
        _words("standing sitting lying kneeling holding pose"),
        (
            "arms up",
            "arms behind back",
            "arms behind head",
            "hand on hip",
            "hands on hips",
            "hand up",
            "hands up",
            "hands together",
            "own hands together",
            "hands in pockets",
            "hand in pocket",
            "hand on own chest",
            "hand on own face",
            "hand to own mouth",
            "hand on own cheek",
            "hand on another's head",
            "leaning forward",
            "leaning back",
            "on back",
            "on side",
            "on stomach",
            "on floor",
            "on bed",
            "on chair",
            "on couch",
            "crossed legs",
            "crossed arms",
            "spread legs",
            "spread arms",
            "outstretched arm",
            "outstretched arms",
            "peace sign",
            "v sign",
            "all fours",
            "bent over",
            "arm up",
            "arm support",
            "arms at sides",
            "arm at side",
            "fighting stance",
            "knees up",
            "knees together",
            "legs up",
            "leg up",
            "head rest",
            "hand to",
            "hair twirling",
            "adjusting hair",
            "adjusting clothes",
            "adjusting eyewear",
            "fist pump",
            "thumbs up",
            "finger to mouth",
            "index finger raised",
            "w arms",
            "heart hands",
            "claw pose",
            "shushing",
            "clenched hand",
            "clenched hands",
            "hugging own legs",
            "knees to chest",
            "sitting on",
            "wariza",
            "seiza",
            "yokozuwari",
            "indian style",
            "against wall",
            "back-to-back",
            "hetero",
            "holding hands",
            "hand on own hip",
            "hug",
            "groping",
        ),
    ),
    (
        "face",
        frozenset(),
        _words(
            "eyes eye eyebrows eyelashes nose mouth lips lipstick teeth fang fangs pupils "
            "heterochromia makeup freckles mole eyeshadow eyeliner blush stickers sclera "
            "iris tongue face facial beard mustache stubble sideburns scar eyebrow"
        ),
        ("mole under eye", "mole under mouth", "tear mark", "forehead mark", "facial mark"),
    ),
    (
        "body",
        frozenset(),
        _words(
            "breasts chest muscular abs thighs legs arms hands feet navel waist hips skin "
            "tan tanlines tall short petite curvy slim slender skinny fat plump chubby "
            "child loli shota mature female male old young teenage elderly adult toddler "
            "baby tail tails wings horns ears elf demon angel fairy halo antlers cleavage "
            "collarbone shoulders neck armpits stomach midriff ass butt thigh calves "
            "fingers toes nails fingernails nipples pussy penis testicles anus pubic "
            "pectorals groin soles skindentation tattoo piercing underboob sideboob backboob bust medium large huge flat curvaceous "
            "androgynous crossdressing trap otoko bishounen bishoujo dilf milf gyaru "
            "ganguro dark-skinned pale-skinned colored skin"
        ),
        (
            "aged up",
            "aged down",
            "mature female",
            "mature male",
            "dark skin",
            "pale skin",
            "colored skin",
            "pointy ears",
            "animal ears",
            "cat ears",
            "fox ears",
            "dog ears",
            "rabbit ears",
            "wolf ears",
            "extra ears",
            "fake animal ears",
            "thick thighs",
            "wide hips",
            "large breasts",
            "small breasts",
            "medium breasts",
            "huge breasts",
            "flat chest",
            "gigantic breasts",
            "narrow waist",
            "toned stomach",
            "body hair",
            "muscular female",
            "muscular male",
        ),
    ),
    (
        "building",
        frozenset(),
        _words(
            "building buildings house castle tower temple shrine church city cityscape skyscraper "
            "bridge street alley classroom bedroom kitchen bathroom library school hospital cafe "
            "shop store station stairs balcony rooftop ruins architecture gate torii pagoda "
            "lighthouse fence restaurant office factory museum mansion palace fortress apartment "
            "cottage hut barn windmill stadium arena theater cinema hotel inn onsen dojo "
            "gymnasium laboratory dungeon cave town village harbor port airport carousel "
            "playground amusement"
        ),
        ("train station", "train interior", "japanese architecture", "east asian architecture"),
    ),
    (
        "situation",
        frozenset(),
        _words(
            "night nighttime day daytime sunset sunrise evening morning noon dusk dawn rain "
            "snow fog mist lightning thunder storm sunlight backlighting shadow moonlight "
            "christmas halloween festival fireworks birthday valentine summer winter autumn "
            "spring wind sunbeam sunbeams lighting glowing glow sparkle particles dappled "
            "twilight rainy snowing cloudy overcast"
        ),
        ("light rays", "light particles", "light rays", "golden hour", "new year", "full moon"),
    ),
    (
        "background",
        frozenset(),
        _words(
            "background sky cloud clouds forest tree trees beach ocean sea water mountain "
            "field grass garden park river lake waterfall desert flower flowers petals "
            "scenery landscape outdoors indoors horizon moon sun stars star sand rock rocks "
            "wall floor window curtains curtain table chair bed couch sofa desk furniture "
            "bookshelf bookshelves lamp candle plant plants bush leaves leaf vines island "
            "meadow hill hills cliff snowfield ice lava swamp pond puddle fountain sunflower "
            "petal tatami carpet rug"
        ),
        ("simple background", "white background", "gradient background", "blurry background"),
    ),
)


# {
#   責務: [
#     classify_tag: タグ1つを、promptの区分(person・hair・face・body・clothes・expression・pose・
#       composition・camera・building・background・situation・style)のどれかへ分ける
#   ]
#   処理: [
#     1: 末尾が「(style)」「(medium)」なら絵柄
#     2: 規則を上から順に調べ、完全一致の句・含まれる語・含まれる句のどれかに当たった最初の区分を返す
#     3: どれにも当たらなければgeneral
#   ]
#   引数: [ label: タグ(アンダーバーは空白として扱う) ]
#   戻り値: [ category: 区分名(当たらなければ "general") ]
# }
def classify_tag(label: str) -> str:
    name = re.sub(r"\s+", " ", label.replace("_", " ").casefold()).strip()
    if not name:
        return "general"
    if _STYLE_SUFFIX.search(name):
        return "style"
    tokens = frozenset(re.split(r"[\s\-]+", name))
    padded = f" {name} "
    for category, exact, words, phrases in _RULES:
        if name in exact or tokens & words:
            return category
        if any(f" {phrase} " in padded for phrase in phrases):
            return category
    return "general"
