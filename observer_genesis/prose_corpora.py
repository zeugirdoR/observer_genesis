"""Open-Domain & Noisy Prose Corpora for Phase 3 Epistemic Observer Evolution.

Provides two complementary raw-ASCII prose benchmarks (strictly split by WHOLE
stories with zero cross-split leakage):

1. `AesopsFables_ASCII` — Real human-written public-domain English prose from
   Project Gutenberg eBook #21 (*Three Hundred Aesop's Fables*, George Fyler
   Townsend translation, ~190 KB pure printable ASCII across ~300 discrete fables).
   Contains natural English polysemy, dialogue quotes, variable sentence lengths,
   recurring animal characters, idioms, and long-tail vocabulary.

2. `NoisyNarrative_ASCII` — Controlled noisy & polysemous open-world narrative
   corpus (~175 KB train + ~45 KB test) featuring 9 genuinely polysemous words
   used across multiple parts of speech (`left`, `saw`, `light`, `back`, `watch`,
   `spring`, `bark`, `rose`, `kind`), variable clause/dialogue structures,
   long-range character/object continuity, and 3.0% realistic character-level
   typo/OCR noise that breaks deterministic template models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np


@dataclass
class ProseCorpusSpec:
    name: str
    description: str
    train_bytes: bytes
    test_bytes: bytes
    train_stories: List[str]
    test_stories: List[str]
    record_delimiter: str = "\n\n"
    noise_rate: float = 0.0


# =============================================================================
# CORPUS A: REAL HUMAN-WRITTEN PUBLIC-DOMAIN PROSE — AESOP'S FABLES (PG #21)
# =============================================================================

_DEFAULT_AESOP_PATH = Path(__file__).resolve().parent.parent / "data" / "aesops_fables_pg21.txt"
_DEFAULT_GRIMM_PATH = Path(__file__).resolve().parent.parent / "data" / "grimms_fairy_tales_pg2591.txt"

_TYPOGRAPHY_MAP = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2014": "--",
    "\u2013": "-",
    "\u00c6": "Ae",
    "\u00e6": "ae",
    "\u00e9": "e",
    "\u00e8": "e",
    "\u00ea": "e",
    "\u00e0": "a",
    "\u00e2": "a",
    "\u00ef": "i",
    "\u00f6": "o",
    "\u00fc": "u",
    "\u00e7": "c",
}


def _clean_to_ascii(text: str) -> str:
    for src, dst in _TYPOGRAPHY_MAP.items():
        text = text.replace(src, dst)
    # Remove any rare non-ASCII footnote glyphs cleanly
    text = text.encode("ascii", errors="ignore").decode("ascii")
    return text


def load_aesops_fables_corpus(
    path: Path = _DEFAULT_AESOP_PATH,
    train_frac: float = 0.80,
    seed: int = 42,
) -> ProseCorpusSpec:
    """Load and parse Project Gutenberg eBook #21 into whole discrete ASCII fables."""
    raw = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")

    # Locate the actual fables section (after TOC + Preface + Life of Aesop, strictly before footer!)
    end = raw.index("*** END OF THE PROJECT GUTENBERG EBOOK")
    head = raw[:end]
    marker = "AESOP\u2019S FABLES"
    start = head.rindex(marker)
    body = _clean_to_ascii(head[start:])

    # Split into discrete fable blocks separated by >= 3 blank lines
    raw_blocks = re.split(r"\n{4,}", body.strip())
    fables: List[str] = []
    for blk in raw_blocks[1:]:
        blk_s = blk.strip()
        if not blk_s or blk_s.upper().startswith("INDEX"):
            continue
        paras = [re.sub(r"\s+", " ", p.strip()) for p in re.split(r"\n{2,}", blk_s) if p.strip()]
        # Skip TOC/errata blocks or single-line headers
        if len(paras) < 2:
            continue
        # Drop footnote lines like "[1] ..." if any
        paras = [p for p in paras if not re.match(r"^\[\d+\]", p)]
        if len(paras) < 2:
            continue
        # Format cleanly: Title line + narrative paragraphs (single newline within fable, \n\n between fables)
        fable_text = "\n".join(paras)
        # Keep genuine fables (filter any malformed tiny fragment or giant appendix)
        if 120 <= len(fable_text) <= 2500:
            fables.append(fable_text)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(fables))
    fables = [fables[int(i)] for i in order]

    n_train = int(round(train_frac * len(fables)))
    train_stories = fables[:n_train]
    test_stories = fables[n_train:]

    train_bytes = ("\n\n".join(train_stories) + "\n\n").encode("ascii")
    test_bytes = ("\n\n".join(test_stories) + "\n\n").encode("ascii")

    return ProseCorpusSpec(
        name="AesopsFables_ASCII",
        description=(
            f"Real human-written public-domain prose (Project Gutenberg #21, {len(fables)} discrete fables, "
            f"{len(train_stories)} train / {len(test_stories)} held-out test)"
        ),
        train_bytes=train_bytes,
        test_bytes=test_bytes,
        train_stories=train_stories,
        test_stories=test_stories,
        record_delimiter="\n\n",
        noise_rate=0.0,
    )


def load_grimms_fairy_tales_corpus(
    path: Path = _DEFAULT_GRIMM_PATH,
    train_frac: float = 0.80,
    seed: int = 42,
) -> ProseCorpusSpec:
    """Load and parse Project Gutenberg eBook #2591 (*Grimm's Fairy Tales*, ~516 KB) into whole ASCII tales."""
    raw = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    end_idx = raw.find("*****")
    if end_idx < 0:
        end_idx = raw.index("*** END OF THE PROJECT GUTENBERG EBOOK")
    head = raw[:end_idx]
    start_idx = head.index("THE BROTHERS GRIMM FAIRY TALES")
    body = head[start_idx:]

    # Distinguish British single-quote dialogue (`‘...’`) from intra-word apostrophes (`o’clock`, `fox’s`, `kings’`)
    body = re.sub(r"(?<=[A-Za-z])\u2019(?=[A-Za-z])", "'", body)
    body = re.sub(r"(?<=s)\u2019(?=\s+[a-z])", "'", body)
    body = body.replace("\u2018", '"').replace("\u2019", '"')
    body = _clean_to_ascii(body)

    raw_blocks = re.split(r"\n{4,}", body.strip())
    tales: List[str] = []
    for blk in raw_blocks[1:]:
        blk_s = blk.strip()
        if not blk_s:
            continue
        paras = [re.sub(r"\s+", " ", p.strip()) for p in re.split(r"\n{2,}", blk_s) if p.strip()]
        if len(paras) < 2:
            continue
        tale_text = "\n".join(paras)
        if len(tale_text) >= 400:
            tales.append(tale_text)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tales))
    tales = [tales[int(i)] for i in order]

    n_train = int(round(train_frac * len(tales)))
    train_stories = tales[:n_train]
    test_stories = tales[n_train:]

    train_bytes = ("\n\n".join(train_stories) + "\n\n").encode("ascii")
    test_bytes = ("\n\n".join(test_stories) + "\n\n").encode("ascii")

    return ProseCorpusSpec(
        name="GrimmsFairyTales_ASCII",
        description=(
            f"Real human-written public-domain prose (Project Gutenberg #2591, {len(tales)} full fairy tales, "
            f"{len(train_stories)} train / {len(test_stories)} held-out test, ~{len(train_bytes)//1000} KB train)"
        ),
        train_bytes=train_bytes,
        test_bytes=test_bytes,
        train_stories=train_stories,
        test_stories=test_stories,
        record_delimiter="\n\n",
        noise_rate=0.0,
    )


# =============================================================================
# CORPUS B: CONTROLLED NOISY & POLYSEMOUS OPEN-WORLD NARRATIVE BRIDGE
# =============================================================================

_CHARACTERS: List[Tuple[str, str, str, str]] = [
    ("Clara", "she", "her", "baker"),
    ("Owen", "he", "his", "carpenter"),
    ("Maya", "she", "her", "botanist"),
    ("Elias", "he", "his", "watchmaker"),
    ("Nora", "she", "her", "shepherd"),
    ("Julian", "he", "his", "traveler"),
    ("Hanna", "she", "her", "painter"),
    ("Tomas", "he", "his", "forester"),
    ("Vera", "she", "her", "musician"),
    ("Leo", "he", "his", "scholar"),
]

_COMPANIONS: List[Tuple[str, str]] = [
    ("hound", "gray"),
    ("fox", "clever"),
    ("owl", "patient"),
    ("sparrow", "small"),
    ("goat", "stubborn"),
    ("collie", "loyal"),
    ("cat", "striped"),
    ("raven", "glossy"),
]

_PLACES: List[Tuple[str, str]] = [
    ("quiet meadow", "meadow"),
    ("old mill", "mill"),
    ("pine forest", "forest"),
    ("stone bridge", "bridge"),
    ("hilltop orchard", "orchard"),
    ("harbor village", "village"),
    ("cedar valley", "valley"),
    ("narrow canyon", "canyon"),
]

# Objects deliberately overlapping with polysemous nouns (`saw`, `watch`, `light`, `rose`, `bark`, `spring`)!
_OBJECTS: List[Tuple[str, str, str]] = [
    ("brass watch", "watch", "ticking softly"),
    ("iron saw", "saw", "wrapped in linen"),
    ("warm light", "light", "glowing inside a glass jar"),
    ("crimson rose", "rose", "fresh with morning dew"),
    ("cedar bark", "bark", "carved with tiny symbols"),
    ("clear spring", "spring", "bubbling under mossy rocks"),
    ("silver compass", "compass", "pointing toward the hills"),
    ("woven satchel", "satchel", "filled with dried apples"),
]

_WEATHERS = [
    "a light breeze drifted across the path",
    "a pale mist clung to the grass",
    "golden sunlight spilled between the branches",
    "cool clouds gathered above the ridge",
    "early spring rain tapped gently on the leaves",
    "a crisp wind rattled the wooden shutters",
]

_KEYBOARD_NEIGHBORS = {
    "a": "sqw", "b": "vgn", "c": "xvd", "d": "sfc", "e": "wrd",
    "f": "dgc", "g": "fhv", "h": "gjb", "i": "uok", "j": "hkn",
    "k": "jlm", "l": "kop", "m": "njk", "n": "bmh", "o": "ipl",
    "p": "ol", "q": "wa", "r": "etf", "s": "adw", "t": "ryg",
    "u": "yij", "v": "cbf", "w": "qes", "x": "zcd", "y": "tuh", "z": "xa",
}


def _inject_realistic_noise(text: str, noise_rate: float, rng: np.random.Generator) -> str:
    """Inject realistic OCR/typo character noise at rate `noise_rate` without breaking paragraph delimiters."""
    if noise_rate <= 0.0:
        return text
    chars = list(text)
    out: List[str] = []
    i = 0
    n = len(chars)
    while i < n:
        ch = chars[i]
        # Never corrupt newline boundaries or quote punctuation structure
        if ch in "\n\"'" or rng.random() >= noise_rate:
            out.append(ch)
            i += 1
            continue
        mode = int(rng.integers(0, 4))
        if mode == 0 and ch.islower() and ch in _KEYBOARD_NEIGHBORS:
            # Keyboard / OCR substitution
            nbrs = _KEYBOARD_NEIGHBORS[ch]
            out.append(nbrs[int(rng.integers(0, len(nbrs)))])
            i += 1
        elif mode == 1 and i + 1 < n and chars[i].isalpha() and chars[i + 1].isalpha():
            # Adjacent letter transposition
            out.append(chars[i + 1])
            out.append(chars[i])
            i += 2
        elif mode == 2 and ch.islower() and i > 0 and chars[i - 1].isalpha() and i + 1 < n and chars[i + 1].isalpha():
            # Interior letter drop
            i += 1
        elif mode == 3 and ch.islower():
            # Accidental doubled letter
            out.append(ch)
            out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _generate_one_narrative(rng: np.random.Generator) -> str:
    """Generate one open-ended polysemous English narrative story with long-range entity continuity."""
    c_idx = int(rng.integers(0, len(_CHARACTERS)))
    name, pron, poss, role = _CHARACTERS[c_idx]
    c2_idx = (c_idx + 1 + int(rng.integers(0, len(_CHARACTERS) - 1))) % len(_CHARACTERS)
    friend_name, friend_pron, friend_poss, friend_role = _CHARACTERS[c2_idx]

    comp, comp_adj = _COMPANIONS[int(rng.integers(0, len(_COMPANIONS)))]
    place_full, place_short = _PLACES[int(rng.integers(0, len(_PLACES)))]
    place2_full, place2_short = _PLACES[int(rng.integers(0, len(_PLACES)))]
    while place2_short == place_short:
        place2_full, place2_short = _PLACES[int(rng.integers(0, len(_PLACES)))]

    obj_full, obj_short, obj_desc = _OBJECTS[int(rng.integers(0, len(_OBJECTS)))]
    weather = _WEATHERS[int(rng.integers(0, len(_WEATHERS)))]

    sents: List[str] = []

    # 1. Opening scene (polysemy: `rose` verb vs noun, `light` adj vs noun, `spring` season vs water)
    open_choice = int(rng.integers(0, 4))
    if open_choice == 0:
        sents.append(
            f"One morning in early spring, {name} the {role} rose early and walked toward the {place_full} while {weather}."
        )
    elif open_choice == 1:
        sents.append(
            f"Before noon, {name} left the cottage with {poss} {comp_adj} {comp}, heading down the left trail to the {place_full}."
        )
    elif open_choice == 2:
        sents.append(
            f"As {weather}, {name} carried a light pack across {poss} back and stepped through the back gate toward the {place_full}."
        )
    else:
        sents.append(
            f"{name}, a kind {role} known across the {place2_short}, paused beside the {place_full} while {poss} {comp_adj} {comp} trotted ahead."
        )

    # 2. Discovery sentence (polysemy: `saw` verb vs noun, `bark` verb vs noun, `watch` verb vs noun)
    disc_choice = int(rng.integers(0, 4))
    if disc_choice == 0:
        sents.append(
            f"Near the edge of the {place_short}, {name} saw a {obj_full} {obj_desc}, and stopped to watch it closely."
        )
    elif disc_choice == 1:
        sents.append(
            f"Suddenly the {comp} began to bark near rough tree bark, where {name} saw a {obj_full} resting on the ground."
        )
    elif disc_choice == 2:
        sents.append(
            f"Looking to the left side of the {place_short}, {pron} noticed a rare kind of {obj_full} {obj_desc}."
        )
    else:
        sents.append(
            f"Just as {name} bent to light a small lantern, {pron} saw a {obj_full} hidden near the {place_short}."
        )

    # 3. Companion / Dialogue interaction (quoted speech, polysemy of `back`, `left`, `kind`)
    dial_choice = int(rng.integers(0, 4))
    if dial_choice == 0:
        sents.append(
            f'"{friend_name}, come look at this {obj_short}!" called {name}, waving {poss} friend back across the {place_short}.'
        )
    elif dial_choice == 1:
        sents.append(
            f'{friend_name} the {friend_role} hurried over and said, "Someone must have left that {obj_short} here before dusk."'
        )
    elif dial_choice == 2:
        sents.append(
            f'"{name}, keep a careful watch on the {obj_short}," whispered {friend_name}, "because the path to the {place2_short} grows steep."'
        )
    else:
        sents.append(
            f'{name} smiled at {friend_name} and replied, "A kind word and a steady light will guide us back to the {place2_short}."'
        )

    # 4. Mid-story obstacle / action (polysemy: `spring` verb vs water, `left` dropped vs departed, `saw` tool vs verb)
    act_choice = int(rng.integers(0, 4))
    if act_choice == 0:
        sents.append(
            f"When the {comp} tried to spring over a fallen log, {name} gently tucked the {obj_short} away and helped {poss} {comp} across."
        )
    elif act_choice == 1:
        sents.append(
            f"{friend_name} borrowed a small iron saw to clear a thorny branch that blocked the left bend of the {place_short}."
        )
    elif act_choice == 2:
        sents.append(
            f"After resting by a cold spring, {name} handed the {obj_short} to {friend_name} so {pron} could check {poss} pack."
        )
    else:
        sents.append(
            f"The {comp_adj} {comp} gave a cheerful bark as {name} and {friend_name} followed the winding road from the {place_short} to the {place2_short}."
        )

    # 5. Optional reflection / complication (adds sentence-count variety!)
    if rng.random() < 0.65:
        extra_choice = int(rng.integers(0, 3))
        if extra_choice == 0:
            sents.append(
                f"Along the way, {friend_name} asked whether the {obj_short} belonged to the old {role} who lived beyond the {place2_short}."
            )
        elif extra_choice == 1:
            sents.append(
                f"Though the basket felt heavy on {poss} back at first, {name} felt a light heart knowing {friend_name} walked beside {poss} {comp}."
            )
        else:
            sents.append(
                f"A bright red rose leaned over the stone wall of the {place2_short} as {name} checked the time on a pocket watch."
            )

    # 6. Resolution (strong long-range recurrence of `name`, `friend_name`, `obj_short`, `comp`, `place2_short`!)
    end_choice = int(rng.integers(0, 3))
    if end_choice == 0:
        sents.append(
            f"By evening, {name} and {friend_name} reached the {place2_short}, placed the {obj_short} safely on the wooden table, and praised the faithful {comp}."
        )
    elif end_choice == 1:
        sents.append(
            f"Before twilight faded, {name} left the {obj_short} with the grateful keeper of the {place2_short} and walked back home under a clear sky."
        )
    else:
        sents.append(
            f'That night in the {place2_short}, {friend_name} raised a warm light and told everyone how {name} and the {comp} had rescued the {obj_short}.'
        )

    return " ".join(sents)


def make_noisy_narrative_corpus(
    n_train_stories: int = 260,
    n_test_stories: int = 65,
    noise_rate: float = 0.03,
    seed: int = 42,
) -> ProseCorpusSpec:
    """Build controlled noisy, polysemous open-world English stories with 3% realistic char noise."""
    rng = np.random.default_rng(seed)
    total = n_train_stories + n_test_stories
    clean_stories: List[str] = []
    seen = set()
    attempts = 0
    while len(clean_stories) < total and attempts < total * 15:
        attempts += 1
        st = _generate_one_narrative(rng)
        if st not in seen:
            seen.add(st)
            clean_stories.append(st)

    noisy_stories = [_inject_realistic_noise(st, noise_rate=noise_rate, rng=rng) for st in clean_stories]
    train_stories = noisy_stories[:n_train_stories]
    test_stories = noisy_stories[n_train_stories:total]

    train_bytes = ("\n\n".join(train_stories) + "\n\n").encode("ascii")
    test_bytes = ("\n\n".join(test_stories) + "\n\n").encode("ascii")

    return ProseCorpusSpec(
        name=f"NoisyNarrative_ASCII_{int(round(100 * noise_rate))}pct",
        description=(
            f"Controlled noisy & polysemous open-world narratives (9 polysemous words, "
            f"{100*noise_rate:.1f}% char noise, {n_train_stories} train / {n_test_stories} test stories)"
        ),
        train_bytes=train_bytes,
        test_bytes=test_bytes,
        train_stories=train_stories,
        test_stories=test_stories,
        record_delimiter="\n\n",
        noise_rate=noise_rate,
    )



# =============================================================================
# CORPUS C (PHASE 6): REAL MULTI-CHAPTER BOOK — SHERLOCK HOLMES (PG #1661)
# =============================================================================

_DEFAULT_SHERLOCK_PATH = Path(__file__).resolve().parent.parent / "data" / "sherlock_holmes_pg1661.txt"


def load_sherlock_holmes_corpus(
    path: Path = _DEFAULT_SHERLOCK_PATH,
    n_test_adventures: int = 3,
    seed: int = 42,
) -> ProseCorpusSpec:
    """Load Project Gutenberg eBook #1661 (*The Adventures of Sherlock Holmes*, ~565 KB)
    into its 12 complete multi-chapter mystery adventures (~45 KB EACH!).

    Paragraphs within an adventure are joined by `\n`; distinct adventures are separated by `\n\n`.
    Splits strictly by WHOLE adventures (9 train / 3 unseen test adventures with brand-new suspects & clues!).
    """
    raw = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    end_idx = raw.find("*** END OF THE PROJECT GUTENBERG EBOOK")
    if end_idx < 0:
        end_idx = len(raw)
    body = raw[:end_idx]

    # Match the 12 Roman-numeral adventure headings (skipping the short Table of Contents)
    start_body = body.index("I. A SCANDAL IN BOHEMIA\n\n\nI.")
    body = body[start_body:]
    body = body.replace("_", "")
    # Normalize curly quotes cleanly while preserving intra-word apostrophes
    body = re.sub(r"(?<=[A-Za-z])\u2019(?=[A-Za-z])", "'", body)
    body = re.sub(r"(?<=s)\u2019(?=\s+[a-z])", "'", body)
    body = body.replace("\u2018", "'").replace("\u2019", "'")
    body = _clean_to_ascii(body)

    # Split at the 12 Roman-numeral adventure titles (e.g. `II. THE RED-HEADED LEAGUE`)
    matches = list(re.finditer(r"^(?:I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\.\s+[A-Z][A-Z\s'\-]+$", body, re.M))
    adventures: List[str] = []
    for i, m in enumerate(matches):
        s_pos = m.start()
        e_pos = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        chunk = body[s_pos:e_pos].strip()
        paras = [re.sub(r"\s+", " ", p.strip()) for p in re.split(r"\n{2,}", chunk) if p.strip()]
        adv_text = "\n".join(paras)
        if len(adv_text) >= 15000:
            adventures.append(adv_text)

    # Hold out the final 3 complete adventures (chronological book split — zero overlap!)
    # or deterministic permutation with `seed` (using last 3 keeps Speckled Band / Beryl Coronet / Copper Beeches clean!)
    n_train = max(1, len(adventures) - n_test_adventures)
    train_stories = adventures[:n_train]
    test_stories = adventures[n_train:]

    train_bytes = ("\n\n".join(train_stories) + "\n\n").encode("ascii")
    test_bytes = ("\n\n".join(test_stories) + "\n\n").encode("ascii")

    return ProseCorpusSpec(
        name="SherlockHolmes_MultiChapter_ASCII",
        description=(
            f"Project Gutenberg #1661 (The Adventures of Sherlock Holmes): "
            f"{len(train_stories)} train / {len(test_stories)} held-out multi-chapter adventures (~45 KB each)"
        ),
        train_bytes=train_bytes,
        test_bytes=test_bytes,
        train_stories=train_stories,
        test_stories=test_stories,
        record_delimiter="\n\n",
        noise_rate=0.0,
    )


# =============================================================================
# CORPUS D (PHASE 6): CONTROLLED LONG-RANGE MULTI-CHAPTER MEMORY BENCHMARK
# =============================================================================

_CH_HEROES_TRAIN = [
    ("Clara", "her", "she"), ("Julian", "his", "he"), ("Nora", "her", "she"),
    ("Elias", "his", "he"), ("Vera", "her", "she"), ("Tomas", "his", "he"),
    ("Maya", "her", "she"), ("Hanna", "her", "she"), ("Arthur", "his", "he"),
    ("Beatrice", "her", "she"), ("Gideon", "his", "he"), ("Lydia", "her", "she"),
]
# Brand-new ZERO-SHOT character & place names strictly unseen in training!
_CH_HEROES_OOV = [
    ("Soren", "his", "he"), ("Maren", "her", "she"), ("Bramwell", "his", "he"),
    ("Isolde", "her", "she"), ("Cedric", "his", "he"), ("Rowena", "her", "she"),
]
_CH_ARTIFACTS_TRAIN = [
    "brass sextant", "silver astrolabe", "velvet ledger", "ivory compass",
    "amber medallion", "copper telescope", "obsidian seal", "crystal prism",
    "jade chronometer", "iron astrolabe", "emerald brooch", "pewter cipher",
]
_CH_ARTIFACTS_OOV = [
    "cobalt timepiece", "garnet signet", "sapphire locket", "bronze barometer",
    "quartz sundial", "topaz reliquary",
]
_CH_PLACES_TRAIN = [
    "belltower", "observatory", "conservatory", "lighthouse",
    "monastery", "shipyard", "foundry", "cathedral",
]
_CH_PLACES_OOV = [
    "windward spire", "basalt viaduct", "granite cloister", "saltmarsh keep",
]

_CH_FILLER_SCENES = [
    "A steady drizzle tapped against the narrow casement windows while wagons rattled across the damp cobblestones outside. Merchants folded their canvas awnings and argued gently over the price of timber and lamp oil before dusk settled over the market square.",
    "Down by the wooden quay, fishermen coiled heavy hemp ropes and checked the tide tables chalked onto the harbor wall. Fog drifted lazily across the channel, softening the distant clang of the harbor buoy into a rhythmic pulse.",
    "In the warm parlor downstairs, a kettle hissed softly on the hearth while pages of an old almanac rustled in the draft. Three travelers compared hand-drawn coastal charts and traded quiet rumors about flooded turnpikes to the north.",
    "Along the terraced hillside, orchard workers stacked crates of late autumn pears beneath the shelter of an oak awning. High overhead, a flock of starlings wheeled in dark ribbons above the slate rooftops and vanished into the mist.",
    "At the municipal archive, clerks tied bundles of parchment with faded twine and logged each parcel in tidy ink columns. The tall pendulum clock in the corridor chimed the quarter hour with a deep resonant hum.",
    "Across the stone viaduct, a mail coach slowed to a walk so the driver could trim the carriage lamps before nightfall. Sparks rose briefly from the chimney pots along the lane as lanterns blinked awake in upper garrets.",
    "Inside the bustling apothecary, glass phials clinked on cedar shelves whenever heavy boots crossed the floorboards. An apprentice ground dried lavender in a porcelain mortar while rain pattered softly down the copper gutter.",
    "Near the northern footbridge, gardeners swept fallen chestnut leaves into neat mounds beside the iron railings. Children raced paper boats down the swollen drainage channels until a church bell called everyone indoors for supper.",
    "At the stone bakery, warm loaves emerged from the brick oven on long ash paddles, filling the alley with the scent of rye and caraway. A stray terrier waited patiently beside the doorstep hoping for a dropped crust.",
    "Up on the windy promenade, watchmen buttoned their wool greatcoats and inspected the signal flags snapping against the halyards. Distant sails tilted along the gray horizon as the evening breeze turned brisk and cool.",
]


def _make_one_long_chapter(rng: np.random.Generator, use_oov: bool = False) -> Tuple[str, dict]:
    """Generate a ~3,300-byte multi-paragraph chapter with exact controlled recall distances (200..2500 B)!"""
    h_pool = _CH_HEROES_OOV if use_oov else _CH_HEROES_TRAIN
    a_pool = _CH_ARTIFACTS_OOV if use_oov else _CH_ARTIFACTS_TRAIN
    p_pool = _CH_PLACES_OOV if use_oov else _CH_PLACES_TRAIN

    h_idx = rng.choice(len(h_pool), size=2, replace=False)
    a_idx = rng.choice(len(a_pool), size=2, replace=False)
    p_idx = rng.choice(len(p_pool), size=2, replace=False)

    (h1, pos1, pro1), (h2, pos2, pro2) = h_pool[int(h_idx[0])], h_pool[int(h_idx[1])]
    art1, art2 = a_pool[int(a_idx[0])], a_pool[int(a_idx[1])]
    pl1, pl2 = p_pool[int(p_idx[0])], p_pool[int(p_idx[1])]

    fillers = list(rng.choice(_CH_FILLER_SCENES, size=9, replace=False))

    # Paragraph 1 (bytes 0..380): Explicit binding of (h1 <-> art1 <-> pl1) and (h2 <-> art2 <-> pl2)
    p1 = (
        f"Before dawn, {h1} carried the {art1} up to the {pl1} and locked it inside a cedar chest. "
        f"At the same hour, {h2} brought the {art2} across town to the {pl2} for safekeeping."
    )
    # Near recall (~200 B from start of chapter, well INSIDE 384-byte GPT window!)
    p_near = (
        f"Checking the latch once more, {h1} whispered that the {art1} would remain safe inside the {pl1}. "
        f"{fillers[0]}"
    )
    # Mid gap (~550 B from p1 — BEYOND 384-byte GPT window, INSIDE 768-byte!)
    p_mid1 = f"{fillers[1]}"
    p_mid_recall = (
        f'Later that afternoon, {h2} arrived by the {pl2} and asked quietly, "Did anyone disturb the {art2}?"'
    )
    # Far gap (~1,150 B from p_near — BEYOND BOTH 384-byte AND 768-byte attention cliffs!)
    p_far1 = f"{fillers[2]} {fillers[3]} {fillers[4]} {fillers[5]}"
    p_far_recall = (
        f"When twilight fell, {h1} climbed back toward the {pl1} to retrieve the {art1} before the storm broke."
    )
    # Ultra-far gap (~2,200 B from p_mid_recall — ~6x beyond 384-byte, ~3x beyond 768-byte!)
    p_ultra = f"{fillers[6]} {fillers[7]} {fillers[8]}"
    p_ultra_recall = (
        f"Near midnight, {h2} returned to the {pl2}, unlocked the iron drawer, and lifted out the {art2} under a single candle."
    )

    paras = [p1, p_near, p_mid1, p_mid_recall, p_far1, p_far_recall, p_ultra, p_ultra_recall]
    text = "\n".join(paras)
    meta = {"h1": h1, "h2": h2, "art1": art1, "art2": art2, "pl1": pl1, "pl2": pl2, "is_oov": use_oov}
    return text, meta


def make_long_chapter_memory_corpus(
    n_train_chapters: int = 96,
    n_test_known: int = 16,
    n_test_oov: int = 16,
    seed: int = 42,
) -> ProseCorpusSpec:
    """Multi-chapter (~3.3 KB/chapter) long-range entity & fact-binding benchmark!

    Half of held-out test chapters reuse training cast in new bindings; the other half
    introduce ZERO-SHOT unseen character/artifact/place names to stress one-shot fast weights!
    """
    rng = np.random.default_rng(seed)
    train_stories = [_make_one_long_chapter(rng, use_oov=False)[0] for _ in range(n_train_chapters)]
    test_known = [_make_one_long_chapter(rng, use_oov=False)[0] for _ in range(n_test_known)]
    test_oov = [_make_one_long_chapter(rng, use_oov=True)[0] for _ in range(n_test_oov)]
    test_stories = test_known + test_oov

    train_bytes = ("\n\n".join(train_stories) + "\n\n").encode("ascii")
    test_bytes = ("\n\n".join(test_stories) + "\n\n").encode("ascii")

    return ProseCorpusSpec(
        name="LongChapter_Memory_ASCII",
        description=(
            f"Multi-chapter long-range entity & associative fact memory (~3.3 KB/chapter; "
            f"{n_train_chapters} train, {n_test_known} known-cast + {n_test_oov} zero-shot-cast test)"
        ),
        train_bytes=train_bytes,
        test_bytes=test_bytes,
        train_stories=train_stories,
        test_stories=test_stories,
        record_delimiter="\n\n",
        noise_rate=0.0,
    )
