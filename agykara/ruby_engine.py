#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Japanese Karaoke Furigana & Tokenization Engine (agykara)

Rules aligned with RhythmicaLyrics + user's ppwow conventions:
- Kanji annotated per-character by default ({百|ひゃっ}{花|か}{繚|りょう}{乱|らん}),
  grouping only inseparable jukujikun / irregular readings ({何時|いつ}, {一片|ひとひら}, {薔薇|ばら}).
- Small yoon (ゃゅょぁぃぅぇぉ) & chouon (ー): 100% attached to previous kana.
- Sokuon (っ/ッ): attached after kana (かっ, ずっ), split after kanji ({待|ま}って -> 待|っ|て).
- Hatsuon (ん/ン): split by default (configurable).
- English: karaoke syllable splitting + dual phonetics (English + katakana-like) for CTC scoring.
- Boundary punctuation: left symbols (-50ms), merged right symbol groups (+50ms),
  supporting both line-edge and mid-line paired symbols ((), "", etc.).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jaconv
import nltk
import pykakasi
import pyphen
from janome.tokenizer import Tokenizer as JanomeTokenizer

try:
    from nltk.corpus import cmudict
    CMU_DICT = cmudict.dict()
except LookupError:
    CMU_DICT = {}

ENG_HYPHEN = pyphen.Pyphen(lang="en_US")
KKS = pykakasi.kakasi()
JANOME = JanomeTokenizer()

SMALL_YOON_CHOUON = set("ゃゅょぁぃぅぇぉャュョァィゥェォー")
SOKUON = set("っッ")
HATSUON = set("んン")

LEFT_OPEN_SYMS = set("（(「『[【〈《")
RIGHT_CLOSE_SYMS = set("）)」』]】〉》!！?？")
ELONGATION_SYMS = set("…⋯―—～〜")
QUOTE_CHARS = set('"“”')

# Curated lyric jukujikun & literary words where Janome/pykakasi commonly fail or split awkwardly.
# Format: surface -> (grouped_or_split_spec, optional_candidates)
# Spec format: list of (kanji_chunk, default_reading)
LYRIC_LEXICON: Dict[str, List[Tuple[str, str]]] = {
    # True jukujikun / inseparable compounds
    "何時": [("何時", "いつ")],
    "何処": [("何処", "どこ")],
    "一片": [("一片", "ひとひら")],
    "台詞": [("台詞", "せりふ")],
    "薔薇": [("薔薇", "ばら")],
    "明日": [("明日", "あす")],
    "昨日": [("昨日", "きのう")],
    "今日": [("今日", "きょう")],
    "一人": [("一人", "ひとり")],
    "二人": [("二人", "ふたり")],
    "大人": [("大人", "おとな")],
    "日向": [("日向", "ひなた")],
    "欠片": [("欠片", "かけら")],
    "彼方": [("彼方", "かなた")],
    "此処": [("此処", "ここ")],
    "貴方": [("貴方", "あなた")],
    "物語": [("物語", "ものがたり")],
    "笑顔": [("笑顔", "えがお")],
    "瞬間": [("瞬", "しゅん"), ("間", "かん")],
    "狭間": [("狭間", "はざま")],
    "嗚呼": [("嗚呼", "ああ")],
    "微笑": [("微笑", "ほほえ")],
    "行方": [("行方", "ゆくえ")],
    "時計": [("時計", "とけい")],
    "景色": [("景", "け"), ("色", "しき")],
    "季節": [("季", "き"), ("節", "せつ")],
    "奇跡": [("奇", "き"), ("跡", "せき")],
    # Literary & anime-rock words (per-kanji split matching ppwow style)
    "礎": [("礎", "いしずえ")],
    "凛々": [("凛", "り"), ("々", "り")],
    "百花繚乱": [("百", "ひゃっ"), ("花", "か"), ("繚", "りょう"), ("乱", "らん")],
    "鮮烈": [("鮮", "せん"), ("烈", "れつ")],
    "意志": [("意", "い"), ("志", "し")],
    "毅然": [("毅", "き"), ("然", "ぜん")],
    "一糸": [("一", "いっ"), ("糸", "し")],
    "激情": [("激", "げき"), ("情", "じょう")],
    "目覚": [("目", "め"), ("覚", "ざ")],
    "己": [("己", "おのれ")],
    "絢爛": [("絢", "けん"), ("爛", "らん")],
    "永遠": [("永", "えい"), ("遠", "えん")],  # disambiguated against とわ acoustically!
    "未来": [("未", "み"), ("来", "らい")],
    "少女": [("少", "しょう"), ("女", "じょ")],
    "一緒": [("一", "いっ"), ("緒", "しょ")],
    "未来永劫": [("未", "み"), ("来", "らい"), ("永", "えい"), ("劫", "ごう")],
    "極限": [("極", "きょく"), ("限", "げん")],
    "時々": [("時", "とき"), ("々", "どき")],
    "場所": [("場", "ば"), ("所", "しょ")],
    "既": [("既", "すで")],
    "華麗": [("華", "か"), ("麗", "れい")],
    "覚悟": [("覚", "かく"), ("悟", "ご")],
    "背中": [("背", "せ"), ("中", "なか")],
    "見据": [("見", "み"), ("据", "す")],
    "色濃": [("色", "いろ"), ("濃", "こ")],
    "最後": [("最", "さい"), ("後", "ご")],
    "一途": [("一", "いち"), ("途", "ず")],
    "華々": [("華", "はな"), ("々", "ばな")],
    "喜怒哀楽": [("喜", "き"), ("怒", "ど"), ("哀", "あい"), ("楽", "らく")],
    "唯一無二": [("唯", "ゆい"), ("一", "いつ"), ("無", "む"), ("二", "に")],
    "世界": [("世", "せ"), ("界", "かい")],
    "天井": [("天", "てん"), ("井", "じょう")],
    "息色": [("息", "いき"), ("色", "いろ")],
    "見上": [("見", "み"), ("上", "あ")],
    "自分": [("自", "じ"), ("分", "ぶん")],
    "勇気": [("勇", "ゆう"), ("気", "き")],
    "素直": [("素", "す"), ("直", "なお")],
    "大丈夫": [("大", "だい"), ("丈", "じょう"), ("夫", "ぶ")],
    "私": [("私", "わたし")],
    "瞳": [("瞳", "ひとみ")],
    "翼": [("翼", "つばさ")],
    "絆": [("絆", "きずな")],
    "華": [("華", "はな")],
    "闇": [("闇", "やみ")],
    "影": [("影", "かげ")],
    "光": [("光", "ひかり")],
    "声": [("声", "こえ")],
    "天": [("天", "てん")],
    "夢": [("夢", "ゆめ")],
    "姿": [("姿", "すがた")],
    "道": [("道", "みち")],
    "熱": [("熱", "ねつ")],
    "雲": [("雲", "くも")],
    "愛": [("愛", "あい")],
    "前": [("前", "まえ")],
    "今": [("今", "いま")],
    "歌": [("歌", "うた")],
    "掬い": [("掬", "すく")],
    "纏う": [("纏", "まと")],
    "辿り": [("辿", "たど")],
    "掲げ": [("掲", "かか")],
    "偽り": [("偽", "いつわ")],
    "刻み": [("刻", "きざ")],
    "誇": [("誇", "ほこ")],
    "抱く": [("抱", "いだ")],
    "開か": [("開", "ひら")],
    "薫り": [("薫", "かお")],
    "咲き": [("咲", "さ")],
    "汚さ": [("汚", "けが")],
    "導く": [("導", "みちび")],
    "輝か": [("輝", "かがや")],
    "示": [("示", "しめ")],
    "果て": [("果", "は")],
    "高ら": [("高", "たか")],
    "高く": [("高", "たか")],
    "響け": [("響", "ひび")],
    "飛び": [("飛", "と")],
    "交う": [("交", "か")],
    "跳ね": [("跳", "は")],
    "乱れ": [("乱", "みだ")],
    "崩れ": [("崩", "くず")],
    "洗う": [("洗", "あら")],
    "照ら": [("照", "て")],
    "突き": [("突", "つ")],
    "抜け": [("抜", "ぬ")],
    "止ま": [("止", "や")],
    "想い": [("想", "おも")],
    "選ぶ": [("選", "えら")],
    "正し": [("正", "ただ")],
    "持っ": [("持", "も")],
    "望ん": [("望", "のぞ")],
    "進む": [("進", "すす")],
    "織り": [("織", "お")],
    "成す": [("成", "な")],
    "踊る": [("踊", "おど")],
    "知る": [("知", "し")],
    "押し": [("押", "お")],
    "続け": [("続", "つづ")],
    "深く": [("深", "ふか")],
    "離さ": [("離", "はな")],
    "駆け": [("駆", "か")],
    "生ん": [("生", "う")],
    "繋が": [("繋", "つな")],
    "合っ": [("合", "あ")],
    "折れ": [("折", "お")],
    "育っ": [("育", "そだ")],
    "美し": [("美", "うつく")],
    "始ま": [("始", "はじ")],
}

# Ambiguous lyric words -> alternative candidate readings to score acoustically via CTC!
# Each candidate is a list of (kanji_chunk, reading). First entry is the default reading.
AMBIGUOUS_CANDIDATES: Dict[str, List[List[Tuple[str, str]]]] = {
    "永遠": [
        [("永", "えい"), ("遠", "えん")],
        [("永遠", "とわ")],
    ],
    "明日": [
        [("明日", "あす")],
        [("明日", "あした")],
    ],
    "抱く": [
        [("抱", "いだ")],
        [("抱", "だ")],
    ],
    "一片": [
        [("一片", "ひとひら")],
        [("一", "いっ"), ("片", "ぺん")],
    ],
    "汚さ": [
        [("汚", "けが")],
        [("汚", "よご")],
    ],
    "行く": [
        [("行", "ゆ")],
        [("行", "い")],
    ],
    "行こう": [
        [("行", "い")],
        [("行", "ゆ")],
    ],
    "何時": [
        [("何時", "いつ")],
        [("何", "なん"), ("時", "じ")],
    ],
}

# Curated English karaoke syllabification + primary/alt phonetics for MMS_FA
# Maps lowercased word -> (surface_syllables, [primary_romaji_per_syl], [alt_romaji_per_syl])
ENG_KARAOKE_DICT: Dict[str, Tuple[List[str], List[str], List[str]]] = {
    "one's": (["One's"], ["wanz"], ["wanzu"]),
    "intention": (["In", "ten", "tion"], ["in", "ten", "shan"], ["in", "ten", "shon"]),
    "shout": (["Shout"], ["shaut"], ["shauto"]),
    "shouts": (["shouts"], ["shauts"], ["shautsu"]),
    "out": (["out"], ["aut"], ["auto"]),
    "forever": (["For", "ev", "er"], ["fo", "e", "va"], ["fo", "e", "ba"]),
    "never": (["Nev", "er"], ["ne", "va"], ["ne", "ba"]),
    "end": (["End"], ["end"], ["endo"]),
    "we": (["WE"], ["wi"], ["ui"]),
    "are": (["ARE"], ["ar"], ["aa"]),
    "r": (["R"], ["ar"], ["aa"]),
    "rose": (["Rose"], ["roz"], ["rozu"]),
    "so": (["so"], ["so"], ["sou"]),
    "loud": (["loud"], ["laud"], ["raudo"]),
    "showing": (["Show", "ing"], ["sho", "ing"], ["sho", "in"]),
    "up": (["up"], ["ap"], ["apu"]),
    "drive": (["Drive"], ["draiv"], ["doraibu"]),
    "your": (["Your"], ["yor"], ["yua"]),
    "heart": (["Heart"], ["hart"], ["hato"]),
    "soul": (["Soul"], ["sol"], ["soru"]),
    "brand": (["Brand"], ["brand"], ["burando"]),
    "new": (["New"], ["nyu"], ["nyu"]),
    "beginning": (["Be", "gin", "ning"], ["bi", "gi", "ning"], ["bi", "gi", "ningu"]),
    "wow": (["wow"], ["wao"], ["wo"]),
    "wo": (["Wo"], ["wo"], ["o"]),
    "ready": (["Rea", "dy"], ["re", "di"], ["re", "di"]),
    "satisfied": (["Satisfied"], ["satisfaid"], ["satisufaido"]),
    "time": (["Time"], ["taim"], ["taimu"]),
    "lapse": (["Lapse"], ["laps"], ["rapusu"]),
    "train": (["Train"], ["trein"], ["torein"]),
    "live": (["Li", "ve"], ["la", "iv"], ["ra", "ibu"]),
    "beyond": (["Be", "yond"], ["bi", "yond"], ["bi", "yondo"]),
    "yeah": (["Yeah"], ["ye"], ["ie"]),
}

ARPABET_TO_ROMAJI = {
    "AA": "a", "AE": "a", "AH": "a", "AO": "o", "AW": "au", "AY": "ai",
    "B": "b", "CH": "ch", "D": "d", "DH": "z", "EH": "e", "ER": "a",
    "EY": "ei", "F": "f", "G": "g", "HH": "h", "IH": "i", "IY": "i",
    "JH": "j", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ng",
    "OW": "o", "OY": "oi", "P": "p", "R": "r", "S": "s", "SH": "sh",
    "T": "t", "TH": "s", "UH": "u", "UW": "u", "V": "v", "W": "w",
    "Y": "y", "Z": "z", "ZH": "j",
}
ARPABET_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


def is_kanji(ch: str) -> bool:
    return ("\u4e00" <= ch <= "\u9fff") or ("\u3400" <= ch <= "\u4dbf") or ch == "々"


def is_hiragana(ch: str) -> bool:
    return "\u3040" <= ch <= "\u309f"


def is_katakana(ch: str) -> bool:
    return ("\u30a0" <= ch <= "\u30ff") and ch not in ("・", "゠")


def is_kana(ch: str) -> bool:
    return is_hiragana(ch) or is_katakana(ch)


def is_ascii_letter(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def split_mora(kana_str: str, split_sokuon: bool = False, split_hatsuon: bool = True) -> List[str]:
    """Split a kana string into karaoke timing morae."""
    out: List[str] = []
    for ch in kana_str:
        attach = ch in SMALL_YOON_CHOUON
        if not split_sokuon and ch in SOKUON:
            attach = True
        if not split_hatsuon and ch in HATSUON:
            attach = True
        if attach and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def kana_to_mms_romaji(kana: str, next_kana: str = "", is_particle_wa: bool = False, is_particle_e: bool = False) -> str:
    """Convert a single kana mora to clean lowercase ASCII romaji for MMS_FA."""
    if is_particle_wa and kana == "は":
        return "wa"
    if is_particle_e and kana == "へ":
        return "e"
    if kana == "を":
        return "o"
    if kana in ("っ", "ッ"):
        # Geminate consonant borrows next consonant if available
        if next_kana:
            nxt = "".join(x["hepburn"] for x in KKS.convert(next_kana)).lower()
            nxt = re.sub(r"[^a-z]", "", nxt)
            if nxt:
                return "t" if nxt[0] == "c" else nxt[0]
        return "t"
    # Handle trailing sokuon attached to kana (e.g. かっ, ばっ, ひゃっ)
    if len(kana) >= 2 and kana[-1] in ("っ", "ッ"):
        base = "".join(x["hepburn"] for x in KKS.convert(kana[:-1])).lower()
        base = re.sub(r"[^a-z]", "", base)
        gem = "t"
        if next_kana:
            nxt = "".join(x["hepburn"] for x in KKS.convert(next_kana)).lower()
            nxt = re.sub(r"[^a-z]", "", nxt)
            if nxt:
                gem = "t" if nxt[0] == "c" else nxt[0]
        return base + gem
    # Handle trailing chouon ー -> extend previous vowel
    if "ー" in kana:
        clean = kana.replace("ー", "")
        base = "".join(x["hepburn"] for x in KKS.convert(clean)).lower()
        base = re.sub(r"[^a-z]", "", base)
        if base and base[-1] in "aeiou":
            return base + base[-1]
        return base or "a"
    raw = "".join(x["hepburn"] for x in KKS.convert(kana)).lower()
    raw = raw.replace("'", "").replace("-", "")
    raw = re.sub(r"[^a-z]", "", raw)
    return raw or "a"


def split_english_word(word: str) -> Tuple[List[str], List[str], List[str]]:
    """
    Split an English word into karaoke surface syllables + (primary_romaji, alt_romaji).
    Preserves original casing of `word`.
    """
    low = word.lower()
    if low in ENG_KARAOKE_DICT:
        tmpl_syls, p_rom, a_rom = ENG_KARAOKE_DICT[low]
        # Re-apply exact original casing character-by-character
        if "".join(tmpl_syls).lower() == low and len("".join(tmpl_syls)) == len(word):
            cased = []
            pos = 0
            for s in tmpl_syls:
                cased.append(word[pos : pos + len(s)])
                pos += len(s)
            return cased, list(p_rom), list(a_rom)
        return [word], ["".join(p_rom)], ["".join(a_rom)]

    # Fallback: pyphen + cmudict
    surf_syls = ENG_HYPHEN.inserted(word).split("-")
    clean_low = re.sub(r"[^a-z']", "", low)
    if clean_low in CMU_DICT:
        phs = CMU_DICT[clean_low][0]
        v_pos = [i for i, p in enumerate(phs) if p.rstrip("012") in ARPABET_VOWELS]
        if v_pos:
            syl_phs = []
            prev_v = -1
            for idx, vi in enumerate(v_pos):
                if idx == 0:
                    syl_phs.append(phs[: vi + 1])
                else:
                    cons = phs[prev_v + 1 : vi]
                    if len(cons) > 1:
                        syl_phs[-1].append(cons[0])
                        syl_phs.append(cons[1:] + [phs[vi]])
                    else:
                        syl_phs.append(cons + [phs[vi]])
                prev_v = vi
            if prev_v < len(phs) - 1:
                syl_phs[-1].extend(phs[prev_v + 1 :])
            roms = ["".join(ARPABET_TO_ROMAJI.get(p.rstrip("012"), "") for p in sp) or "a" for sp in syl_phs]
            if len(roms) == len(surf_syls):
                return surf_syls, roms, roms
            return [word], ["".join(roms)], ["".join(roms)]

    rom = re.sub(r"[^a-z]", "", low) or "a"
    return [word], [rom], [rom]


@dataclass
class RubyItem:
    """One element inside a parsed lyric line."""
    kind: str  # 'kanji', 'kana', 'eng', 'space', 'left_punct', 'right_punct', 'other'
    surface: str
    # For kanji: list of mora readings (e.g. ['い','し','ず','え'])
    # For kana: [surface]
    # For eng: [surface] (one syllable per RubyItem)
    morae: List[str] = field(default_factory=list)
    romaji: List[str] = field(default_factory=list)
    alt_romaji: List[str] = field(default_factory=list)
    # Candidate alternative kanji-split specs for acoustic disambiguation
    ambig_group_id: Optional[int] = None
    in_parens: bool = False  # Whether inside (...) chorus/call section
    is_line_first_spoken: bool = False
    # Filled by align_engine & postprocess_rl:
    # For each mora (len == len(morae), or 1 for punct/space): start_ms, end_ms, conf
    starts_ms: List[float] = field(default_factory=list)
    ends_ms: List[float] = field(default_factory=list)
    confs: List[float] = field(default_factory=list)
    # Optional mid-line pause after this item (inserted by postprocess_rl):
    pause_after_ms: Optional[float] = None  # tail timestamp for [10|...]▨ or [10|...]space
    insert_placeholder_after: bool = False  # True -> emit [10|...]▨
    # Optional timing override constraints (set by align_engine when Gemini overrides apply):
    explicit_end_ms: Optional[float] = None  # Exact end from direct token override
    max_tail_ms: Optional[float] = None      # Upper tail search bound from window override


@dataclass
class ParsedLine:
    line_idx: int  # 0-based index in original file
    raw_text: str
    is_blank: bool
    items: List[RubyItem] = field(default_factory=list)
    has_parens: bool = False
    is_pure_parens: bool = False
    ambig_spans: List[Dict] = field(default_factory=list)


def _match_lexicon_at(text: str, pos: int, overrides: Dict[str, List[Tuple[str, str]]]) -> Optional[Tuple[int, List[Tuple[str, str]], Optional[str]]]:
    """
    Match longest entry in overrides or LYRIC_LEXICON starting at `pos`.
    Returns (consumed_kanji_len, [(kanji_chunk, reading), ...], matched_key) or None.
    Note: entries like '抱く' match '抱く' in context, consuming ONLY the kanji prefix '抱'!
    """
    # Check overrides first, then LYRIC_LEXICON, longest match first
    for source in (overrides, LYRIC_LEXICON):
        best_key = None
        for key in source:
            if text.startswith(key, pos):
                if best_key is None or len(key) > len(best_key):
                    best_key = key
        if best_key is not None:
            spec = source[best_key]
            kanji_consumed = sum(len(k) for k, _ in spec)
            return kanji_consumed, spec, best_key
    return None


def _janome_reading_for_line(line: str) -> List[Tuple[str, str, str]]:
    """Return Janome tokens (surface, pos_major, reading_hiragana) for fallback kanji reading & particle detection."""
    toks = []
    for t in JANOME.tokenize(line):
        pos_major = t.part_of_speech.split(",")[0]
        rd = t.reading if t.reading and t.reading != "*" else t.surface
        rd_hira = jaconv.kata2hira(rd)
        toks.append((t.surface, pos_major, rd_hira))
    return toks


def _split_kanji_reading_fallback(kanji_run: str, full_reading: str) -> List[Tuple[str, str]]:
    """Try to split a multi-kanji compound into per-kanji readings using pykakasi; fall back to grouped."""
    if len(kanji_run) == 1:
        return [(kanji_run, full_reading)]
    per = []
    for ch in kanji_run:
        if ch == "々" and per:
            per.append(("々", per[-1][1]))
        else:
            r = jaconv.kata2hira("".join(x["hira"] for x in KKS.convert(ch)))
            per.append((ch, r))
    if "".join(r for _, r in per) == full_reading:
        return per
    return [(kanji_run, full_reading)]


def auto_annotate_line(line: str, overrides: Optional[Dict[str, List[Tuple[str, str]]]] = None) -> Tuple[str, List[Dict]]:
    """
    Convert a plain Japanese/English lyric line into `{漢字|かな}` annotated text,
    while recording ambiguous kanji spans for acoustic CTC disambiguation.
    If the line already contains `{...|...}`, preserves existing annotations.
    """
    overrides = overrides or {}
    if "{" in line and "|" in line and "}" in line:
        return line, []

    janome_toks = _janome_reading_for_line(line)
    # Build character -> Janome token span map for fallback kanji reading
    char_to_jtok: Dict[int, Tuple[int, int, str, str]] = {}
    cur = 0
    for surf, pos_m, rd_hira in janome_toks:
        idx = line.find(surf, cur)
        if idx == -1:
            continue
        for k in range(idx, idx + len(surf)):
            char_to_jtok[k] = (idx, idx + len(surf), surf, rd_hira)
        cur = idx + len(surf)

    out_parts: List[str] = []
    ambig_records: List[Dict] = []
    i = 0
    n = len(line)

    while i < n:
        ch = line[i]
        if is_kanji(ch):
            # 1. Try curated lexicon / overrides
            m = _match_lexicon_at(line, i, overrides)
            if m is not None:
                consumed, spec, matched_key = m
                # Do NOT let a 1-kanji generic LYRIC_LEXICON entry (e.g. 天/今/前/声) slice into a longer
                # multi-kanji compound (e.g. 天井, 今夜, 前進) — let Janome read the full compound instead!
                in_longer_kanji = (
                    matched_key not in overrides
                    and len(matched_key) == 1
                    and (
                        (i + 1 < n and is_kanji(line[i + 1]))
                        or (i > 0 and is_kanji(line[i - 1]))
                    )
                )
                if not in_longer_kanji:
                    # Check if this matched key has acoustic disambiguation candidates (and isn't user-overridden)
                    if matched_key in AMBIGUOUS_CANDIDATES and matched_key not in overrides and len(AMBIGUOUS_CANDIDATES[matched_key]) > 1:
                        ambig_records.append({
                            "key": matched_key,
                            "char_pos": i,
                            "kanji_surface": line[i : i + consumed],
                            "candidates": AMBIGUOUS_CANDIDATES[matched_key],
                        })
                    for k_chunk, rd in spec:
                        out_parts.append(f"{{{k_chunk}|{rd}}}")
                    i += consumed
                    continue

            # 2. Fallback to Janome token (handles multi-kanji verbs like 取り戻そう & partial kanji runs cleanly!)
            if i in char_to_jtok:
                j0, j1, jsurf, jrd = char_to_jtok[i]
                rel = i - j0
                k_end = rel
                while k_end < len(jsurf) and is_kanji(jsurf[k_end]):
                    k_end += 1
                k_run = jsurf[rel:k_end]
                # Split jsurf into alternating kanji runs and literal kana runs to align jrd reliably
                segs = [(bool(is_kanji(s[0])), s, m_s.start(), m_s.end()) for m_s in re.finditer(r"[\u4e00-\u9fff々〆ヵヶ]+|[^\u4e00-\u9fff々〆ヵヶ]+", jsurf) for s in (m_s.group(0),)]
                rd_slice = ""
                if len(segs) > 1 and any(is_k for is_k, _, s0, _ in segs if s0 != rel):
                    pat_parts = []
                    target_group = -1
                    g_idx = 0
                    for is_k, seg_txt, s0, s1 in segs:
                        if is_k:
                            g_idx += 1
                            if s0 <= rel < s1:
                                target_group = g_idx
                            pat_parts.append("(.+?)")
                        else:
                            pat_parts.append(re.escape(jaconv.kata2hira(seg_txt)))
                    rm = re.match("^" + "".join(pat_parts) + "$", jrd)
                    if rm and target_group > 0:
                        grp = rm.group(target_group)
                        # If rel started mid-kanji-run (rare partial override), fall back to pykakasi
                        seg_match = next(s for s in segs if s[2] <= rel < s[3])
                        if seg_match[2] == rel and seg_match[3] == k_end:
                            rd_slice = grp
                if not rd_slice:
                    prefix_raw = jsurf[:rel]
                    suffix_raw = jsurf[k_end:]
                    if not any(is_kanji(c) for c in prefix_raw) and not any(is_kanji(c) for c in suffix_raw):
                        okurigana = jaconv.kata2hira(suffix_raw)
                        prefix_kana = jaconv.kata2hira(prefix_raw)
                        rd_slice = jrd
                        if prefix_kana and rd_slice.startswith(prefix_kana):
                            rd_slice = rd_slice[len(prefix_kana) :]
                        if okurigana and rd_slice.endswith(okurigana) and len(rd_slice) > len(okurigana):
                            rd_slice = rd_slice[: -len(okurigana)]
                if not rd_slice or any(is_kanji(c) for c in rd_slice):
                    rd_slice = jaconv.kata2hira("".join(x["hira"] for x in KKS.convert(k_run)))
                for k_chunk, rd in _split_kanji_reading_fallback(k_run, rd_slice):
                    out_parts.append(f"{{{k_chunk}|{rd}}}")
                i += len(k_run)
                continue

            # 3. Last resort: pykakasi single char
            rd = jaconv.kata2hira("".join(x["hira"] for x in KKS.convert(ch)))
            out_parts.append(f"{{{ch}|{rd}}}")
            i += 1
        else:
            out_parts.append(ch)
            i += 1

    return "".join(out_parts), ambig_records


def _detect_particle_positions(plain_line: str) -> Tuple[set, set]:
    """Return sets of character indices in plain_line that are particle は(wa) or へ(e)."""
    wa_pos, e_pos = set(), set()
    cur = 0
    for t in JANOME.tokenize(plain_line):
        surf = t.surface
        idx = plain_line.find(surf, cur)
        if idx == -1:
            continue
        pos = t.part_of_speech.split(",")[0]
        if pos == "助詞":
            if surf == "は":
                wa_pos.add(idx)
            elif surf == "へ":
                e_pos.add(idx)
        cur = idx + len(surf)
    return wa_pos, e_pos


def parse_annotated_line(
    line_idx: int,
    raw_line: str,
    annotated_line: str,
    ambig_records: Optional[List[Dict]] = None,
    split_hatsuon: bool = True,
) -> ParsedLine:
    """
    Parse a `{漢字|かな}`-annotated line into structured `RubyItem` tokens ready for alignment & RL export.
    Handles:
    - Paired/mid-line left & right symbols (including quote toggling `"WE　ARE"`, `"Rose" shouts so loud!`)
    - Merging consecutive right symbols (`!)`, `！)`, `…)`) into ONE `right_punct` item
    - `っ` attached after kana, split after kanji
    - `ん` split by default
    - Particle `は`->wa, `へ`->e
    - `in_parens` flag tracking for chorus/call-and-response overlap handling
    """
    if not raw_line.strip():
        return ParsedLine(line_idx=line_idx, raw_text=raw_line, is_blank=True)

    wa_pos, e_pos = _detect_particle_positions(raw_line)

    # Tokenize annotated_line into segments: {k|r} or plain chars
    raw_chunks = re.split(r"(\{[^{}|]+\|[^{}|]+\})", annotated_line)

    # First pass: build raw atomic items while tracking position in raw_line and quote/paren state
    items: List[RubyItem] = []
    in_parens = False
    in_double_quote = False
    plain_cursor = 0
    prev_was_kanji = False

    def flush_eng_word(word: str, trailing_comma: str, cur_in_parens: bool):
        surf_syls, p_roms, a_roms = split_english_word(word)
        for si, (syl, pr, ar) in enumerate(zip(surf_syls, p_roms, a_roms)):
            disp = syl + (trailing_comma if si == len(surf_syls) - 1 else "")
            items.append(RubyItem(
                kind="eng",
                surface=disp,
                morae=[syl],
                romaji=[pr],
                alt_romaji=[ar],
                in_parens=cur_in_parens,
            ))

    for chunk in raw_chunks:
        if not chunk:
            continue
        if chunk.startswith("{") and chunk.endswith("}") and "|" in chunk:
            k_surf, k_ruby = chunk[1:-1].split("|", 1)
            k_ruby_hira = jaconv.kata2hira(k_ruby)
            morae = split_mora(k_ruby_hira, split_sokuon=False, split_hatsuon=split_hatsuon)
            items.append(RubyItem(
                kind="kanji",
                surface=k_surf,
                morae=morae,
                romaji=[],  # filled in second pass once next mora is known
                alt_romaji=[],
                in_parens=in_parens,
            ))
            plain_cursor += len(k_surf)
            prev_was_kanji = True
            continue

        # Plain text chunk: scan character by character
        ci = 0
        cn = len(chunk)
        while ci < cn:
            ch = chunk[ci]
            if ch in (" ", "　"):
                items.append(RubyItem(kind="space", surface=ch, in_parens=in_parens))
                plain_cursor += 1
                prev_was_kanji = False
                ci += 1
            elif ch in LEFT_OPEN_SYMS:
                if ch in ("(", "（"):
                    in_parens = True
                items.append(RubyItem(kind="left_punct", surface=ch, in_parens=in_parens))
                plain_cursor += 1
                prev_was_kanji = False
                ci += 1
            elif ch in QUOTE_CHARS:
                if ch == "“" or (ch == '"' and not in_double_quote):
                    in_double_quote = True
                    items.append(RubyItem(kind="left_punct", surface=ch, in_parens=in_parens))
                else:
                    in_double_quote = False
                    # Merge with immediately preceding right_punct if any
                    if items and items[-1].kind == "right_punct":
                        items[-1].surface += ch
                    else:
                        items.append(RubyItem(kind="right_punct", surface=ch, in_parens=in_parens))
                plain_cursor += 1
                prev_was_kanji = False
                ci += 1
            elif ch in ELONGATION_SYMS:
                # Elongation markers (…, ―, —, ～, 〜) attach directly to the preceding syllable
                # without their own timestamp tag or +50ms delay.
                if items and items[-1].kind == "elong_sym":
                    items[-1].surface += ch
                else:
                    items.append(RubyItem(kind="elong_sym", surface=ch, in_parens=in_parens))
                plain_cursor += 1
                prev_was_kanji = False
                ci += 1
            elif ch in RIGHT_CLOSE_SYMS:
                if ch in (")", "）"):
                    cur_p = in_parens
                    in_parens = False
                else:
                    cur_p = in_parens
                # Merge consecutive right boundary symbols (e.g. `!)`, `！)`)
                if items and items[-1].kind == "right_punct":
                    items[-1].surface += ch
                else:
                    items.append(RubyItem(kind="right_punct", surface=ch, in_parens=cur_p))
                plain_cursor += 1
                prev_was_kanji = False
                ci += 1
            elif is_ascii_letter(ch):
                # Consume full English word (including internal apostrophe/hyphen like One's, Ba-BanG)
                w_start = ci
                while ci < cn and (is_ascii_letter(chunk[ci]) or (chunk[ci] in ("'", "-") and ci + 1 < cn and is_ascii_letter(chunk[ci + 1]))):
                    ci += 1
                word = chunk[w_start:ci]
                # Attach mid-phrase comma right onto word (e.g. "Showing," matching TARINAI/Drive Your Heart)
                trailing_comma = ""
                if ci < cn and chunk[ci] in (",", "、"):
                    trailing_comma = chunk[ci]
                    ci += 1
                flush_eng_word(word, trailing_comma, in_parens)
                plain_cursor += len(word) + len(trailing_comma)
                prev_was_kanji = False
            elif is_kana(ch):
                # Consume contiguous kana run, respecting prev_was_kanji for leading っ
                k_start = ci
                while ci < cn and is_kana(chunk[ci]):
                    ci += 1
                kana_run = chunk[k_start:ci]
                # Sokuon (っ/ッ) immediately following a kanji attaches directly to the preceding {kanji|...}
                # without its own [1|...] timestamp tag (e.g. {持|[1|...]も}っ[1|...]て), matching RL / pppwow 100%.
                pos_base = plain_cursor
                run_idx = 0
                if prev_was_kanji and kana_run[0] in SOKUON:
                    items.append(RubyItem(
                        kind="sokuon_attach",
                        surface=kana_run[0],
                        in_parens=in_parens,
                    ))
                    run_idx = 1
                if run_idx < len(kana_run):
                    sub = kana_run[run_idx:]
                    morae = split_mora(sub, split_sokuon=False, split_hatsuon=split_hatsuon)
                    off = pos_base + run_idx
                    for m in morae:
                        it = RubyItem(kind="kana", surface=m, morae=[m], in_parens=in_parens)
                        # Tag particle info on item temporarily via alt_romaji marker or attr
                        if len(m) == 1 and off in wa_pos:
                            it.romaji = ["wa"]
                            it.alt_romaji = ["wa"]
                        elif len(m) == 1 and off in e_pos:
                            it.romaji = ["e"]
                            it.alt_romaji = ["e"]
                        items.append(it)
                        off += len(m)
                plain_cursor += len(kana_run)
                prev_was_kanji = False
            else:
                # Commas or misc symbols
                if ch in (",", "、") and items and items[-1].kind in ("kana", "kanji", "eng"):
                    items[-1].surface += ch
                else:
                    items.append(RubyItem(kind="other", surface=ch, in_parens=in_parens))
                plain_cursor += 1
                prev_was_kanji = False
                ci += 1

    # Second pass: fill romaji for all kanji & kana items with next-mora lookahead (for っ gemination)
    spoken_mora_stream: List[Tuple[int, int, str]] = []
    for idx, it in enumerate(items):
        if it.kind in ("kanji", "kana"):
            for mi, m in enumerate(it.morae):
                spoken_mora_stream.append((idx, mi, m))
        elif it.kind == "eng":
            spoken_mora_stream.append((idx, 0, it.romaji[0] if it.romaji else it.surface))

    next_mora_map: Dict[Tuple[int, int], str] = {}
    for si in range(len(spoken_mora_stream) - 1):
        idx, mi, _ = spoken_mora_stream[si]
        next_mora_map[(idx, mi)] = spoken_mora_stream[si + 1][2]

    first_spoken_marked = False
    for idx, it in enumerate(items):
        if it.kind in ("kanji", "kana", "eng"):
            if not first_spoken_marked:
                it.is_line_first_spoken = True
                first_spoken_marked = True
        if it.kind in ("kanji", "kana"):
            if it.romaji:  # already filled (particle wa/e)
                continue
            roms = []
            for mi, m in enumerate(it.morae):
                nxt = next_mora_map.get((idx, mi), "")
                roms.append(kana_to_mms_romaji(m, next_kana=nxt))
            it.romaji = roms
            it.alt_romaji = list(roms)

    has_parens = any(it.in_parens for it in items)
    spoken_items = [it for it in items if it.kind in ("kanji", "kana", "eng")]
    is_pure_parens = bool(spoken_items) and all(it.in_parens for it in spoken_items)

    return ParsedLine(
        line_idx=line_idx,
        raw_text=raw_line,
        is_blank=False,
        items=items,
        has_parens=has_parens,
        is_pure_parens=is_pure_parens,
        ambig_spans=ambig_records or [],
    )


def normalize_paren_spacing(raw_line: str) -> str:
    """
    Ensure there is a full-width space '　' between parenthesized backing vocals `(...)`/`（...）`
    and immediately adjacent lead vocal text (e.g. `(Shout out!)ありのまま` -> `(Shout out!)　ありのまま`,
    `永遠に(永遠に)` -> `永遠に　(永遠に)`). Leaves existing spaces and trailing punctuation untouched.
    """
    if not raw_line.strip():
        return raw_line
    # Insert full-width space after closing paren ONLY if followed by an actual non-space, non-closing-punct char
    out = re.sub(
        r"([\)）])(?=[^\s\u3000\)）!！?？…⋯―—～〜」』\]】〉》\"”|}])",
        "\\1\u3000",
        raw_line,
    )
    # Insert full-width space before opening paren ONLY if preceded by an actual non-space, non-opening-punct char
    out = re.sub(
        r"(?<=[^\s\u3000\(（「『\[【〈《\"“{|])([\(（])",
        "\u3000\\1",
        out,
    )
    return out


def parse_lyrics_file(
    txt_path: Path,
    overrides_path: Optional[Path] = None,
    split_hatsuon: bool = True,
    auto_space_parens: bool = True,
) -> Tuple[List[ParsedLine], List[str]]:
    """
    Load raw or pre-annotated lyrics file, return (parsed_lines, annotated_text_lines).
    Accepts either flat reading overrides JSON or unified JSON with a `"readings"` key.
    """
    overrides: Dict[str, List[Tuple[str, str]]] = {}
    if overrides_path and overrides_path.exists():
        raw_ov = json.loads(overrides_path.read_text(encoding="utf-8"))
        if isinstance(raw_ov, dict) and "readings" in raw_ov and isinstance(raw_ov["readings"], dict):
            raw_ov = raw_ov["readings"]
        if isinstance(raw_ov, dict):
            for k, v in raw_ov.items():
                if isinstance(v, list) and v and isinstance(v[0], (list, tuple)):
                    overrides[k] = [(pair[0], pair[1]) for pair in v]

    raw_lines = [l.rstrip("\r\n") for l in txt_path.read_text(encoding="utf-8-sig").splitlines()]
    parsed_lines: List[ParsedLine] = []
    annotated_lines: List[str] = []

    for idx, raw in enumerate(raw_lines):
        if not raw.strip():
            parsed_lines.append(ParsedLine(line_idx=idx, raw_text="", is_blank=True))
            annotated_lines.append("")
            continue
        clean_raw = raw.strip(" \t")
        norm_raw = normalize_paren_spacing(clean_raw) if auto_space_parens else clean_raw
        ann, ambigs = auto_annotate_line(norm_raw, overrides=overrides)
        annotated_lines.append(ann)
        pl = parse_annotated_line(idx, norm_raw, ann, ambig_records=ambigs, split_hatsuon=split_hatsuon)
        parsed_lines.append(pl)

    return parsed_lines, annotated_lines
