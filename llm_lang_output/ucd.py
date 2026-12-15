"""UCD 17.0 script/Script_Extensions loader, pinned provenance, profile definitions, and oracle."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import numpy as np

(CP_FORBIDDEN, CP_NEUTRAL, CP_BASE_GENERAL, CP_BASE_KANA, CP_BASE_CYRL,
 CP_COMB_GENERAL, CP_COMB_KANA, CP_COMB_CYRL) = range(8)

UCD_VERSION = "UCD-17.0.0"
PINNED_UCD17_SHA256 = "8b8c633595741bfa859cf4ac655d26c4ddbe15c44b2d144cd77362cb9b1515fc"
_PKG_UCD_DIR = Path(__file__).resolve().parent / "_assets" / "ucd17"
_REPO_UCD_DIR = Path(__file__).resolve().parent.parent / "assets" / "ucd17"
DEFAULT_UCD_DIR = _REPO_UCD_DIR if _REPO_UCD_DIR.is_dir() else _PKG_UCD_DIR

_CJK_STRUCTURAL = ((0x2FF0, 0x2FFF), (0x31C0, 0x31EF))
# Curated single technical/science symbols only (Design §5/§11: μm, Ω, π, Δ, Σ) — NOT full Greek prose!
_TECH_SYMBOLS = np.array([0x00B5, 0x03BC, 0x2126, 0x03A9, 0x03C0, 0x0394, 0x03A3], dtype=np.int32)
# Explicitly allowed emoji/joiner controls ONLY after a valid base (enables 👩‍💻, 1️⃣ while banning U+202E bidi!)
_EMOJI_JOIN_COMB = np.array([0x200D, 0xFE0E, 0xFE0F], dtype=np.int32)
_CJK_PUNCT = frozenset(("Hani", "Hira", "Kana", "Hang", "Bopo"))
_KANA_ONLY_COMB = (0x3099, 0x309A)
_LINE_RE = re.compile(r"^([0-9A-Fa-f]+)(?:\.\.([0-9A-Fa-f]+))?\s*;\s*([^#]+?)(?:\s*#\s*([A-Za-z][A-Za-z&]).*)?$")


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    allowed_scripts: frozenset[str]
    allow_cjk_punct: bool = False
    allow_kana_base: bool = False
    allow_cyrl_base: bool = False
    allow_tech_symbols: bool = True
    ascii_latin_only: bool = False
    version: str = "q4lp-profile-v4"


PROFILES: dict[str, ProfileSpec] = {
    "ko": ProfileSpec("ko", frozenset(("Hang", "Latn")), allow_cjk_punct=True, ascii_latin_only=True),
    "ko-cjk": ProfileSpec("ko-cjk", frozenset(("Hang", "Hani", "Hira", "Kana", "Latn")), allow_cjk_punct=True, allow_kana_base=True, ascii_latin_only=True),
    **{k: ProfileSpec(k, frozenset(("Latn",))) for k in ("en", "de", "fr", "es", "pl", "vi", "sr-Latn")},
    **{k: ProfileSpec(k, frozenset(("Cyrl", "Latn")), allow_cyrl_base=True, ascii_latin_only=True) for k in ("ru", "uk", "sr-Cyrl")},
    "ru-strict-script": ProfileSpec("ru-strict-script", frozenset(("Cyrl",)), allow_cyrl_base=True),
    "ja": ProfileSpec("ja", frozenset(("Hani", "Hira", "Kana", "Latn")), allow_cjk_punct=True, allow_kana_base=True, ascii_latin_only=True),
    "zh-Hans": ProfileSpec("zh-Hans", frozenset(("Hani", "Latn")), allow_cjk_punct=True, ascii_latin_only=True),
    "zh-Hant": ProfileSpec("zh-Hant", frozenset(("Hani", "Bopo", "Latn")), allow_cjk_punct=True, ascii_latin_only=True),
}
LANG_TO_PROFILE: dict[str, str] = {k.lower(): k for k in PROFILES} | {"zh": "zh-Hans", "zh-cn": "zh-Hans", "zh-tw": "zh-Hant", "sr": "sr-Cyrl"}


@dataclass(frozen=True)
class UcdDatabase:
    version: str
    sha256: str
    script_codes: tuple[str, ...]
    script_id: np.ndarray
    gc_kind: np.ndarray  # 0=Cn, 1=Cc/Cf/Cs/Co, 2=Mn/Mc/Me, 3=Z/P, 4=Base
    sc_gk_key: np.ndarray
    scx_ranges: tuple[tuple[int, int, frozenset[str]], ...]


@lru_cache(maxsize=4)
def load_ucd(ucd_dir: Path = DEFAULT_UCD_DIR, *, verify_pin: bool = True) -> UcdDatabase:
    pva, sc_raw, scx_raw = ((ucd_dir / f).read_bytes() for f in ("PropertyValueAliases.txt", "Scripts.txt", "ScriptExtensions.txt"))
    digest = hashlib.sha256(pva + sc_raw + scx_raw).hexdigest()
    if verify_pin and digest != PINNED_UCD17_SHA256:
        raise ValueError(f"UCD 17.0 digest mismatch: got {digest}, expected {PINNED_UCD17_SHA256}")

    short_by_long: dict[str, str] = {}
    for line in pva.decode("utf-8").splitlines():
        if line.startswith(("sc ;", "sc;")):
            parts = [p.strip() for p in line.split(";")]
            if len(parts) >= 3:
                short_by_long[parts[2]] = short_by_long[parts[1]] = parts[1]

    codes, code_to_id = ["Zzzz"], {"Zzzz": 0}
    sc_id = np.zeros(0x110000, dtype=np.uint16)
    gk = np.zeros(0x110000, dtype=np.uint8)
    for line in sc_raw.decode("utf-8").splitlines():
        m = _LINE_RE.match(line) if line and line[0] != "#" else None
        if not m:
            continue
        lo, hi = int(m.group(1), 16), int(m.group(2) or m.group(1), 16)
        sc = short_by_long.get(m.group(3).strip(), m.group(3).strip())
        sid = code_to_id.setdefault(sc, len(codes))
        if sid == len(codes):
            codes.append(sc)
        sc_id[lo : hi + 1] = sid
        gc = m.group(4) or ""
        # Include Me (enclosing marks like U+0488, U+20E3) in combining marks; block Cf (bidi U+202E!)
        gk[lo : hi + 1] = (
            2 if gc in ("Mn", "Mc", "Me") else
            1 if gc in ("Cc", "Cf", "Cs", "Co") else
            3 if gc[:1] in ("Z", "P") else 4
        )

    scx_ranges = []
    for line in scx_raw.decode("utf-8").splitlines():
        m = _LINE_RE.match(line) if line and line[0] != "#" else None
        if m:
            scx_ranges.append((int(m.group(1), 16), int(m.group(2) or m.group(1), 16), frozenset(m.group(3).split())))

    return UcdDatabase(UCD_VERSION, digest, tuple(codes), sc_id, gk, sc_id * np.uint16(5) + gk, tuple(scx_ranges))


@lru_cache(maxsize=32)
def build_cp_class_table(profile_name: str, ucd_dir: Path = DEFAULT_UCD_DIR) -> tuple[np.ndarray, int]:
    if profile_name not in PROFILES:
        raise ValueError(f"unknown language profile: {profile_name!r}")
    spec, db = PROFILES[profile_name], load_ucd(ucd_dir)
    common_id, inh_id = db.script_codes.index("Zyyy"), db.script_codes.index("Zinh")

    lut = np.zeros(len(db.script_codes) * 5, dtype=np.uint8)
    for sid, code in enumerate(db.script_codes):
        if code in spec.allowed_scripts or code == "Zyyy":
            if spec.allow_cyrl_base and code == "Cyrl":
                lut[sid * 5 + 2] = CP_COMB_CYRL
                lut[sid * 5 + 3] = CP_NEUTRAL
                lut[sid * 5 + 4] = CP_BASE_CYRL
            elif spec.allow_kana_base and code in ("Hira", "Kana"):
                lut[sid * 5 + 2] = CP_COMB_KANA
                lut[sid * 5 + 3] = CP_NEUTRAL
                lut[sid * 5 + 4] = CP_BASE_KANA
            else:
                lut[sid * 5 + 2] = CP_COMB_GENERAL
                lut[sid * 5 + 3] = CP_NEUTRAL
                lut[sid * 5 + 4] = CP_BASE_GENERAL
        elif code == "Zinh":
            lut[sid * 5 + 2] = CP_COMB_GENERAL

    cls = lut[db.sc_gk_key]
    for lo, hi, scx in db.scx_ranges:
        sl_sc = db.script_id[lo : hi + 1]
        sl_gk = db.gc_kind[lo : hi + 1]
        is_ci = (sl_sc == common_id) | (sl_sc == inh_id)
        if not (scx & spec.allowed_scripts):
            # allow_cjk_punct ONLY permits punctuation (gc_kind == 3, e.g. 、), NEVER Lm (U+30FC ー)!
            if spec.allow_cjk_punct and (scx & _CJK_PUNCT):
                cls[lo : hi + 1][is_ci & (sl_gk != 3)] = CP_FORBIDDEN
            else:
                cls[lo : hi + 1][is_ci] = CP_FORBIDDEN
        elif spec.allow_cyrl_base and scx == frozenset(("Cyrl",)):
            # Script_Extensions exclusively Cyrl combining marks require Cyrillic base!
            cls[lo : hi + 1][is_ci & (sl_gk == 2)] = CP_COMB_CYRL

    for cp in _KANA_ONLY_COMB:
        cls[cp] = CP_COMB_KANA if spec.allow_kana_base else CP_FORBIDDEN
    if spec.ascii_latin_only:
        latn_id = db.script_codes.index("Latn")
        cls[0x80:][db.script_id[0x80:] == latn_id] = CP_FORBIDDEN
    if spec.allow_tech_symbols:
        cls[_TECH_SYMBOLS] = CP_BASE_GENERAL
    cls[_EMOJI_JOIN_COMB] = CP_COMB_GENERAL

    cls[0x00:0x20] = CP_FORBIDDEN
    cls[[0x09, 0x0A, 0x0D]] = CP_NEUTRAL
    cls[0x7F:0xA0] = CP_FORBIDDEN
    cls[0xD800:0xE000] = CP_FORBIDDEN
    cls[0xFFFD] = CP_FORBIDDEN
    for lo, hi in _CJK_STRUCTURAL:
        cls[lo : hi + 1] = CP_FORBIDDEN
    cls.setflags(write=False)

    num_roots = 2 + (1 if spec.allow_kana_base else 0) + (1 if spec.allow_cyrl_base else 0)
    return cls, num_roots


def step_reference_root(root: int, cp: int, cls: np.ndarray, num_roots: int) -> int | None:
    """Pure-Python root transition for a single Unicode codepoint."""
    c = int(cls[cp])
    if c == CP_FORBIDDEN:
        return None
    if c == CP_NEUTRAL:
        return 0
    if c == CP_BASE_GENERAL:
        return 1
    if c == CP_BASE_KANA:
        return 2 if num_roots >= 3 else None
    if c == CP_BASE_CYRL:
        return 3 if num_roots >= 4 else (2 if num_roots == 3 else None)
    if c == CP_COMB_GENERAL:
        return None if root == 0 else root
    if c == CP_COMB_KANA:
        return 2 if (num_roots >= 3 and root == 2) else None
    if c == CP_COMB_CYRL:
        cyrl_r = 3 if num_roots >= 4 else (2 if num_roots == 3 else -1)
        return cyrl_r if root == cyrl_r else None
    return None


def reference_allowed_bytes(raw: bytes, profile_name: str, ucd_dir: Path = DEFAULT_UCD_DIR, *, start_root: int = 0) -> bool:
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return False
    cls, nr = build_cp_class_table(profile_name, ucd_dir)
    root: int | None = start_root
    for ch in text:
        root = step_reference_root(root, ord(ch), cls, nr)
        if root is None:
            return False
    return True
