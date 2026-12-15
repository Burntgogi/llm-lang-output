"""Request intent router (v0.2.1 Script Lattice / Invariant U), calibrated language-drift detector, and sealed verifier."""
from __future__ import annotations
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Callable
from .engine import VisibleStreamGuard, VisibleStreamViolation
from .ucd import DEFAULT_UCD_DIR, LANG_TO_PROFILE, PROFILES

VALID_MODES = frozenset(("auto", "strict", "sealed", "off"))
VALID_TOOL_POLICIES = frozenset(("passthrough", "ascii_plus_target"))
_EXCLUDED_RE = re.compile(r"```.*?```|`[^`\n]+`|https?://\S+|www\.\S+|(?:[A-Za-z]:\\|/(?:home|usr|var|etc|tmp|opt)/)[^\s\"'<>]+", re.S | re.I)
# Known agent/harness XML boilerplate tags (single-line or multi-line)
_HARNESS_TAG_NAMES = (
    "system-reminder", "t3_code_instructions", "environment_context", "tool_result", "tool_response",
    "available_skills", "user_rules", "ADDITIONAL_METADATA", "SYSTEM_MESSAGE", "runtime_info",
    "pull_request_linking", "artifacts", "messaging", "mcp_servers", "subagents", "skills",
)
_HARNESS_BLOCK_RE = re.compile(
    r"<(?P<tag>" + "|".join(_HARNESS_TAG_NAMES) + r")\b[^>]*>.*?</(?P=tag)>",
    re.S | re.I,
)
# Structural linear-time matcher for arbitrary unknown multi-line wrapper tags (e.g. <ide_selection>\n...\n</ide_selection>)
_OPEN_TAG_RE = re.compile(r"<([A-Za-z][A-Za-z0-9_:-]{1,40})(?:\s[^>\n]{0,200})?>")
_USER_REQ_INNER_RE = re.compile(r"<user_request\b[^>]*>(.*?)</user_request>", re.S | re.I)
# Matched quote pairs only (prevents mismatched delimiter over-capture!)
_QUOTED_RE = re.compile(r'"([^"\n]{1,64})"|\'([^\'\n]{1,64})\'|‘([^’\n]{1,64})’|“([^”\n]{1,64})”|「([^」\n]{1,64})」|『([^』\n]{1,64})』')
_PRESERVE_RE = re.compile(r"그대로|원문\s*그대로|보존|유지|변경하지\s*말|원래\s*(?:단어|표현|표기|글자)|인용|keep\s+verbatim|preserve\s+exact|quote\s+(?:the\s+)?original", re.I)
_MULTI_RE = re.compile(r"한영\s*병렬|병렬\s*표|bilingual\s+table|side-by-side\s+translation", re.I)
_SCRIPTS = {k: re.compile(p) for k, p in (
    ("hang", r"[\u1100-\u11FF\u3130-\u318F\uAC00-\uD7A3]"),
    ("han", r"[\u3400-\u9FFF\uF900-\uFAFF\U00020000-\U0003347F]"),
    ("kana", r"[\u3040-\u30FF]"),
    ("cyrl", r"[\u0400-\u052F]"),
    ("arab", r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]"),
    ("other", r"[\u0590-\u05FF\u0900-\u097F\u0E00-\u0E7F]"),
    ("latn", r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]"),
)}

_KO_VERB = r"(?:로만|만으로|로|만)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력"
_EN_VERB = r"\b(?:answer|respond|reply|write|explain|summarize|output|speak|translate(?:\s+\w+){0,3})\s+(?:only\s+)?(?:in|into)\s+"
_DIRECTIVES: tuple[tuple[str, re.Pattern[str]], ...] = tuple((k, re.compile(p, re.I)) for k, p in (
    ("ko", r"(?:한국어|우리말|한글)(?:로만|만으로|으로만|로|만|으로)\s*(?:답|대답|써|쓰|작성|번역|설명|요약|출력|말해|정리|응답|표시|사용(?:해|하|하세|하라))|" + _EN_VERB + r"Korean\b|\buse\s+Korean\b|\bKorean\s+only\b"),
    ("en", r"(?:영어|영문)" + _KO_VERB + r"|말해|정리)|" + _EN_VERB + r"English\b"),
    ("de", r"독일어" + _KO_VERB + r")|" + _EN_VERB + r"German\b|\bauf\s+Deutsch\b"),
    ("fr", r"프랑스어" + _KO_VERB + r")|" + _EN_VERB + r"French\b|\ben\s+fran[cç]ais\b"),
    ("es", r"스페인어" + _KO_VERB + r")|" + _EN_VERB + r"Spanish\b|\ben\s+espa[nñ]ol\b"),
    ("vi", r"베트남어" + _KO_VERB + r")|" + _EN_VERB + r"Vietnamese\b|bằng\s+tiếng\s+Việt"),
    ("ru", r"러시아어" + _KO_VERB + r"|번역해)|" + _EN_VERB + r"Russian\b|на\s+русском"),
    ("uk", r"우크라이나어" + _KO_VERB + r")|" + _EN_VERB + r"Ukrainian\b|українською"),
    ("pl", r"폴란드어" + _KO_VERB + r")|" + _EN_VERB + r"Polish\b|\bpo\s+polsku\b"),
    ("sr-Cyrl", r"\b(?:sr-Cyrl|Serbian\s+Cyrillic)\b|세르비아어\s*키릴"),
    ("sr-Latn", r"\b(?:sr-Latn|Serbian\s+Latin)\b|세르비아어\s*라틴"),
    ("ja", r"일본어" + _KO_VERB + r")|" + _EN_VERB + r"Japanese\b|日本語で"),
    ("zh-Hans", r"(?:중국어|간체자|간체)" + _KO_VERB + r")|" + _EN_VERB + r"(?:Simplified\s+)?Chinese\b|用(?:简体)?中文"),
    ("zh-Hant", r"(?:번체자|번체|대만어)" + _KO_VERB + r")|\b(?:in|into)\s+Traditional\s+Chinese\b|用繁體中文"),
))

_NEG_BEFORE_RE = re.compile(r"(?:\b(?:don'?t|do\s+not|never|not|avoid|stop)\s*)$", re.I)
_NEG_AFTER_RE = re.compile(r"^(?:\w{0,4}(?:지\s*말|지\s*마|말고|말아|금지|안\s*돼|않))", re.I)
# Korean attributive/descriptive endings that indicate a MENTION rather than an imperative output directive
# e.g., "일본어로 작성된 이유", "중국어로 출력되는 버그", "영어로 쓰인 로그"
_ATTR_AFTER_RE = re.compile(r"^(?:된|되는|되어|되서|돼|됐|쓰인|인|적힌|나온|나오는|였던|이었|였|했던|하는\s*(?:버그|이유|문제|현상|오류|증상|로그|문서))")

# Common English translation directive parser (supports Windows paths with `:` / `.` / `\` in object)
_TRANSLATE_LANG_MAP: dict[str, str] = {
    "korean": "ko",
    "english": "en",
    "german": "de",
    "french": "fr",
    "spanish": "es",
    "vietnamese": "vi",
    "russian": "ru",
    "ukrainian": "uk",
    "polish": "pl",
    "serbian cyrillic": "sr-Cyrl",
    "serbian latin": "sr-Latn",
    "japanese": "ja",
    "simplified chinese": "zh-Hans",
    "traditional chinese": "zh-Hant",
    "chinese": "zh-Hans",
}
_LANG_ALT = "|".join(re.escape(k) for k in sorted(_TRANSLATE_LANG_MAP, key=len, reverse=True))
_TRANSLATE_FROM_TO_RE = re.compile(
    rf"\btranslate\b[^\n\r!?;]{{0,512}}?\bfrom\s+(?P<src>{_LANG_ALT})\s+(?:to|into)\s+(?P<dst>{_LANG_ALT})\b",
    re.I,
)
_TRANSLATE_TO_RE = re.compile(
    rf"\btranslate\b[^\n\r!?;]{{0,200}}?\b(?:only\s+)?(?:into|to)\s+(?P<dst>{_LANG_ALT})\b",
    re.I,
)
_CAUTION_HAN_CTX_RE = re.compile(
    r"(?:누출|금지|주의|예시|파편|치환|버그|오류|섞지|피해|말라|제거|차단|방지|"
    r"\b(?:leak|leaks|leaking|avoid|stray|fragment|fragments|bug|bugs|corrupt|corrupted|example|examples|such\s+as|e\.g\.|like)\b)",
    re.I,
)
_HAN_RUN_RE = re.compile(r"[\u3400-\u9FFF\uF900-\uFAFF\U00020000-\U0003347F]+")

# Simplified-only vs Traditional-only high-frequency discriminators
_ZH_SIMP_CHARS = set("简体验语言书写测试为这国学发时实对会来与从进动经关电现机业点问说长开产高关种给义认")
_ZH_TRAD_CHARS = set("簡體言語書寫測試為這國學發時實對會來與從進動經關電現機業點問說長開產高種給義認繁漢")

_WORDS = {k: frozenset(v.split()) for k, v in {
    "en": "the and that this with from for are was were have has not but which would there their about into should however because therefore conclusion summary finally done in of to is it on as by or an at be why how what when where can does do explain describe write sentences",
    "de": "der die das und ist nicht mit eine einen einer einem auf für werden wird auch sich dass oder aber nach über durch kann sind schließlich zusammenfassend",
    "fr": "les des une est que dans pour pas sur avec plus par sont mais comme cette nous vous être fait aussi tout donc enfin cependant",
    "es": "los las una que con por para del como pero más sus sobre este esta también entre desde puede son está porque finalmente embargo",
    "pl": "jest oraz przez dla się nie tak jak lub ale czy też przy przed pod nad bez między podczas ponieważ dlatego również można które który która podsumowanie",
    "vi": "của và là trong cho với không được một các này những người khi đến như nhưng vì nên cuối cùng kết luận",
    "sr-Latn": "je su da za na sa od koji koja koje ili ali kao nije može što tako ovaj ova ovo kroz prema dakle zaključak",
    "ru": "и в не на что с по это как к но из у за от для при или также чтобы если быть может которые однако таким образом итоге",
    "uk": "і в не на що з по це як до але із у за від для при або також щоб якщо бути може які проте отже підсумку",
    "sr-Cyrl": "је су да за на са од који која које или али као није може што тако овај ова ово кроз према дакле закључак",
}.items()}
_UNIQUE = {
    "ru": set("ыэъё"), "uk": set("іїєґ"), "sr-Cyrl": set("ђјљњћџ"),
    "de": set("äöüß"), "fr": set("àâçéèêëîïôùûüœæ"), "es": set("áéíóúñ¿¡"), "pl": set("ąćęłńóśźż"),
    "sr-Latn": set("čćđšž"), "vi": set("ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ"),
}
_PROMPTS = {
    "ko": "최종 가시 답변의 모든 자연어 설명·전환·결론을 한국어로 작성하라. 명시된 고유명사·코드·인용만 원문 보존하고 한자·키릴 문자를 섞지 마라.",
    "en": "Write the entire visible final answer in English, including transitions and conclusion.",
    "de": "Schreibe die gesamte sichtbare Antwort einschließlich Schlussfolgerung auf Deutsch.",
    "fr": "Rédige toute la réponse visible en français, y compris la conclusion.",
    "es": "Escribe toda la respuesta visible en español, incluida la conclusión.",
    "pl": "Napisz całą widoczną odpowiedź wyłącznie po polsku, łącznie z podsumowaniem.",
    "vi": "Hãy viết toàn bộ câu trả lời hiển thị bằng tiếng Việt, bao gồm cả phần kết luận.",
    "ru": "Напиши весь видимый ответ целиком на русском языке, включая заключительный абзац.",
    "uk": "Напиши всю видиму відповідь українською мовою до самого кінця.",
    "sr-Cyrl": "Напиши цео видљиви одговор на српском језику ћирилицом.",
    "sr-Latn": "Napiši ceo vidljivi odgovor na srpskom jeziku latinicom.",
    "ja": "最終的な可視回答はすべて自然な日本語で記述してください。",
    "zh-Hans": "请全程使用简体中文撰写最终可见回答。",
    "zh-Hant": "請全程使用繁體中文撰寫最終可见回答。",
}

_IMAGE_PART_TYPES = frozenset(("image", "image_url", "input_image"))
_NON_IMAGE_MEDIA_PART_TYPES = frozenset(("audio", "input_audio", "video", "file", "input_file"))
_MEDIA_PART_TYPES = _IMAGE_PART_TYPES | _NON_IMAGE_MEDIA_PART_TYPES
_SKIP_PART_TYPES = frozenset(("tool_result", "tool_use", "function_call", "function_call_output"))
_TEXT_PART_TYPES = frozenset(("text", "input_text", "output_text"))
_BENIGN_META_PART_TYPES = frozenset(("thinking", "reasoning", "redacted_thinking", "refusal", "summary_text"))


_SENT_PUNCT_RE = re.compile(r"[。！？!?.,;:\n]")


def _extract_quoted_literals(text: str) -> list[str]:
    out: list[str] = []
    for m in _QUOTED_RE.finditer(text):
        lit = next(g for g in m.groups() if g is not None)
        if lit and lit not in out:
            out.append(lit)
    return out


def _extract_bound_preserve_literals(text: str, *, max_items: int = 8) -> list[str]:
    """Conservatively extract short non-ASCII quoted literals bound near a preserve verb.
    Excludes JSON keys, ASCII strings, and long dialogue quotes (e.g. Japanese novel dialogue)."""
    verb_spans = [(m.start(), m.end()) for m in _PRESERVE_RE.finditer(text)]
    if not verb_spans:
        return []
    out: list[str] = []
    for m in _QUOTED_RE.finditer(text):
        lit = next(g for g in m.groups() if g is not None)
        if not lit or len(lit) > 16 or not any(ord(c) > 127 for c in lit):
            continue
        # Skip JSON object keys ("key": ...)
        if text[m.start()] == '"' and text[m.end() : m.end() + 4].lstrip().startswith(":"):
            continue
        # Skip dialogue / sentence-like Japanese corner-bracket quotes (「...」 / 『...』)
        if text[m.start()] in ("「", "『") and (len(lit) > 10 or _SENT_PUNCT_RE.search(lit)):
            continue
        # Require proximity to a preserve instruction (within 80 chars, no intervening newline gap)
        near = any(
            (vs <= m.start() and m.start() - ve <= 80 and "\n\n" not in text[ve : m.start()])
            or (m.end() <= vs and vs - m.end() <= 80 and "\n\n" not in text[m.end() : vs])
            for vs, ve in verb_spans
        )
        if not near:
            continue
        if lit not in out:
            out.append(lit)
            if len(out) >= max_items:
                break
    return out


def _strip_multiline_xml_tags(s: str) -> tuple[str, bool]:
    """Linear-time stripping of balanced multi-line wrapper tags; preserves full text if root tag wraps everything."""
    if "</" not in s:
        return s, False
    out: list[str] = []
    pos = 0
    stripped = False
    n = len(s)
    while pos < n:
        m = _OPEN_TAG_RE.search(s, pos)
        if not m:
            out.append(s[pos:])
            break
        tag = m.group(1)
        close_tok = f"</{tag}>"
        end_idx = s.find(close_tok, m.end())
        if end_idx != -1 and "\n" in s[m.end() : end_idx]:
            out.append(s[pos : m.start()])
            out.append(" ")
            pos = end_idx + len(close_tok)
            stripped = True
        else:
            out.append(s[pos : m.end()])
            pos = m.end()
    if not stripped:
        return s, False
    joined = "".join(out)
    if s.strip() and not joined.strip():
        return s, True
    return joined, True


def _strip_harness_wrappers(text: str) -> tuple[str, bool]:
    """Strip known harness XML blocks and balanced multi-line wrapper tags; return (cleaned, stripped_any)."""
    stripped = False
    m_inner = _USER_REQ_INNER_RE.findall(text)
    if m_inner:
        s = "\n".join(m_inner)
        stripped = True
    else:
        s = text
    s2 = _HARNESS_BLOCK_RE.sub(" ", s)
    if s2 != s:
        stripped = True
    s3, gen_stripped = _strip_multiline_xml_tags(s2)
    if gen_stripped:
        stripped = True
    return s3, stripped


def _strip_cautionary_han_examples(text: str) -> str:
    """In Hangul-bearing turns, drop short Han snippets adjacent to bug/warning/example cues
    (e.g. '한자 누출 주의 东西/然后' or 'stray Chinese like 东西/然后') so they do not misroute to ko-cjk."""
    if not _SCRIPTS["hang"].search(text) or not _CAUTION_HAN_CTX_RE.search(text):
        return text
    out = list(text)
    changed = False
    for m in _HAN_RUN_RE.finditer(text):
        if m.end() - m.start() > 4:
            continue
        win_lo = max(0, m.start() - 48)
        win_hi = min(len(text), m.end() + 48)
        left = text[win_lo : m.start()]
        right = text[m.end() : win_hi]
        if "\n" in left:
            left = left.rsplit("\n", 1)[-1]
        if "\n" in right:
            right = right.split("\n", 1)[0]
        if _CAUTION_HAN_CTX_RE.search(left) or _CAUTION_HAN_CTX_RE.search(right):
            line_lo = text.rfind("\n", 0, m.start()) + 1
            line_hi = text.find("\n", m.end())
            if line_hi == -1:
                line_hi = len(text)
            if len(_SCRIPTS["han"].findall(text[line_lo:line_hi])) <= 6:
                for pos in range(m.start(), m.end()):
                    out[pos] = " "
                changed = True
    return "".join(out) if changed else text


def _match_directive(text: str) -> str | None:
    hits: list[tuple[int, str]] = []
    for lg, pat in _DIRECTIVES:
        for m in pat.finditer(text):
            before = text[max(0, m.start() - 20) : m.start()]
            after = text[m.end() : m.end() + 20]
            if _NEG_BEFORE_RE.search(before) or _NEG_AFTER_RE.search(after) or _ATTR_AFTER_RE.search(after):
                continue
            hits.append((m.end(), lg))
    for rx in (_TRANSLATE_FROM_TO_RE, _TRANSLATE_TO_RE):
        for m in rx.finditer(text):
            before = text[max(0, m.start() - 20) : m.start()]
            after = text[m.end() : m.end() + 20]
            if _NEG_BEFORE_RE.search(before) or _NEG_AFTER_RE.search(after) or _ATTR_AFTER_RE.search(after):
                continue
            dst_key = re.sub(r"\s+", " ", m.group("dst").strip().lower())
            lg = _TRANSLATE_LANG_MAP.get(dst_key)
            if lg is not None:
                hits.append((m.end(), lg))
    if not hits:
        return None
    hits.sort()
    return hits[-1][1]


def _script_counts(text: str) -> dict[str, int]:
    return {k: len(rx.findall(text)) for k, rx in _SCRIPTS.items()}


def _distinct_han(text: str) -> int:
    return len(set(_SCRIPTS["han"].findall(text)))


def strip_excluded_spans(text: str, protected_literals: tuple[str, ...] = ()) -> str:
    s = _EXCLUDED_RE.sub(" ", text)
    for lit in sorted(protected_literals, key=len, reverse=True):
        if lit: s = s.replace(lit, " ")
    return s


def _scan_nested_payload(val: object) -> tuple[bool, bool]:
    """Validate nested tool_result.content / function_call_output.output payloads fail-closed."""
    if isinstance(val, str):
        return False, False
    items = [val] if isinstance(val, dict) else (val if isinstance(val, list) else None)
    if items is None:
        return False, True
    has_img, has_other = False, False
    for sp in items:
        if not isinstance(sp, dict):
            has_other = True
            continue
        spt = sp.get("type")
        if not isinstance(spt, str):
            has_other = True
            continue
        if spt in _IMAGE_PART_TYPES:
            has_img = True
        elif spt in _TEXT_PART_TYPES and isinstance(sp.get("text"), str):
            continue
        else:
            has_other = True
    return has_img, has_other


def _scan_part_media(parts: list) -> tuple[bool, bool]:
    """Return (has_image, has_unsupported_or_non_image) across content parts, including nested tool_result/function_call_output payloads.
    Fail-closed: non-dict items, non-str type fields, non-image media (audio/video/file/input_file), and unknown part types set has_other=True."""
    has_img, has_other = False, False
    for p in parts:
        if not isinstance(p, dict):
            has_other = True
            continue
        ptype = p.get("type")
        if not isinstance(ptype, str):
            has_other = True
            continue
        if ptype in _IMAGE_PART_TYPES:
            has_img = True
        elif ptype in _NON_IMAGE_MEDIA_PART_TYPES:
            has_other = True
        elif ptype in _TEXT_PART_TYPES:
            if not isinstance(p.get("text"), str):
                has_other = True
        elif ptype in _BENIGN_META_PART_TYPES:
            continue
        elif ptype in _SKIP_PART_TYPES:
            for field in ("content", "output"):
                if field in p:
                    n_img, n_other = _scan_nested_payload(p.get(field))
                    has_img = has_img or n_img
                    has_other = has_other or n_other
        else:
            has_other = True
    return has_img, has_other


def _content_text(v: object) -> str | None:
    """Extract human text from OpenAI/Responses/Anthropic content.
    Skips tool_result/function_call_output and image parts so text+image mixed messages preserve human text.
    Returns None ONLY when non-image media (audio/video/file/input_file) or unknown/non-dict/invalid payloads appear."""
    if isinstance(v, str):
        return v
    if v is None:
        return ""
    if isinstance(v, list):
        parts: list[str] = []
        for p in v:
            if not isinstance(p, dict):
                return None
            ptype = p.get("type")
            if not isinstance(ptype, str):
                return None
            if ptype in _TEXT_PART_TYPES and isinstance(p.get("text"), str):
                parts.append(p["text"])
            elif ptype in _SKIP_PART_TYPES or ptype in _IMAGE_PART_TYPES:
                continue
            elif ptype in _NON_IMAGE_MEDIA_PART_TYPES:
                return None
            else:
                return None
        return "\n".join(parts)
    return None


def detect_prose_language(text: str, protected_literals: tuple[str, ...] = (), *, min_alpha: int = 12) -> tuple[str | None, float]:
    c = strip_excluded_spans(text, protected_literals)
    cnt = _script_counts(c)
    tot = sum(cnt.values())
    # Hangul is uniquely Korean: even short Korean prompts (e.g. "요약해줘", "고쳐") unambiguously select ko.
    if cnt["hang"] >= 2 and tot > 0 and cnt["hang"] / tot >= 0.40 and cnt["kana"] == 0 and cnt["han"] == 0:
        return "ko", min(1.0, 0.70 + 0.30 * cnt["hang"] / tot)
    if tot < min_alpha: return None, 0.0
    if cnt["hang"] >= 3 and cnt["hang"] / tot >= 0.30: return "ko", min(1.0, 0.65 + 0.35 * cnt["hang"] / tot)
    if cnt["kana"] >= 2 and (cnt["kana"] + cnt["han"]) / tot >= 0.35: return "ja", min(1.0, 0.70 + 0.30 * (cnt["kana"] + cnt["han"]) / tot)
    if cnt["han"] >= 4 and cnt["han"] / tot >= 0.40 and not cnt["kana"] and not cnt["hang"]:
        simp = sum(ch in _ZH_SIMP_CHARS for ch in c)
        trad = sum(ch in _ZH_TRAD_CHARS for ch in c)
        if trad > simp:
            return "zh-Hant", min(1.0, 0.70 + 0.30 * (trad - simp) / (trad + simp + 1))
        if simp > trad:
            return "zh-Hans", min(1.0, 0.70 + 0.30 * (simp - trad) / (simp + trad + 1))
        return "zh-Hans", 0.65

    low, words = c.lower(), re.findall(r"[^\W\d_]+", c.lower())
    for fam, langs, ratio, w_mul, c_mul, min_s, gap in (
        ("cyrl", ("ru", "uk", "sr-Cyrl"), 0.45, 2.0, 3.0, 2.0, 1.0),
        ("latn", ("en", "de", "fr", "es", "pl", "vi", "sr-Latn"), 0.50, 2.0, 2.5, 4.0, 1.4),
    ):
        if cnt[fam] / tot >= ratio:
            sc = {lg: sum(w in _WORDS[lg] for w in words) * w_mul + sum(low.count(ch) for ch in _UNIQUE.get(lg, ())) * c_mul for lg in langs}
            (best_lg, best_s), (_, runner) = sorted(sc.items(), key=lambda kv: kv[1], reverse=True)[:2]
            if best_s >= min_s and (best_s > runner if gap == 1.0 else best_s >= runner * gap):
                return best_lg, min(1.0, 0.58 + 0.42 * (best_s - runner) / (best_s + 2.0))
            return None, 0.0
    return None, 0.0


@dataclass(frozen=True)
class RequestPolicyPlan:
    mode: str; profile: str | None; target_language: str | None; preserve_literals: tuple[str, ...]
    directive: str | None; allow_thinking: bool; reason: str; header_value: str
    use_mthr: bool = True
    scripts_seen: tuple[str, ...] = ()
    wrapper_stripped: bool = False
    tool_policy: str = "passthrough"
    img_cur: bool = False
    img_hist: bool = False


def append_routing_telemetry(
    plan: RequestPolicyPlan,
    *,
    tools_present: bool,
    n_tools: int,
    n_messages: int,
    log_path: str | None = None,
) -> None:
    """Append a privacy-safe JSONL metadata record (ZERO prompt text, ZERO secrets) for empirical routing audits."""
    path_str = log_path if log_path is not None else os.environ.get("STRATA_LANG_TELEMETRY_LOG")
    if not path_str:
        return
    try:
        p = Path(path_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": plan.mode,
            "profile": plan.profile,
            "reason": plan.reason,
            "header": plan.header_value,
            "use_mthr": plan.use_mthr,
            "tool_policy": plan.tool_policy,
            "tools": tools_present,
            "n_tools": n_tools,
            "n_msgs": n_messages,
            "scripts_seen": list(plan.scripts_seen),
            "wrapper_stripped": plan.wrapper_stripped,
            "img_cur": plan.img_cur,
            "img_hist": plan.img_hist,
        }
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except OSError:
        pass


def _resolve_han_only(text: str) -> tuple[str, str]:
    """Invariant U for Han-only input: require >= 16 Han chars with clear simp/trad signal for zh-*,
    otherwise choose superset `ja` (Hani+Hira+Kana+Latn) so short Japanese queries never ban Kana."""
    cnt = _script_counts(text)
    if cnt["han"] >= 16:
        simp = sum(ch in _ZH_SIMP_CHARS for ch in text)
        trad = sum(ch in _ZH_TRAD_CHARS for ch in text)
        if trad - simp >= 2:
            return "zh-Hant", "inferred-user-han-trad"
        if simp - trad >= 2:
            return "zh-Hans", "inferred-user-han-simp"
    return "ja", "inferred-user-han-superset"


def resolve_language_plan(req: dict, messages: list[dict], *, operator_enabled: bool, engine_certified: bool,
                          header_target: str | None = None, alias_target: str | None = None,
                          user_preferred_lang: str | None = None, require_protected: bool = False,
                          tools_present: bool = False, default_profile: str | None = None,
                          available_profiles: frozenset[str] | None = None,
                          image_input_certified: bool = False) -> RequestPolicyPlan:
    for k in [k for k in req if isinstance(k, str) and k.startswith("_strata_lang_")]: req.pop(k, None)
    for bad in ("adapter_path", "lora_path", "head_mask_path", "utf8_table_path"):
        if bad in req: raise ValueError(f"language_policy: client may not specify {bad}")

    lp = req.get("language_policy")
    if lp is None: mode, body_t, pres, allow_structured, tool_policy = "auto", None, [], False, "passthrough"
    elif isinstance(lp, dict):
        mode, body_t, raw_p = lp.get("mode", "auto"), lp.get("target"), lp.get("preserve", [])
        allow_structured = lp.get("allow_structured", False)
        tool_policy = lp.get("tool_policy", "passthrough")
        if not isinstance(mode, str) or mode not in VALID_MODES: raise ValueError("invalid language_policy.mode")
        if body_t is not None and not isinstance(body_t, str): raise ValueError("invalid language_policy.target")
        if not isinstance(allow_structured, bool): raise ValueError("invalid language_policy.allow_structured")
        if not isinstance(tool_policy, str) or tool_policy not in VALID_TOOL_POLICIES:
            raise ValueError("invalid language_policy.tool_policy")
        if not isinstance(raw_p, list) or len(raw_p) > 32 or not all(isinstance(x, str) and 0 < len(x) <= 64 for x in raw_p):
            raise ValueError("invalid language_policy.preserve")
        pres = list(raw_p)
    else: raise ValueError("language_policy must be an object")

    explicit = set()
    for t in (body_t, header_target, alias_target):
        if t is not None:
            if t.lower() not in LANG_TO_PROFILE: raise ValueError(f"unsupported target {t!r}")
            explicit.add(LANG_TO_PROFILE[t.lower()])
    if len(explicit) > 1: raise ValueError(f"conflicting targets {sorted(explicit)}")
    auth = next(iter(explicit), None)

    # Pre-scan ALL messages for image vs unsupported/non-image media so early returns record accurate img_cur/img_hist.
    user_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    last_user_msg = user_msgs[-1] if user_msgs else None
    cur_text = _content_text(last_user_msg.get("content")) if last_user_msg is not None else ""
    img_cur, img_hist, any_non_image_media = False, False, False
    for m in messages:
        if not isinstance(m, dict):
            any_non_image_media = True
            continue
        content = m.get("content")
        if isinstance(content, list):
            h_img, h_other = _scan_part_media(content)
            if h_other:
                any_non_image_media = True
            if h_img:
                if m is last_user_msg:
                    img_cur = True
                else:
                    img_hist = True
        elif content is not None and not isinstance(content, str):
            any_non_image_media = True
    any_image = img_cur or img_hist

    if mode == "off":
        return RequestPolicyPlan("off", None, None, (), None, True, "client-off", "off", img_cur=img_cur, img_hist=img_hist)
    if tool_policy == "ascii_plus_target" and auth != "ko":
        raise ValueError("language_policy.tool_policy='ascii_plus_target' currently requires explicit target='ko'")
    if not operator_enabled:
        if mode in ("strict", "sealed"): raise ValueError("operator disabled protection")
        return RequestPolicyPlan("off", None, None, (), None, True, "operator-off", "off", img_cur=img_cur, img_hist=img_hist)
    if not engine_certified: raise ValueError("certified protection path unavailable")

    # Reject unsupported structured-output / logprobs / non-text media BEFORE body emission
    fmt = req.get("response_format")
    if isinstance(req.get("text"), dict) and req["text"].get("format") is not None: fmt = req["text"]["format"]
    if fmt and (not isinstance(fmt, dict) or fmt.get("type") != "text"):
        fmt_type = fmt.get("type") if isinstance(fmt, dict) else None
        if not (
            allow_structured
            and auth is not None
            and auth != "ru-strict-script"
            and fmt_type in ("json_object", "json_schema")
        ):
            if mode in ("strict", "sealed") or require_protected:
                raise ValueError("structured-output unsupported on protected path")
            return RequestPolicyPlan(
                "off", None, None, (), None, True, "structured-output", "off/structured-output",
                img_cur=img_cur, img_hist=img_hist,
            )
    if req.get("logprobs") or req.get("top_logprobs") is not None:
        if mode in ("strict", "sealed") or require_protected: raise ValueError("logprobs unsupported on protected path")
        return RequestPolicyPlan(
            "off", None, None, (), None, True, "logprobs", "off/logprobs",
            img_cur=img_cur, img_hist=img_hist,
        )

    # Only explicitly certified multimodal backends protect image-bearing turns and follow-ups;
    # uncertified backends, audio/video/file/unknown parts, and non-dict items remain fail-closed.
    if cur_text is None or any_non_image_media or (any_image and not image_input_certified):
        if mode in ("strict", "sealed") or require_protected: raise ValueError("non-text input unsupported on protected path")
        return RequestPolicyPlan(
            "off", None, None, (), None, True, "non-text-input", "off/non-text",
            img_cur=img_cur, img_hist=img_hist,
        )

    cur_unwrapped, cur_wrapped = _strip_harness_wrappers(cur_text)
    if _MULTI_RE.search(cur_unwrapped) and auth is None:
        if mode in ("strict", "sealed") or require_protected:
            raise ValueError("multilingual request requires registered profile")
        return RequestPolicyPlan(
            "off", None, None, (), None, True, "multilingual-request", "off/multilingual",
            wrapper_stripped=cur_wrapped, img_cur=img_cur, img_hist=img_hist,
        )

    # Heuristic literal preservation ONLY on genuinely implicit auto requests
    # (never on strict/sealed, explicit target/auth, allow_structured, or when client explicitly specifies `preserve`).
    explicit_preserve = isinstance(lp, dict) and "preserve" in lp
    if (
        mode == "auto"
        and auth is None
        and not allow_structured
        and not explicit_preserve
        and _PRESERVE_RE.search(cur_unwrapped)
    ):
        for lit in _extract_bound_preserve_literals(cur_unwrapped):
            if lit not in pres and len(pres) < 32: pres.append(lit)
    pres_t = tuple(pres)

    # Pure-function scan over ALL human turns (skipping empty / tool_result-only turns)
    human_turns: list[tuple[str, bool]] = []
    any_wrapped = cur_wrapped
    for um in user_msgs:
        raw_t = _content_text(um.get("content"))
        if not raw_t:
            continue
        unw, was_w = _strip_harness_wrappers(raw_t)
        any_wrapped = any_wrapped or was_w
        cleaned = _strip_cautionary_han_examples(_QUOTED_RE.sub(" ", strip_excluded_spans(unw, pres_t)))
        if cleaned.strip():
            human_turns.append((cleaned, was_w))

    cur_cleaned = _strip_cautionary_han_examples(_QUOTED_RE.sub(" ", strip_excluded_spans(cur_unwrapped, pres_t)))
    cur_cnt = _script_counts(cur_cleaned)
    cur_has_non_latn = (
        cur_cnt["hang"] >= 2 or cur_cnt["kana"] >= 2 or cur_cnt["cyrl"] >= 2
        or cur_cnt["arab"] >= 2 or cur_cnt["other"] >= 2
        or (cur_cnt["han"] >= 4 and _distinct_han(cur_cleaned) >= 3)
        or (cur_cnt["han"] >= 2 and cur_cnt["hang"] == 0 and cur_cnt["kana"] == 0)
    )

    # Track non-Latin scripts seen across human turns (Invariant U).
    # Scope incompatible-script conflict checks to the most recent 2 non-Latin human turns so a stray
    # Han snippet from dozens of turns earlier does not permanently disable protection for the rest of a session.
    non_latn_turn_scripts: list[set[str]] = []
    governing_script: str | None = None
    governing_text: str = ""
    prior_directive: str | None = None
    for idx, (turn_text, _) in enumerate(human_turns):
        cnt = _script_counts(turn_text)
        turn_scripts: list[str] = []
        if cnt["hang"] >= 2: turn_scripts.append("hang")
        if cnt["kana"] >= 2: turn_scripts.append("kana")
        if cnt["cyrl"] >= 2: turn_scripts.append("cyrl")
        if cnt["arab"] >= 2: turn_scripts.append("arab")
        if cnt["other"] >= 2: turn_scripts.append("other")
        if cnt["kana"] == 0 and ((cnt["han"] >= 4 and _distinct_han(turn_text) >= 3) or (cnt["han"] >= 2 and cnt["hang"] == 0)):
            turn_scripts.append("han")
        if turn_scripts:
            non_latn_turn_scripts.append(set(turn_scripts))
            governing_script = turn_scripts[0] if len(turn_scripts) == 1 else "multi"
            governing_text = turn_text
            # Newer human turn with non-Latin script clears any older explicit directive unless this turn also gives one
            prior_directive = None
        if idx < len(human_turns) - 1 or not cur_cleaned.strip():
            d_turn = _match_directive(turn_text)
            if d_turn is not None:
                prior_directive = d_turn

    # Tool results NEVER downgrade or globally relax human-utterance language protection;
    # reasoning-time CJK inspection is handled structurally via CHAN_THINK channel separation.
    seen_non_latn: set[str] = set().union(*non_latn_turn_scripts[-2:]) if non_latn_turn_scripts else set()
    scripts_seen_t = tuple(sorted(seen_non_latn))

    target, reason = auth, ("authoritative" if auth else "")
    use_mthr = True
    tier_suffix = ""

    # 1. Explicit imperative directive on current human turn (mentions & negations excluded)
    if target is None and cur_cleaned.strip():
        if (d_hit := _match_directive(cur_cleaned)) is not None:
            target, reason = d_hit, "explicit-directive"

    # 2. Pure-function Script Lattice (Invariant U) over human turns when no explicit directive matched
    if target is None:
        # Incompatible non-Latin scripts across human turns (e.g. both Hangul and Kana/Cyrillic): abstain rather than ban human script
        incompatible = (
            ("hang" in seen_non_latn and bool(seen_non_latn - {"hang"}))
            or ("cyrl" in seen_non_latn and bool(seen_non_latn - {"cyrl"}))
            or (len(seen_non_latn) >= 2 and not (seen_non_latn <= {"kana", "han"}))
        )
        if incompatible:
            if mode in ("strict", "sealed") or require_protected:
                raise ValueError("multilingual human scripts require explicit profile")
            if (
                "hang" in seen_non_latn
                and seen_non_latn <= {"hang", "kana", "han"}
                and available_profiles is not None
                and "ko-cjk" in available_profiles
            ):
                return RequestPolicyPlan(
                    "strict", "ko-cjk", "ko-cjk", pres_t, None, True, "multilingual-ko-cjk",
                    "strict;profile=ko-cjk;tier=open",
                    use_mthr=False, scripts_seen=scripts_seen_t, wrapper_stripped=any_wrapped,
                    img_cur=img_cur, img_hist=img_hist,
                )
            return RequestPolicyPlan(
                "off", None, None, pres_t, None, True, "multilingual-scripts", "off/multilingual",
                use_mthr=False, scripts_seen=scripts_seen_t, wrapper_stripped=any_wrapped,
                img_cur=img_cur, img_hist=img_hist,
            )

        if not cur_has_non_latn and prior_directive is not None:
            target, reason = prior_directive, "prior-user-directive"
        elif governing_script == "hang":
            target = "ko"
            reason = "inferred-user-hangul" if cur_cnt["hang"] >= 2 else "prior-user-hangul"
        elif governing_script == "kana":
            target = "ja"
            reason = "inferred-user-kana" if cur_cnt["kana"] >= 2 else "prior-user-kana"
        elif governing_script == "cyrl":
            det_c, _ = detect_prose_language(governing_text, min_alpha=4)
            target = det_c if det_c in ("ru", "uk", "sr-Cyrl") else "ru"
            reason = "inferred-user-cyrillic" if cur_cnt["cyrl"] >= 2 else "prior-user-cyrillic"
        elif governing_script == "han":
            target, reason = _resolve_han_only(governing_text)
        else:
            # Pure Latin or empty human evidence: NEVER infer Latin-only `en` when tools or harness wrappers are active!
            dp = (default_profile or "").strip()
            if dp.lower() == "ko-open":
                target, reason, use_mthr, tier_suffix = "ko", "operator-default-ko-open", False, ";tier=open"
            elif dp and dp.lower() in LANG_TO_PROFILE:
                target, reason, use_mthr, tier_suffix = LANG_TO_PROFILE[dp.lower()], "operator-default", False, ";tier=open"
            elif not tools_present and not any_wrapped:
                # Plain non-tool, non-wrapper Latin chat: preserve community Latin profile routing
                for turn_text, _ in reversed(human_turns):
                    det, conf = detect_prose_language(turn_text, min_alpha=12)
                    if det and conf >= 0.55:
                        target, reason = det, "inferred-user-prose"
                        break
            if target is None and user_preferred_lang and user_preferred_lang.lower() in LANG_TO_PROFILE:
                target, reason = LANG_TO_PROFILE[user_preferred_lang.lower()], "user-preference-fallback"

    if target is None:
        if mode in ("strict", "sealed") or require_protected:
            raise ValueError("unable to determine target language on protected path")
        return RequestPolicyPlan(
            "off", None, None, pres_t, None, True, "ambiguous-language", "off/abstain",
            use_mthr=False, scripts_seen=scripts_seen_t, wrapper_stripped=any_wrapped,
            img_cur=img_cur, img_hist=img_hist,
        )

    eff = "sealed" if mode == "sealed" else "strict"
    directive = _PROMPTS.get(target) if (eff == "sealed" or reason in ("authoritative", "explicit-directive")) else None
    tool_suffix = ";tool=protected" if tool_policy == "ascii_plus_target" else ""
    return RequestPolicyPlan(
        eff, target, target, pres_t, directive, True, reason, f"{eff};profile={target}{tier_suffix}{tool_suffix}",
        use_mthr=use_mthr, scripts_seen=scripts_seen_t, wrapper_stripped=any_wrapped, tool_policy=tool_policy,
        img_cur=img_cur, img_hist=img_hist,
    )


@dataclass(frozen=True)
class DriftVerdict:
    target_language: str; status: str  # "pass" | "drift" | "insufficient_evidence"
    whole_detected: str | None; whole_confidence: float
    final_paragraph_detected: str | None; final_paragraph_confidence: float
    whole_drift: bool; final_paragraph_drift: bool; clause_drift: bool
    natural_prose_alignment_rate: float; protected_ratio: float; abstain_ratio: float
    repetition_gaming: bool; source_copy_gaming: bool; passed: bool


def _trigram_containment(source: str, candidate: str) -> float:
    s = re.sub(r"\s+", " ", source).strip()
    c = re.sub(r"\s+", " ", candidate).strip()
    if len(s) < 30 or len(c) < 30: return 0.0
    sg = {s[i : i + 3] for i in range(len(s) - 2)}
    cg = {c[i : i + 3] for i in range(len(c) - 2)}
    return len(sg & cg) / max(1, len(sg))


def evaluate_language_drift(text: str, target_language: str, *, protected_literals: tuple[str, ...] = (),
                            source_text: str | None = None, drift_confidence_threshold: float = 0.70) -> DriftVerdict:
    if target_language not in PROFILES: raise ValueError(f"unknown target {target_language!r}")
    norm_target = (
        "ru" if target_language == "ru-strict-script"
        else ("ko" if target_language == "ko-cjk" else target_language)
    )
    cleaned = strip_excluded_spans(text, protected_literals)
    prot_ratio = max(0.0, min(1.0, 1.0 - len(cleaned) / max(1, len(text))))

    aligned = abstain = eval_n = 0
    paras: list[tuple[str | None, float, str]] = []
    clause_drift = False
    for p in (x.strip() for x in re.split(r"\n\s*\n", cleaned) if x.strip()):
        an = len(re.findall(r"[^\W\d_]", p))
        if not an: continue
        eval_n += an
        lg, cf = detect_prose_language(p, min_alpha=12)
        paras.append((lg, cf, p))
        if lg is None: abstain += an
        elif lg == norm_target: aligned += an
        for sent in re.split(r"[.!?。！？]\s+", p):
            slg, scf = detect_prose_language(sent, min_alpha=24)
            if slg and slg != norm_target and scf >= drift_confidence_threshold:
                clause_drift = True

    w_lg, w_cf = detect_prose_language(cleaned, min_alpha=12)
    f_lg, f_cf = (paras[-1][0], paras[-1][1]) if paras else (None, 0.0)
    w_drift = bool(w_lg and w_lg != norm_target and w_cf >= drift_confidence_threshold)
    f_drift = bool(f_lg and f_lg != norm_target and f_cf >= drift_confidence_threshold)

    norm_p = [re.sub(r"\s+", " ", p).strip() for _, _, p in paras if len(p) >= 24]
    rep = len(norm_p) >= 3 and len(set(norm_p)) <= len(norm_p) // 2
    copy = bool(source_text and _trigram_containment(source_text, text) >= 0.85)

    align_rate = aligned / eval_n if eval_n else 0.0
    abstain_rate = abstain / eval_n if eval_n else 1.0
    if w_drift or f_drift or clause_drift or rep or copy:
        status, passed = "drift", False
    elif eval_n == 0 or (align_rate == 0.0 and abstain_rate == 1.0):
        status, passed = "insufficient_evidence", False
    else:
        status, passed = "pass", True
    return DriftVerdict(target_language, status, w_lg, w_cf, f_lg, f_cf, w_drift, f_drift, clause_drift,
                        align_rate, prot_ratio, abstain_rate, rep, copy, passed)


class SealedVerificationError(RuntimeError): pass


@dataclass(frozen=True)
class SealedResult:
    text: str; thinking: str; retries_used: int; verdict: DriftVerdict; preserved_ok: bool


def _count_non_overlapping(haystack: str, needle: str) -> int:
    return haystack.count(needle) if needle else 0


def run_sealed_verification(plan: RequestPolicyPlan, generate_fn: Callable[[str | None], str], *,
                            tools_had_side_effects: bool = False, source_text: str | None = None, ucd_dir=DEFAULT_UCD_DIR) -> SealedResult:
    """Hardened sealed verifier: validates AND returns `guard.emitted_visible` (never unvalidated raw input!)."""
    if not plan.profile or not plan.target_language: raise SealedVerificationError("missing resolved language profile")

    def check(cand: str) -> tuple[bool, bool, str, str, DriftVerdict]:
        g = VisibleStreamGuard(plan.profile, allowed_literals=plan.preserve_literals,
                               allow_thinking=plan.allow_thinking, ucd_dir=ucd_dir)
        try:
            g.feed(cand); g.finish(); cok = bool(g.emitted_visible.strip())
        except VisibleStreamViolation:
            cok = False
        rem_vis = g.emitted_visible
        pres_ok = True
        for lit in sorted(plan.preserve_literals, key=len, reverse=True):
            if _count_non_overlapping(rem_vis, lit) < 1:
                pres_ok = False; break
            rem_vis = rem_vis.replace(lit, "\x00", 1)
        v = evaluate_language_drift(g.emitted_visible, plan.target_language,
                                    protected_literals=plan.preserve_literals, source_text=source_text)
        return cok, pres_ok, g.emitted_visible, g.emitted_thinking, v

    c1 = generate_fn(plan.directive)
    cok, pok, vis1, thk1, v = check(c1)
    if cok and pok and v.passed: return SealedResult(vis1, thk1, 0, v, pok)
    if tools_had_side_effects: raise SealedVerificationError("cannot regenerate after side-effecting tool execution")

    c2 = generate_fn((plan.directive or "") + f" [STRICT RETRY: stay strictly in {plan.target_language} through the final paragraph.]")
    cok2, pok2, vis2, thk2, v2 = check(c2)
    if cok2 and pok2 and v2.passed: return SealedResult(vis2, thk2, 1, v2, pok2)
    raise SealedVerificationError(f"sealed failed after 1 retry (char={cok2}, pres={pok2}, status={v2.status})")
