"""Trusted table manifest & operator registry binding .q4lp SHA-256 digests to exact tokenizer identity."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from .engine import PolicyEngine
from .tokenizers import QualifiedVocab
from .ucd import DEFAULT_UCD_DIR, PROFILES, UCD_VERSION, load_ucd

_SAFE_PROFILE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
MANIFEST_VERSION = 1


def validate_profile_name(profile: str) -> str:
    if not isinstance(profile, str) or not _SAFE_PROFILE_RE.match(profile) or profile not in PROFILES:
        raise ValueError(f"Invalid or unknown profile name: {profile!r}")
    return profile


@dataclass(frozen=True)
class ProfileTableEntry:
    profile: str
    filename: str
    q4lp_sha256: str
    q4lp_bytes: int
    profile_version: str
    num_roots: int
    num_states: int
    max_closing_dist: int


@dataclass(frozen=True)
class TableManifest:
    manifest_version: int
    ucd_version: str
    ucd_sha256: str
    source_format: str
    source_sha256: str
    decoder_kind: str
    decoder_config: dict[str, Any]
    vocab_size: int
    pieces_sha256: str
    control_schema_sha256: str
    eos_ids: list[int]
    tool_open_id: int | None
    tool_close_id: int | None
    tables: dict[str, ProfileTableEntry]
    think_open_id: int | None = None
    think_close_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TableManifest:
        if d.get("manifest_version") != MANIFEST_VERSION:
            raise ValueError(f"Unsupported manifest_version: {d.get('manifest_version')!r}")
        raw_tables = d.get("tables") or {}
        tables = {k: ProfileTableEntry(**v) for k, v in raw_tables.items()}
        return cls(
            manifest_version=int(d["manifest_version"]),
            ucd_version=str(d["ucd_version"]),
            ucd_sha256=str(d["ucd_sha256"]),
            source_format=str(d["source_format"]),
            source_sha256=str(d["source_sha256"]),
            decoder_kind=str(d["decoder_kind"]),
            decoder_config=dict(d["decoder_config"]),
            vocab_size=int(d["vocab_size"]),
            pieces_sha256=str(d["pieces_sha256"]),
            control_schema_sha256=str(d["control_schema_sha256"]),
            eos_ids=[int(x) for x in d["eos_ids"]],
            tool_open_id=None if d.get("tool_open_id") is None else int(d["tool_open_id"]),
            tool_close_id=None if d.get("tool_close_id") is None else int(d["tool_close_id"]),
            tables=tables,
            think_open_id=None if d.get("think_open_id") is None else int(d["think_open_id"]),
            think_close_id=None if d.get("think_close_id") is None else int(d["think_close_id"]),
        )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def compile_profile_bundle(
    qvocab: QualifiedVocab,
    out_dir: Path | str,
    profiles: list[str] | tuple[str, ...] = ("ko", "ko-cjk", "en", "ru", "ja", "zh-Hans", "zh-Hant"),
    *,
    ucd_dir: Path = DEFAULT_UCD_DIR,
) -> TableManifest:
    """Compile requested profiles into `.q4lp` v4 files + a trusted `manifest.json` (atomic publish)."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    ucd = load_ucd(ucd_dir)
    entries: dict[str, ProfileTableEntry] = {}

    for prof in profiles:
        validate_profile_name(prof)
        eng = PolicyEngine(prof, qvocab.vocab, ucd_dir=ucd_dir)
        blob = eng.serialize()
        fname = f"{prof}.q4lp"
        _atomic_write_bytes(dest / fname, blob)
        entries[prof] = ProfileTableEntry(
            profile=prof,
            filename=fname,
            q4lp_sha256=hashlib.sha256(blob).hexdigest(),
            q4lp_bytes=len(blob),
            profile_version=PROFILES[prof].version,
            num_roots=eng.num_roots,
            num_states=eng.num_states,
            max_closing_dist=eng.max_closing_dist,
        )

    manifest = TableManifest(
        manifest_version=MANIFEST_VERSION,
        ucd_version=UCD_VERSION,
        ucd_sha256=ucd.sha256,
        source_format=qvocab.source_format,
        source_sha256=qvocab.source_sha256,
        decoder_kind=qvocab.decoder_kind,
        decoder_config=dict(qvocab.decoder_config),
        vocab_size=len(qvocab.vocab.tokens),
        pieces_sha256=qvocab.vocab.pieces_sha256,
        control_schema_sha256=qvocab.vocab.control_schema_sha256,
        eos_ids=list(qvocab.vocab.eos_ids),
        tool_open_id=qvocab.tool_open_id,
        tool_close_id=qvocab.tool_close_id,
        tables=entries,
        think_open_id=qvocab.think_open_id,
        think_close_id=qvocab.think_close_id,
    )
    _atomic_write_bytes(dest / "manifest.json", (json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return manifest


class OperatorTableRegistry:
    """Fail-closed operator registry verifying manifest identity and SHA-256 on every table load."""

    def __init__(self, table_dir: Path | str, *, expected_pieces_sha256: str | None = None, expected_vocab_size: int | None = None):
        self.table_dir = Path(table_dir).resolve()
        mpath = self.table_dir / "manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"Trusted manifest.json missing in {self.table_dir}")
        self.manifest = TableManifest.from_dict(json.loads(mpath.read_text(encoding="utf-8")))
        if expected_vocab_size is not None and self.manifest.vocab_size != expected_vocab_size:
            raise ValueError(
                f"Manifest vocab_size {self.manifest.vocab_size} != expected {expected_vocab_size}"
            )
        if expected_pieces_sha256 is not None and self.manifest.pieces_sha256 != expected_pieces_sha256:
            raise ValueError(
                f"Manifest pieces_sha256 {self.manifest.pieces_sha256} != expected {expected_pieces_sha256}"
            )
        self._cache: dict[str, PolicyEngine] = {}

    @property
    def available_profiles(self) -> frozenset[str]:
        return frozenset(self.manifest.tables.keys())

    def get(self, profile: str) -> PolicyEngine:
        validate_profile_name(profile)
        if profile in self._cache:
            return self._cache[profile]
        entry = self.manifest.tables.get(profile)
        if entry is None:
            raise KeyError(f"Profile {profile!r} not registered in manifest")
        # Prevent path traversal even if manifest was tampered with
        fpath = (self.table_dir / entry.filename).resolve()
        if fpath.parent != self.table_dir or not fpath.name.endswith(".q4lp"):
            raise ValueError(f"Invalid table path in manifest: {entry.filename!r}")
        blob = fpath.read_bytes()
        if len(blob) != entry.q4lp_bytes:
            raise ValueError(f"Table size mismatch for {profile!r}: got {len(blob)}, expected {entry.q4lp_bytes}")
        digest = hashlib.sha256(blob).hexdigest()
        if digest != entry.q4lp_sha256:
            raise ValueError(f"Table SHA-256 mismatch for {profile!r}: got {digest}, expected {entry.q4lp_sha256}")
        if entry.profile_version != PROFILES[profile].version:
            raise ValueError(f"Profile version mismatch for {profile!r}: {entry.profile_version!r}")
        eng = PolicyEngine.from_serialized(blob, profile)
        if eng.vocab_size != self.manifest.vocab_size:
            raise ValueError(f"Table vocab_size {eng.vocab_size} != manifest {self.manifest.vocab_size}")
        if (eng.num_roots, eng.num_states, eng.max_closing_dist) != (entry.num_roots, entry.num_states, entry.max_closing_dist):
            raise ValueError(f"Table header metadata mismatch for {profile!r}")
        self._cache[profile] = eng
        return eng
