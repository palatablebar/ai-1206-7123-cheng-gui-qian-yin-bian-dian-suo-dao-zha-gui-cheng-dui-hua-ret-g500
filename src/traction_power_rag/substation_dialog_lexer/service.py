"""Multi-turn traction substation dialog lexer with offset-preserving normalization."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from traction_power_rag.substation_dialog_lexer.contracts import (
    ACTION_VOCAB,
    ANAPHORIC_CUES,
    DialogLexRequest,
    EntitySlot,
    LexedSpan,
    LexedTurnResult,
    ResolvedReference,
    VOLTAGE_PATTERNS,
    ZERO_WIDTH_CHARS,
)


EQUIPMENT_CORE_RE = re.compile(
    r"(?:110\s*kV|35\s*kV|27\.5\s*kV|1500\s*V|400\s*V)?\s*"
    r"(?:母联开关|直流馈线断路器|馈线断路器|高压侧断路器|进线断路器|断路器|隔离开关|隔离刀闸|接地刀闸|主变压器|主变|GIS开关柜|环网柜|负极柜|站用屏|OVPD)"
    r"(?:\s*[0-9A-Za-z#号]+)?",
    re.IGNORECASE,
)

VOLTAGE_RE = re.compile(r"(110|35|27\.5|1500|400)\s*(kV|V)", re.IGNORECASE)
TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_.]+|[\u4e00-\u9fff]+")


def normalize_with_offsets(raw_text: str) -> tuple[str, list[tuple[int, int]], list[int], list[str]]:
    """Normalize BOM, zero-width chars, full-width symbols while tracking exact raw char/byte spans."""
    char_to_byte = [0]
    for ch in raw_text:
        char_to_byte.append(char_to_byte[-1] + len(ch.encode("utf-8")))

    norm_chars: list[str] = []
    norm_to_orig: list[tuple[int, int]] = []
    warnings: list[str] = []
    saw_bom = False
    saw_zw = False
    prev_was_space = False

    for idx, ch in enumerate(raw_text):
        if ch == "\ufeff":
            saw_bom = True
            continue
        if ch in ZERO_WIDTH_CHARS:
            saw_zw = True
            continue
        nfkc = unicodedata.normalize("NFKC", ch)
        for sub_ch in nfkc:
            if sub_ch.isspace():
                if not norm_chars or prev_was_space:
                    continue
                norm_chars.append(" ")
                norm_to_orig.append((idx, idx + 1))
                prev_was_space = True
            else:
                norm_chars.append(sub_ch)
                norm_to_orig.append((idx, idx + 1))
                prev_was_space = False

    while norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        norm_to_orig.pop()

    if saw_bom:
        warnings.append("STRIPPED_UTF8_BOM")
    if saw_zw:
        warnings.append("STRIPPED_ZERO_WIDTH_CHARS")

    return "".join(norm_chars), norm_to_orig, char_to_byte, warnings


def _norm_span_to_raw_offsets(
    norm_start: int,
    norm_end: int,
    norm_to_orig: list[tuple[int, int]],
    char_to_byte: list[int],
) -> tuple[int, int, int, int]:
    if norm_start >= norm_end or not norm_to_orig:
        return 0, 0, 0, 0
    char_start = norm_to_orig[norm_start][0]
    char_end = norm_to_orig[norm_end - 1][1]
    byte_start = char_to_byte[char_start]
    byte_end = char_to_byte[char_end]
    return char_start, char_end, byte_start, byte_end


def _canonical_voltage_tag(text: str) -> str | None:
    compact = re.sub(r"\s+", "", text).lower()
    for pat, tag in VOLTAGE_PATTERNS:
        if pat.lower() in compact:
            return tag
    return None


def _classify_equipment(text: str) -> str:
    if "母联" in text:
        return "BUS_TIE_BREAKER"
    if "馈线" in text or "断路器" in text:
        return "FEEDER_BREAKER"
    if "主变" in text:
        return "MAIN_TRANSFORMER"
    if "接地刀闸" in text:
        return "GROUNDING_SWITCH"
    if "隔离" in text:
        return "DISCONNECTOR"
    if "负极柜" in text or "OVPD" in text.upper():
        return "NEGATIVE_RAIL_PANEL"
    if "GIS" in text.upper() or "环网柜" in text:
        return "SWITCHGEAR_BAY"
    return "SUBSTATION_DEVICE"


def tokenize_domain_text(text: str) -> tuple[str, ...]:
    """Produce mixed alphanumeric + CJK unigram/bigram tokens for SOP retrieval."""
    tokens: list[str] = []
    for seg in TOKEN_SPLIT_RE.findall(text.lower()):
        if seg.isascii():
            tokens.append(seg)
            m = re.match(r"^(\d+(?:\.\d+)?)(kv|v)$", seg)
            if m:
                tokens.append(m.group(1))
                tokens.append(m.group(2))
        else:
            tokens.append(seg)
            if len(seg) >= 2:
                for i in range(len(seg) - 1):
                    tokens.append(seg[i : i + 2])
            if len(seg) >= 3:
                for i in range(len(seg) - 2):
                    tokens.append(seg[i : i + 3])
    return tuple(tokens)


class SubstationDialogLexerService:
    """Parses multi-turn substation switching queries with offset fidelity and coreference."""

    def lex_dialog(self, request: DialogLexRequest) -> LexedTurnResult:
        """Lex history turns and current utterance, preserving exact raw char/byte spans."""
        if not isinstance(request.utterance, str) or not request.utterance.strip():
            raise ValueError("utterance must be a non-empty string")

        tracked: list[EntitySlot] = []
        for turn_idx, hist_text in enumerate(request.history):
            norm_hist, _, _, _ = normalize_with_offsets(hist_text)
            for match in EQUIPMENT_CORE_RE.finditer(norm_hist):
                surface = re.sub(r"\s+", "", match.group(0))
                if len(surface) < 2:
                    continue
                v_tag = _canonical_voltage_tag(surface)
                tracked.append(
                    EntitySlot(
                        entity_id=f"ENT-T{turn_idx}-{len(tracked) + 1}",
                        canonical_name=surface,
                        voltage_tag=v_tag,
                        equipment_type=_classify_equipment(surface),
                        turn_index=turn_idx,
                    )
                )

        norm_cur, norm_to_orig, char_to_byte, warnings = normalize_with_offsets(request.utterance)
        if not norm_cur:
            raise ValueError("utterance contains no effective characters after normalization")

        spans: list[LexedSpan] = []
        voltages_seen: list[str] = []

        for match in VOLTAGE_RE.finditer(norm_cur):
            cs, ce, bs, be = _norm_span_to_raw_offsets(match.start(), match.end(), norm_to_orig, char_to_byte)
            v_tag = _canonical_voltage_tag(match.group(0))
            if v_tag and v_tag not in voltages_seen:
                voltages_seen.append(v_tag)
            spans.append(
                LexedSpan(
                    text=match.group(0),
                    raw_slice=request.utterance[cs:ce],
                    kind="VOLTAGE_TAG",
                    voltage_tag=v_tag,
                    norm_start=match.start(),
                    norm_end=match.end(),
                    char_start=cs,
                    char_end=ce,
                    byte_start=bs,
                    byte_end=be,
                )
            )

        cur_turn_index = len(request.history)
        for match in EQUIPMENT_CORE_RE.finditer(norm_cur):
            surface = re.sub(r"\s+", "", match.group(0))
            cs, ce, bs, be = _norm_span_to_raw_offsets(match.start(), match.end(), norm_to_orig, char_to_byte)
            v_tag = _canonical_voltage_tag(surface)
            if v_tag and v_tag not in voltages_seen:
                voltages_seen.append(v_tag)
            spans.append(
                LexedSpan(
                    text=match.group(0),
                    raw_slice=request.utterance[cs:ce],
                    kind="EQUIPMENT",
                    voltage_tag=v_tag,
                    norm_start=match.start(),
                    norm_end=match.end(),
                    char_start=cs,
                    char_end=ce,
                    byte_start=bs,
                    byte_end=be,
                )
            )
            tracked.append(
                EntitySlot(
                    entity_id=f"ENT-T{cur_turn_index}-{len(tracked) + 1}",
                    canonical_name=surface,
                    voltage_tag=v_tag,
                    equipment_type=_classify_equipment(surface),
                    turn_index=cur_turn_index,
                )
            )

        for cue in ACTION_VOCAB:
            start = 0
            while True:
                pos = norm_cur.find(cue, start)
                if pos == -1:
                    break
                end = pos + len(cue)
                cs, ce, bs, be = _norm_span_to_raw_offsets(pos, end, norm_to_orig, char_to_byte)
                spans.append(
                    LexedSpan(
                        text=cue,
                        raw_slice=request.utterance[cs:ce],
                        kind="ACTION",
                        voltage_tag=None,
                        norm_start=pos,
                        norm_end=end,
                        char_start=cs,
                        char_end=ce,
                        byte_start=bs,
                        byte_end=be,
                    )
                )
                start = end

        resolved_refs = self._resolve_anaphora(
            request.utterance,
            norm_cur,
            norm_to_orig,
            char_to_byte,
            [ent for ent in tracked if ent.turn_index < cur_turn_index],
        )
        for ref in resolved_refs:
            if ref.voltage_tag and ref.voltage_tag not in voltages_seen:
                voltages_seen.append(ref.voltage_tag)

        expansion_parts = [norm_cur]
        for ref in resolved_refs:
            if ref.resolved_entity not in norm_cur:
                expansion_parts.append(ref.resolved_entity)
        expanded_query = " ".join(expansion_parts)
        tokens = tokenize_domain_text(expanded_query)

        spans.sort(key=lambda s: (s.char_start, s.char_end, s.kind))
        return LexedTurnResult(
            raw_utterance=request.utterance,
            normalized_utterance=norm_cur,
            expanded_query=expanded_query,
            detected_voltages=tuple(voltages_seen),
            spans=tuple(spans),
            resolved_references=tuple(resolved_refs),
            tracked_entities=tuple(tracked),
            tokens=tokens,
            warnings=tuple(warnings),
        )

    def _resolve_anaphora(
        self,
        raw_utterance: str,
        norm_cur: str,
        norm_to_orig: list[tuple[int, int]],
        char_to_byte: list[int],
        tracked: Sequence[EntitySlot],
    ) -> list[ResolvedReference]:
        prior_entities = [ent for ent in tracked if ent.voltage_tag is not None or len(ent.canonical_name) >= 3]
        if not prior_entities:
            return []
        latest_prior = prior_entities[-1]
        resolved: list[ResolvedReference] = []
        for cue in ANAPHORIC_CUES:
            start = 0
            while True:
                pos = norm_cur.find(cue, start)
                if pos == -1:
                    break
                end = pos + len(cue)
                cs, ce, bs, be = _norm_span_to_raw_offsets(pos, end, norm_to_orig, char_to_byte)
                candidate = latest_prior
                if "主变" in cue:
                    for ent in reversed(prior_entities):
                        if ent.equipment_type == "MAIN_TRANSFORMER":
                            candidate = ent
                            break
                resolved.append(
                    ResolvedReference(
                        mention_text=cue,
                        raw_slice=raw_utterance[cs:ce],
                        resolved_entity=candidate.canonical_name,
                        voltage_tag=candidate.voltage_tag,
                        char_start=cs,
                        char_end=ce,
                        byte_start=bs,
                        byte_end=be,
                    )
                )
                start = end
        resolved.sort(key=lambda r: (r.char_start, r.char_end))
        return resolved
