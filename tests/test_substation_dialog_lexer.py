"""Unit tests for substation_dialog_lexer."""

from __future__ import annotations

import unittest

from traction_power_rag.substation_dialog_lexer import (
    DialogLexRequest,
    SubstationDialogLexerService,
)


class TestSubstationDialogLexer(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SubstationDialogLexerService()

    def test_bom_zerowidth_fullwidth_and_emoji_preserve_exact_char_and_byte_offsets(self) -> None:
        raw = "\ufeff请确认⚡\u200b３５ｋＶ母联开关\u200c400热备用转冷备用步骤"
        req = DialogLexRequest(utterance=raw, operator_id="OP-01", role_level="AC_35KV")
        res = self.service.lex_dialog(req)

        self.assertIn("STRIPPED_UTF8_BOM", res.warnings)
        self.assertIn("STRIPPED_ZERO_WIDTH_CHARS", res.warnings)
        self.assertIn("35kV母联开关400", res.normalized_utterance)

        raw_bytes = raw.encode("utf-8")
        equip_spans = [s for s in res.spans if s.kind == "EQUIPMENT"]
        self.assertTrue(equip_spans)
        for span in res.spans:
            self.assertEqual(raw[span.char_start : span.char_end], span.raw_slice)
            self.assertEqual(
                raw_bytes[span.byte_start : span.byte_end].decode("utf-8"),
                span.raw_slice,
            )

    def test_multiturn_coreference_resolves_anaphoric_bus_tie_switch(self) -> None:
        raw_cur = "刚才那个\u200b３５ｋＶ母联开关拉开隔离刀闸后怎么挂接地刀闸？"
        req = DialogLexRequest(
            utterance=raw_cur,
            history=("准备把35kV母联开关400从热备用转冷备用",),
            operator_id="OP-02",
            role_level="AC_35KV",
        )
        res = self.service.lex_dialog(req)

        self.assertEqual(len(res.resolved_references), 1)
        ref = res.resolved_references[0]
        self.assertEqual(ref.resolved_entity, "35kV母联开关400")
        self.assertEqual(ref.voltage_tag, "AC_35KV")
        self.assertEqual(raw_cur[ref.char_start : ref.char_end], ref.raw_slice)
        self.assertEqual(
            raw_cur.encode("utf-8")[ref.byte_start : ref.byte_end].decode("utf-8"),
            ref.raw_slice,
        )
        self.assertIn("35kV母联开关400", res.expanded_query)

    def test_multiturn_coreference_prefers_main_transformer_when_mentioned(self) -> None:
        req = DialogLexRequest(
            utterance="那台主变停电前先合中性点接地刀闸吗？",
            history=(
                "先核对1500V直流馈线断路器211状态",
                "接着准备110kV主变1号停电倒闸",
            ),
            operator_id="OP-03",
            role_level="MAIN_110KV",
        )
        res = self.service.lex_dialog(req)
        self.assertEqual(len(res.resolved_references), 1)
        self.assertEqual(res.resolved_references[0].resolved_entity, "110kV主变1号")
        self.assertIn("MAIN_110KV", res.detected_voltages)

    def test_voltage_tags_and_actions_extracted_with_canonical_tags(self) -> None:
        raw = "１５００Ｖ直流馈线断路器211分闸后摇至试验位置并验电挂接地线"
        res = self.service.lex_dialog(DialogLexRequest(utterance=raw))
        self.assertEqual(res.detected_voltages, ("DC_1500V",))
        actions = {s.text for s in res.spans if s.kind == "ACTION"}
        self.assertTrue({"分闸", "摇至试验位置", "验电", "挂接地线"}.issubset(actions))

    def test_rejects_empty_or_zero_width_only_utterance(self) -> None:
        with self.assertRaises(ValueError):
            self.service.lex_dialog(DialogLexRequest(utterance="\ufeff\u200b\u200c   "))

    def test_whitespace_collapse_preserves_non_overlapping_byte_bounds(self) -> None:
        raw = "  110kV\t\t主变1号   停电  "
        res = self.service.lex_dialog(DialogLexRequest(utterance=raw))
        raw_bytes = raw.encode("utf-8")
        for span in res.spans:
            self.assertGreaterEqual(span.byte_start, 0)
            self.assertLessEqual(span.byte_end, len(raw_bytes))
            self.assertEqual(raw_bytes[span.byte_start : span.byte_end].decode("utf-8"), span.raw_slice)
