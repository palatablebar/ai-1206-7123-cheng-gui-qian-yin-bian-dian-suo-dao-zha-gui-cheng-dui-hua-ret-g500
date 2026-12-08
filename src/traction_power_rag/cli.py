"""Command-line interface for traction_power_rag."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from traction_power_rag.rag_coordinator import TractionRagCoordinator


def _build_coordinator(db_path: str | None) -> TractionRagCoordinator:
    if db_path is not None:
        return TractionRagCoordinator(db_path=db_path)
    tmp_dir = tempfile.mkdtemp(prefix="traction_rag_cli_")
    return TractionRagCoordinator(db_path=Path(tmp_dir) / "cli_state.sqlite3")


def build_parser() -> argparse.ArgumentParser:
    """Construct argparse CLI supporting demo, degraded, ask, edition, and eval."""
    parser = argparse.ArgumentParser(
        prog="traction_power_rag",
        description="Urban rail traction substation SOP conversational RAG CLI",
    )
    parser.add_argument("--db", default=None, help="Optional SQLite WAL database file path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run full end-to-end substation SOP demo")
    sub.add_parser("degraded", help="Run degraded error, cycle, lock, and OOD edge cases")

    ask_p = sub.add_parser("ask", help="Query traction switching SOP with ACL & grounding")
    ask_p.add_argument("--operator", default="OP-CLI-01")
    ask_p.add_argument("--role", required=True, choices=["TRAINEE_OBSERVER", "DC_1500V", "AC_35KV", "MAIN_110KV"])
    ask_p.add_argument("--query", required=True)
    ask_p.add_argument("--history", action="append", default=[])
    ask_p.add_argument("--at-utc", default="2026-06-15T01:00:00Z")
    ask_p.add_argument("--top-k", type=int, default=3)

    ed_p = sub.add_parser("edition", help="Inspect or mutate SOP edition vault")
    ed_sub = ed_p.add_subparsers(dest="edition_action", required=True)
    ed_sub.add_parser("state", help="Show current edition vault state")

    pub_p = ed_sub.add_parser("publish", help="Publish a new SOP revision")
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--rev-id", required=True)
    pub_p.add_argument("--clause-id", required=True)
    pub_p.add_argument("--version-num", type=int, required=True)
    pub_p.add_argument("--title", required=True)
    pub_p.add_argument("--voltage-level", required=True)
    pub_p.add_argument("--equipment-code", required=True)
    pub_p.add_argument("--start-utc", required=True)
    pub_p.add_argument("--end-utc", default=None)
    pub_p.add_argument("--supersedes", default=None)
    pub_p.add_argument("--content", required=True)

    rev_p = ed_sub.add_parser("revoke", help="Revoke an existing SOP revision")
    rev_p.add_argument("--expected-version", type=int, required=True)
    rev_p.add_argument("--rev-id", required=True)
    rev_p.add_argument("--reason", default="Revoked via CLI")

    eval_p = sub.add_parser("eval", help="Run offline RAG evaluation")
    eval_p.add_argument("--cases", default=None, help="Optional JSON file containing eval_cases")
    eval_p.add_argument("--top-k", type=int, default=3)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    coord = _build_coordinator(args.db)

    try:
        if args.command == "demo":
            result = coord.run_demo()
        elif args.command == "degraded":
            result = coord.run_degraded()
        elif args.command == "ask":
            result = coord.ask_switching_sop(
                {
                    "operator_id": args.operator,
                    "role_level": args.role,
                    "utterance": args.query,
                    "history": list(args.history),
                    "query_utc": args.at_utc,
                    "top_k": args.top_k,
                }
            )
        elif args.command == "edition":
            if args.edition_action == "state":
                result = coord.get_edition_state()
            elif args.edition_action == "publish":
                result = coord.publish_edition(
                    {
                        "expected_version": args.expected_version,
                        "rev_id": args.rev_id,
                        "clause_id": args.clause_id,
                        "version_num": args.version_num,
                        "title": args.title,
                        "voltage_level": args.voltage_level,
                        "equipment_code": args.equipment_code,
                        "effective_start_utc": args.start_utc,
                        "effective_end_utc": args.end_utc,
                        "supersedes_rev_id": args.supersedes,
                        "content": args.content,
                    }
                )
            elif args.edition_action == "revoke":
                result = coord.revoke_edition(
                    {
                        "expected_version": args.expected_version,
                        "rev_id": args.rev_id,
                        "reason": args.reason,
                    }
                )
            else:
                parser.error(f"Unknown edition action: {args.edition_action}")
                return 2
        elif args.command == "eval":
            payload: dict[str, object] = {"top_k": args.top_k}
            if args.cases:
                with open(args.cases, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                payload["cases"] = raw.get("eval_cases", raw) if isinstance(raw, dict) else raw
            result = coord.evaluate_rag(payload)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc), "code": type(exc).__name__}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
