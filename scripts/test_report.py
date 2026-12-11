#!/usr/bin/env python3
"""Tests for scripts/report.py provenance logic and binary arm agreement."""

import re
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import report  # noqa: E402


def parse_binary_arms(source: Path) -> tuple[str, list[str], list[str]]:
    text = source.read_text()
    case_match = re.search(r'const\s+CASE:\s*&str\s*=\s*"([^"]+)"\s*;', text)
    if case_match is None:
        raise AssertionError(f"{source}: missing const CASE")
    measured_match = re.search(
        r"const\s+MEASURED_ARMS:\s*\[&str;\s*\d+\]\s*=\s*\[([^\]]+)\]\s*;",
        text,
        re.S,
    )
    if measured_match is None:
        raise AssertionError(f"{source}: missing const MEASURED_ARMS")
    measured = re.findall(r'"([^"]+)"', measured_match.group(1))
    default_match = re.search(r'const\s+DEFAULT_ARMS:\s*&str\s*=\s*"([^"]+)"\s*;', text)
    if default_match is None:
        raise AssertionError(f"{source}: missing const DEFAULT_ARMS")
    default = [item.strip() for item in default_match.group(1).split(",")]
    return case_match.group(1), measured, default


class ReportTests(unittest.TestCase):
    def test_binaries_measured_and_default_arms_match_report_py(self) -> None:
        binaries = sorted((REPO_ROOT / "src" / "bin").glob("*.rs"))
        self.assertTrue(binaries, "no benchmark binaries found in src/bin")
        discovered: dict[str, set[str]] = {}
        for binary in binaries:
            case, measured, default = parse_binary_arms(binary)
            self.assertEqual(
                len(measured),
                len(set(measured)),
                f"{binary}: duplicate entries in MEASURED_ARMS",
            )
            self.assertEqual(
                default,
                measured,
                f"{binary}: DEFAULT_ARMS does not match MEASURED_ARMS",
            )
            self.assertNotIn(case, discovered, f"duplicate case {case!r}")
            discovered[case] = set(measured)
        self.assertEqual(discovered, report.MEASURED)

    def test_patched_backend_note_omitted_when_no_patched_rows(self) -> None:
        records = [
            {"algorithm": "global_fit", "params": {}},
            {"algorithm": "global_aci", "params": {}},
        ]
        self.assertIsNone(report.patched_backend_note(records))

    def test_patched_backend_note_partitionedtreetn(self) -> None:
        records = [
            {
                "algorithm": "global_fit",
                "params": {"patched_backend": "tensor4all-partitionedtreetn"},
            },
            {
                "algorithm": "patched_fit",
                "params": {"patched_backend": "tensor4all-partitionedtreetn"},
            },
        ]
        note = report.patched_backend_note(records)
        self.assertIsNotNone(note)
        assert note is not None
        self.assertIn("tensor4all-partitionedtreetn", note)
        self.assertIn("chain TreeTN", note)

    def test_patched_backend_note_legacy_explicit(self) -> None:
        records = [
            {
                "algorithm": "patched_fit",
                "params": {"patched_backend": "tensor4all-partitionedtt"},
            }
        ]
        note = report.patched_backend_note(records)
        self.assertIsNotNone(note)
        assert note is not None
        self.assertIn("tensor4all-partitionedtt", note)
        self.assertIn("legacy chain TT", note)

    def test_patched_backend_note_missing_field_does_not_default_to_partitionedtt(
        self,
    ) -> None:
        records = [
            {"algorithm": "global_fit", "params": {}},
            {"algorithm": "patched_fit", "params": {}},
        ]
        note = report.patched_backend_note(records)
        self.assertIsNotNone(note)
        assert note is not None
        self.assertIn("predate the `patched_backend` record field", note)
        self.assertNotIn("tensor4all-partitionedtt", note)

    def test_patched_backend_note_rejects_mixed_backends(self) -> None:
        with self.assertRaises(AssertionError):
            report.patched_backend_note(
                [
                    {
                        "algorithm": "patched_fit",
                        "params": {"patched_backend": "tensor4all-partitionedtreetn"},
                    },
                    {"algorithm": "patched_aci", "params": {}},
                ]
            )
        with self.assertRaises(AssertionError):
            report.patched_backend_note(
                [
                    {
                        "algorithm": "patched_fit",
                        "params": {"patched_backend": "tensor4all-partitionedtreetn"},
                    },
                    {
                        "algorithm": "patched_aci",
                        "params": {"patched_backend": "tensor4all-partitionedtt"},
                    },
                ]
            )
        with self.assertRaises(AssertionError):
            report.patched_backend_note(
                [
                    {
                        "algorithm": "global_fit",
                        "params": {"patched_backend": "tensor4all-partitionedtt"},
                    },
                    {
                        "algorithm": "patched_fit",
                        "params": {"patched_backend": "tensor4all-partitionedtreetn"},
                    },
                ]
            )

    def test_committed_sweeps_render_and_match_committed_reports(self) -> None:
        runs = sorted((REPO_ROOT / "result").glob("*/*/run.yaml"))
        self.assertTrue(runs, "no committed sweeps found under result/")
        for run in runs:
            sweep_dir = run.parent
            rendered = report.render_report(sweep_dir)
            self.assertNotIn("\u2014", rendered)
            self.assertNotIn("\u2013", rendered)
            self.assertEqual((sweep_dir / "report.md").read_text(), rendered)


if __name__ == "__main__":
    unittest.main()
