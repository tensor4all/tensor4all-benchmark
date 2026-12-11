#!/usr/bin/env python3
"""Render and validate the four maintained benchmark cases."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

MEASURED = {
    "elementwise_fourier": {"naive", "zipup", "fit", "aci"},
    "gaussian_elementwise": {"global_fit", "global_aci", "patched_fit", "patched_aci"},
    "gaussian_mpo_contraction": {"global_fit", "patched_fit"},
    "vertex_bse_contraction": {"zipup", "fit", "fit_capped"},
}
# Cases present in every sweep, including historical sweeps recorded before
# case 4 (vertex_bse_contraction) was added.
CORE_CASES = {
    "elementwise_fourier",
    "gaussian_elementwise",
    "gaussian_mpo_contraction",
}


def alloc_calls(record: dict) -> str:
    """Allocation count, blank on records written before the counters existed."""
    value = record.get("n_allocations")
    return "" if value is None else str(value)


def alloc_mib(record: dict) -> str:
    value = record.get("allocated_bytes")
    return "" if value is None else f"{value / 2**20:.2f}"


def metadata(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            result[key.strip()] = value.strip()
    return result


def input_patch_count(params: dict) -> object:
    """Input patch count, blank on records written while the patched arms were paused."""
    if "input_patch_count" in params:
        return params["input_patch_count"]
    if "left_input_patch_count" in params:
        return params.get("left_input_patch_count", 0) + params.get(
            "right_input_patch_count", 0
        )
    return ""


def input_patch_chi(params: dict) -> object:
    """Largest input patch bond dimension, blank while the patched arms were paused."""
    if "input_max_patch_chi" in params:
        return params["input_max_patch_chi"]
    if "left_input_max_patch_chi" in params:
        return max(
            params.get("left_input_max_patch_chi", 0),
            params.get("right_input_max_patch_chi", 0),
        )
    return ""


def patched_backend_note(records: list[dict]) -> str | None:
    """Describe which patched backend produced the Gaussian patched rows.

    Returns None when the sweep contains no patched rows at all, rather than
    defaulting a missing ``patched_backend`` field to a legacy backend.
    """
    patched_rows = [
        record for record in records if record["algorithm"].startswith("patched_")
    ]
    if not patched_rows:
        return None

    explicit = {
        record["params"]["patched_backend"]
        for record in patched_rows
        if "patched_backend" in record["params"]
    }
    has_missing = any(
        "patched_backend" not in record["params"] for record in patched_rows
    )
    assert not (explicit and has_missing), (
        f"mixed patched backends in one sweep: {sorted(explicit)} and missing"
    )
    assert len(explicit) <= 1, (
        f"mixed patched backends in one sweep: {sorted(explicit)}"
    )

    global_explicit = {
        record["params"]["patched_backend"]
        for record in records
        if not record["algorithm"].startswith("patched_")
        and "patched_backend" in record["params"]
    }
    if explicit and global_explicit:
        assert global_explicit == explicit, (
            "global and patched rows disagree on patched_backend: "
            f"{sorted(global_explicit)} vs {sorted(explicit)}"
        )

    if not explicit:
        return (
            "Patched arms in this sweep predate the `patched_backend` record field "
            "(recorded before the port to `tensor4all-partitionedtreetn` chain TreeTN) "
            "and are not directly comparable with sweeps recorded on "
            "`tensor4all-partitionedtreetn`."
        )
    backend = next(iter(explicit))
    if backend == "tensor4all-partitionedtreetn":
        return (
            "Patched arms use `tensor4all-partitionedtreetn` (chain TreeTN). "
            "Earlier sweeps recorded on `tensor4all-partitionedtt` (chain TT) "
            "are not directly comparable as the same arm."
        )
    if backend == "tensor4all-partitionedtt":
        return (
            "Patched arms use `tensor4all-partitionedtt` (legacy chain TT). "
            "Later sweeps recorded on `tensor4all-partitionedtreetn` (chain TreeTN) "
            "are not directly comparable as the same arm."
        )
    return (
        f"Patched arms use `{backend}`. "
        "Sweeps recorded on a different patched backend are not directly comparable "
        "as the same arm."
    )


def render_report(profile: Path, *, require_all_cases: bool = False) -> str:
    """Validate raw records in ``profile`` and return the rendered report Markdown."""
    records = [
        json.loads(path.read_text()) for path in sorted((profile / "raw").glob("*.json"))
    ]
    assert records, f"no JSON records in {profile / 'raw'}"
    grouped = defaultdict(list)
    for record in records:
        assert record["schema_version"] == 1
        assert record["case"] in MEASURED, record["case"]
        case = record["case"]
        assert record["algorithm"] in MEASURED[case], record["algorithm"]
        grouped[case].append(record)
    if require_all_cases:
        assert set(grouped) == set(MEASURED), set(grouped)
    else:
        assert CORE_CASES <= set(grouped) <= set(MEASURED), set(grouped)
    for case in grouped:
        arms = MEASURED[case]
        assert arms <= {record["algorithm"] for record in grouped[case]}, set(
            grouped[case]
        )
        by_instance = defaultdict(list)
        for record in grouped[case]:
            params = record["params"]
            key = next(
                (
                    params[name]
                    for name in ("k_max", "n_gauss", "input_tolerance")
                    if name in params
                ),
                None,
            )
            by_instance[key].append(record["algorithm"])
        for key, actual in by_instance.items():
            assert arms <= set(actual), (case, key, actual)
            assert len(actual) == len(set(actual)), (case, key, actual)
    gaussian_records = (
        grouped["gaussian_elementwise"] + grouped["gaussian_mpo_contraction"]
    )
    for record in gaussian_records:
        params = record["params"]
        assert params["patch_cap"] == 128
        assert params["input_l2_rtol"] == 1e-6
        assert params["external_error_metric"] == "sampled_relative_l2"
        assert record["max_error"] <= 1e-4
    run = metadata(profile / "run.yaml")
    lines = [
        "# Tensor4all benchmark results",
        "",
        f"Profile: `{run['profile']}`. CPU: {run['chip']}. Threads: {run['threads']}. CPU affinity: {run['cpu_affinity']}. Source revision: `{run['repo_rev']}`. tensor4all-rs revision: `{run['tensor4all_rs_rev']}`.",
        "",
        "The source revision identifies the clean code that was measured. The commit adding these generated records necessarily follows that revision.",
        "",
        "All timings exclude input construction, cache I/O, format conversion, patch preparation, output conversion and accuracy evaluation. Gaussian inputs use independent two-dimensional interpolative decompositions, balanced pairwise addition, final relative-L2/SVD tolerance `1e-6`, and fixed patch cap 128.",
    ]
    backend_note = patched_backend_note(gaussian_records)
    if backend_note is not None:
        lines += ["", backend_note]
    lines += [
        "",
        "## Case 1: Fourier elementwise",
        "",
        "| input χ | K | arm | time (s) | sampled relative L2 | output χ | parameters | allocations | allocated (MiB) |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for record in sorted(
        grouped["elementwise_fourier"],
        key=lambda item: (
            item["input_max_bond_dim"],
            item["params"]["k_max"],
            item["algorithm"],
        ),
    ):
        lines.append(
            f"| {record['input_max_bond_dim']} | {record['params']['k_max']} | {record['algorithm']} | {record['wall_time_median_secs']:.6f} | {record['max_error']:.3e} | {record['output_max_bond_dim']} | {record.get('n_params', '')} | {alloc_calls(record)} | {alloc_mib(record)} |"
        )
    for case, title in [
        ("gaussian_elementwise", "Case 2: Gaussian elementwise, global versus patched"),
        (
            "gaussian_mpo_contraction",
            "Case 3: Gaussian MPO-MPO contraction, global versus patched",
        ),
    ]:
        lines += [
            "",
            f"## {title}",
            "",
            "| input χ | raw χ | N | R | arm | time (s) | sampled relative L2 | input patches | input max patch χ | output patches | parameters | allocations | allocated (MiB) | speedup |",
            "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for record in sorted(
            grouped[case],
            key=lambda item: (item["input_max_bond_dim"], item["algorithm"]),
        ):
            params = record["params"]
            raw_chi = max(params["raw_left_chi"], params["raw_right_chi"])
            speedup = params.get("speedup_vs_global", 1.0)
            lines.append(
                f"| {record['input_max_bond_dim']} | {raw_chi} | {params['n_gauss']} | {params['r']} | {record['algorithm']} | {record['wall_time_median_secs']:.6f} | {record['max_error']:.3e} | {input_patch_count(params)} | {input_patch_chi(params)} | {record.get('n_patches', 1)} | {record.get('n_params', '')} | {alloc_calls(record)} | {alloc_mib(record)} | {speedup:.3f} |"
            )
    if "vertex_bse_contraction" in grouped:
        lines += [
            "",
            "## Case 4: vertex Bethe-Salpeter contraction",
            "",
            "| τ | input χ | arm | time (s) | relative L2 | exact product L2 | output χ | parameters | allocations | allocated (MiB) |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for record in sorted(
            grouped["vertex_bse_contraction"],
            key=lambda item: (-item["params"]["input_tolerance"], item["algorithm"]),
        ):
            params = record["params"]
            lines.append(
                f"| {params['input_tolerance']:.0e} | {record['input_max_bond_dim']} | {record['algorithm']} | {record['wall_time_median_secs']:.6f} | {record['max_error']:.3e} | {params['exact_product_error']:.3e} | {record['output_max_bond_dim']} | {record.get('n_params', '')} | {alloc_calls(record)} | {alloc_mib(record)} |"
            )
    return "\n".join(lines) + "\n"


def main(
    profiles: list[Path], *, check: bool = False, require_all_cases: bool = False
) -> None:
    stale = []
    for profile in profiles:
        rendered = render_report(profile, require_all_cases=require_all_cases)
        report_path = profile / "report.md"
        if check:
            current = report_path.read_text() if report_path.exists() else ""
            if current != rendered:
                stale.append(profile)
        else:
            report_path.write_text(rendered)
    if stale:
        for profile in stale:
            print(
                f"{profile / 'report.md'} is out of date; run python3 scripts/report.py {profile}",
                file=sys.stderr,
            )
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail instead of writing when report.md is missing or out of date",
    )
    parser.add_argument(
        "--require-all-cases",
        action="store_true",
        help="require all four maintained cases (reject historical 3-case sweeps)",
    )
    parser.add_argument(
        "profiles",
        nargs="+",
        type=Path,
        help="sweep directory (result/<profile>/<rev12>)",
    )
    args = parser.parse_args()
    main(args.profiles, check=args.check, require_all_cases=args.require_all_cases)
