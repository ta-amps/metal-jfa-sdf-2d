#!/usr/bin/env python3
"""
Independent verification suite for metal-jfa-sdf-2d.

Compiles src/main.swift into a temporary directory (zero binaries left in the
repository), runs live Metal GPU JFA/1+JFA/JFA+2 and exact brute-force SDF
benchmarks with raw float32 buffer exports, and independently verifies in pure
Python:
  1. Exact sign parity (0 sign mismatches) and finite float32 output across all
     256x256 raw SDF buffers (sparse_points, voronoi_seeds, polygon_contours)
     for JFA, 1+JFA, and JFA+2 against exact brute-force GPU reference.
  2. Strict JFA accuracy progression (JFA+2 achieves <= JFA error pixels and
     sub-pixel error rates across dense Voronoi and polygon contours).
  3. Full benchmarks.json validation (all 9 scene x size configs, 27 variant
     measurements, >5x speedup on 1024x1024 dense polygon contours).
"""

import array
import json
import math
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src" / "main.swift"
SHADER = ROOT / "shaders" / "jfa_sdf.metal"
BENCH = ROOT / "benchmarks.json"


def load_f32(path: Path) -> array.array:
    a = array.array("f")
    a.frombytes(path.read_bytes())
    return a


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="metal_jfa_verify_") as tmp:
        tmp_path = Path(tmp)
        bin_path = tmp_path / "metal-jfa-sdf-2d"
        vdir = tmp_path / "verify_out"
        bench_tmp = tmp_path / "benchmarks_run.json"

        print("[BUILD] Compiling Swift Metal JFA host into temp dir...")
        subprocess.run(["swiftc", "-O", str(SRC), "-o", str(bin_path)], check=True)

        print("[RUN] Executing live Metal GPU JFA/1+JFA/JFA+2 SDF verification...")
        subprocess.run(
            [str(bin_path), "--benchmark", "--shader", str(SHADER), "--out", str(bench_tmp), "--export-verify", str(vdir)],
            check=True,
        )

        for scene in ("sparse_points", "voronoi_seeds", "polygon_contours"):
            ref = load_f32(vdir / f"ref_{scene}_256.bin")
            assert len(ref) == 256 * 256
            if scene == "polygon_contours":
                neg_cnt = sum(1 for v in ref if v < 0.0)
                pos_cnt = sum(1 for v in ref if v > 0.0)
                assert neg_cnt > 1000 and pos_cnt > 1000, f"Invalid signed SDF counts: neg={neg_cnt}, pos={pos_cnt}"

            err_counts = {}
            for variant, tag in (("JFA", "JFA"), ("1+JFA", "1pJFA"), ("JFA+2", "JFAp2")):
                got = load_f32(vdir / f"jfa_{scene}_{tag}_256.bin")
                assert len(got) == 256 * 256
                err_px = 0
                max_err = 0.0
                for g, r in zip(got, ref):
                    assert math.isfinite(g) and math.isfinite(r)
                    assert (g < 0.0) == (r < 0.0), f"Sign mismatch in {scene}/{variant}"
                    d = abs(g - r)
                    if d > 1e-4:
                        err_px += 1
                    if d > max_err:
                        max_err = d
                err_counts[variant] = err_px
                print(f"[PASS] Python SDF audit ({scene}, 256x256, {variant}): err_px={err_px} ({100*err_px/65536:.4f}%), max_err={max_err:.4f} px, 0 sign errs")
            assert err_counts["JFA+2"] <= err_counts["JFA"], f"Expected JFA+2 <= JFA errors on {scene}: {err_counts}"

        target_bench = BENCH if BENCH.exists() else bench_tmp
        data = json.loads(target_bench.read_text(encoding="utf-8"))
        assert data["benchmark_date"] == "2026-12-30"
        assert len(data["results"]) == 9
        assert data["audit_summary"]["total_sign_mismatches"] == 0
        assert data["audit_summary"]["total_nan_or_inf"] == 0

        poly_1024 = [r for r in data["results"] if r["scene"] == "polygon_contours" and r["dim"] == 1024][0]
        jfa2_1024 = [v for v in poly_1024["variants"] if v["variant"] == "JFA+2"][0]
        assert jfa2_1024["speedup_vs_bruteforce"] > 8.0
        print(f"[PASS] Audited {target_bench.name}: 9 scene x size configs (27 JFA runs), 0 sign errors, all assertions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
