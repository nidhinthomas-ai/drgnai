#!/usr/bin/env python3
"""
verify_ctf_pixel_size.py

Verify pixel size (Å/px) consistency between:
  (1) ctf_new.pkl  (column 1 in the (N,9) array),
  (2) stack headers (.mrc/.mrcs) referenced by *_extract.star,
  (3) STAR optics tables (rlnImagePixelSize), if present.

Usage (recommended: drive from STARs so we check the exact stacks you used):
  python verify_ctf_pixel_size.py --pkl ./ctf_new.pkl \
    --stars ./Datasets/Apoferritin/*_extract.star \
    --search ./Datasets/Apoferritin ./Datasets/Apoferritin/Extract ./Datasets/Apoferritin/MotionCorr

Optional folder scan (if you know where stacks live):
  python verify_ctf_pixel_size.py --pkl ./ctf_new.pkl --stacks ./Datasets/Apoferritin

Install deps if needed:
  pip install mrcfile starfile pandas
"""
from __future__ import annotations
import argparse, glob, os, pickle, sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, List, Set, Tuple

import numpy as np

try:
    import mrcfile  # type: ignore
except Exception:
    mrcfile = None

def _round4(x: float) -> float:
    return float(np.round(x, 4))

def load_pkl_apix(pkl_path: Path) -> Tuple[np.ndarray, Counter]:
    with open(pkl_path, "rb") as f:
        arr = pickle.load(f)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[1] < 2:
        raise RuntimeError(f"{pkl_path} is not an (N,9) numpy array")
    apix = np.asarray(arr[:, 1], dtype=float)
    if np.any(~np.isfinite(apix)) or np.any(apix <= 0):
        bad = np.where((~np.isfinite(apix)) | (apix <= 0))[0][:5]
        raise RuntimeError(f"Invalid Å/px in PKL rows like {bad.tolist()}")
    return apix, Counter(map(_round4, apix))

def pretty_print(title: str, counts: Counter) -> None:
    print(f"\n{title}")
    if not counts:
        print("  (none)")
        return
    total = sum(counts.values())
    for apix, cnt in sorted(counts.items(), key=lambda kv: kv[0]):
        pct = 100.0 * cnt / max(1, total)
        print(f"  {apix:.4f} Å/px  — {cnt:,} ({pct:.1f}%)")
    if len(counts) == 1:
        only = next(iter(counts.keys()))
        print(f"  ⇒ single value detected: {only:.4f} Å/px")
    else:
        print("  ⇒ multiple pixel sizes detected; ensure this is intended.")

# ---------- STAR helpers ----------
def _find_col(df, name: str) -> str | None:
    # Accept '_rlnImageName' or 'rlnImageName' or anything ending with 'ImageName'
    if name in df.columns: return name
    alt = name.lstrip("_")
    if alt in df.columns: return alt
    for c in df.columns:
        if c.endswith("ImageName"): return c
    return None

def _iter_star_dataframes(star_path: Path):
    import starfile  # lazy import
    import pandas as pd
    obj = starfile.read(star_path)
    # Multi-loop: dict of DataFrames; Single-loop: DataFrame
    if isinstance(obj, dict):
        for df in obj.values():
            yield df
    elif hasattr(obj, "columns"):  # pandas DataFrame
        yield obj
    else:
        return

def read_star_optics_apix(star_paths: List[Path]) -> Counter:
    try:
        import pandas as pd  # noqa: F401
    except Exception:
        print("⚠️  'pandas' not installed; skipping STAR optics check.", file=sys.stderr)
        return Counter()
    vals: List[float] = []
    for st in star_paths:
        try:
            for df in _iter_star_dataframes(st):
                cols = [c.lstrip("_") for c in df.columns]
                if "rlnImagePixelSize" in df.columns:
                    series = df["rlnImagePixelSize"]
                elif "ImagePixelSize" in cols:
                    series = df[df.columns[cols.index("ImagePixelSize")]]
                else:
                    continue
                for v in series.dropna().astype(float):
                    if v > 0:
                        vals.append(float(v))
        except Exception as e:
            print(f"⚠️  STAR optics parse failed for {st}: {e}", file=sys.stderr)
    return Counter(map(_round4, vals))

def resolve_stacks_from_stars(star_paths: List[Path], extra_roots: List[Path]) -> Set[Path]:
    stacks: Set[Path] = set()
    for st in star_paths:
        try:
            for df in _iter_star_dataframes(st):
                col = _find_col(df, "_rlnImageName")
                if not col: continue
                series = df[col].astype(str)
                # RELION strings like "000123@some/path/stack.mrcs"
                rels = series.str.split("@").str[1].dropna().unique()
                for rel in rels:
                    candidates = [
                        Path(rel),
                        st.parent / rel,
                        st.parent / Path(rel).name,
                    ]
                    for root in extra_roots:
                        candidates += [root / rel, root / Path(rel).name]
                    for c in candidates:
                        try:
                            c2 = c.resolve()
                        except Exception:
                            c2 = c
                        if c2.is_file():
                            stacks.add(c2)
                            break
        except Exception as e:
            print(f"⚠️  STAR stack resolution failed for {st}: {e}", file=sys.stderr)
    return stacks

# ---------- Header scanners ----------
def scan_header_list(files: Iterable[Path]) -> Counter:
    if mrcfile is None:
        print("⚠️  'mrcfile' not installed; skipping header check.", file=sys.stderr)
        return Counter()
    vals: List[float] = []
    zero_or_missing = 0
    for p in files:
        try:
            with mrcfile.open(p, permissive=True) as m:
                a = float(getattr(m.voxel_size, "x", 0.0) or 0.0)
                if a > 0:
                    vals.append(a)
                else:
                    zero_or_missing += 1
        except Exception:
            zero_or_missing += 1
    if zero_or_missing and not vals:
        print("⚠️  No usable voxel_size found in provided stacks.", file=sys.stderr)
    elif zero_or_missing:
        print(f"ℹ️  Skipped {zero_or_missing} stack(s) with missing/zero voxel_size.", file=sys.stderr)
    return Counter(map(_round4, vals))

def scan_stack_headers(roots: List[Path], recursive: bool = True) -> Counter:
    patterns = ["*.mrc", "*.mrcs"]
    files: List[Path] = []
    for root in roots:
        for pat in patterns:
            glob_pat = str(root / ("**/" + pat if recursive else pat))
            for fn in glob.glob(glob_pat, recursive=recursive):
                files.append(Path(fn))
    return scan_header_list(files)

# ---------- Comparison ----------
def compare_sets(pkl: Counter, hdr: Counter, star: Counter, tol: float) -> int:
    def _ok(src: Counter, dst: Counter) -> bool:
        if not src or not dst:
            return True
        for sv in src.keys():
            if any(abs(sv - tv) <= tol * max(sv, tv) for tv in dst.keys()):
                continue
            return False
        return True
    ok = True
    if hdr and not _ok(pkl, hdr):
        ok = False; print("❌ PKL Å/px does not match stack header Å/px within tolerance.")
    if star and not _ok(pkl, star):
        ok = False; print("❌ PKL Å/px does not match STAR optics Å/px within tolerance.")
    if hdr and star and not _ok(hdr, star):
        ok = False; print("❌ Stack header Å/px does not match STAR optics Å/px within tolerance.")
    return 0 if ok else 1

# ---------- Main ----------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify pixel size consistency (PKL vs stacks vs STAR optics).")
    ap.add_argument("--pkl", required=True, type=Path)
    ap.add_argument("--stars", nargs="*", type=Path, default=[], help="*_extract.star files")
    ap.add_argument("--search", nargs="*", type=Path, default=[], help="Extra roots to resolve stacks from STARs")
    ap.add_argument("--stacks", nargs="*", type=Path, default=[], help="Fallback: scan these roots for .mrc/.mrcs")
    ap.add_argument("--nonrecursive", action="store_true")
    ap.add_argument("--tol", type=float, default=0.01, help="Relative tolerance (default 1%)")
    args = ap.parse_args(argv)

    apix, pkl_counts = load_pkl_apix(args.pkl)
    print(f"Loaded PKL: {args.pkl}  (N={apix.size:,} particles)")
    pretty_print("PKL pixel size distribution (Å/px):", pkl_counts)

    # Resolve stacks from STARs (best-effort exact set)
    hdr_counts = Counter()
    stack_set: Set[Path] = set()
    if args.stars:
        stack_set = resolve_stacks_from_stars(args.stars, args.search)
        print(f"\nResolved {len(stack_set)} stack file(s) from STARs.")
        if not stack_set:
            print("⚠️  Could not resolve any stacks from STARs; check --search roots.", file=sys.stderr)
        hdr_counts = scan_header_list(sorted(stack_set))
        pretty_print("Stack header pixel size distribution (Å/px) [from STAR-resolved stacks]:", hdr_counts)

    # Optional broad scan (in case you prefer directory search)
    if not hdr_counts and args.stacks:
        hdr_counts = scan_stack_headers(args.stacks, recursive=not args.nonrecursive)
        pretty_print("Stack header pixel size distribution (Å/px) [directory scan]:", hdr_counts)

    # STAR optics cross-check
    star_counts = Counter()
    if args.stars:
        star_counts = read_star_optics_apix(args.stars)
        pretty_print("STAR optics rlnImagePixelSize distribution (Å/px):", star_counts)
    else:
        print("\n(ℹ️  Skipping STAR optics check; pass --stars to enable.)")

    status = compare_sets(pkl_counts, hdr_counts, star_counts, tol=args.tol)
    if status == 0:
        print("\n✅ PASS: Pixel sizes are consistent within tolerance.")
    else:
        print("\n⚠️  FAIL: Å/px mismatch detected.")
        print("   - If headers are wrong: fix voxel_size in the .mrc/.mrcs and regenerate the PKL.")
        print("   - If STAR optics are wrong: correct rlnImagePixelSize in data_optics and regenerate the PKL.")
    return status

if __name__ == "__main__":
    sys.exit(main())
