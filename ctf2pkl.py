#!/usr/bin/env python3
"""
ctf2onepkl.py – consolidate per‑particle CTF parameters (RELION ≥3.1 format)
into one (N × 9) float32 array expected by cryoDRGN‑AI.

Output order:
  0 box size (pix)   3 Defocus V (Å)        6 Cs (mm)
  1 pixel size (Å)   4 Defocus angle (deg)  7 amplitude‑contrast w
  2 Defocus U (Å)    5 Voltage (kV)         8 phase‑shift (deg)
"""
from __future__ import annotations
import argparse, pickle, sys
from pathlib import Path
import mrcfile, numpy as np, pandas as pd, starfile
from tqdm.auto import tqdm

# ---------- helper -----------------------------------------------------------
def read_star_with_optics(path: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Return (images_df, optics_df_or_None)."""
    obj = starfile.read(path)
    if isinstance(obj, pd.DataFrame):              # single‑loop STAR (rare)
        return obj, None
    loops = list(obj.values())
    # data_optics loop contains Voltage; data_images has ImageName
    optics = next((df for df in loops if "rlnVoltage" in df.columns), None)
    images = next((df for df in loops if "rlnImageName" in df.columns), None)
    if images is None:
        raise RuntimeError(f"No data_images loop in {path}")
    # strip leading underscores
    images.columns = images.columns.str.lstrip("_")
    if optics is not None:
        optics.columns = optics.columns.str.lstrip("_")
    return images, optics


def resolve_stack(rel_path: str, star: Path, roots: list[Path]) -> Path | None:
    p = Path(rel_path)
    cands = [p, star.parent / p, star.parent / p.name,
             star.with_name(p.name),
             star.with_name(star.name.replace("_extract.star", ".mrcs")),
             *[(r / p.name) for r in roots]]
    return next((c.resolve() for c in cands if c.is_file()), None)


# STAR → output matrix columns
COL_DIRECT = {"rlnDefocusU": 2, "rlnDefocusV": 3, "rlnDefocusAngle": 4,
              "rlnPhaseShift": 8}

# -------- main ---------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input",  required=True, type=Path)
    ap.add_argument("-o", "--output", required=True, type=Path)
    ap.add_argument("-s", "--search", nargs="*",  default=[], type=Path)
    ap.add_argument("-q", "--quiet",  action="store_true")
    a = ap.parse_args(argv)

    in_dir   = a.input.expanduser().resolve()
    out_pkl  = a.output.expanduser().resolve()
    roots    = [d.expanduser().resolve() for d in a.search]
    verbose  = not a.quiet
    if not in_dir.is_dir():
        ap.error(f"{in_dir} is not a directory")

    if out_pkl.exists():
        print(f"{out_pkl} already exists – delete first to regenerate."); return

    stars = sorted(in_dir.glob("*_extract.star"))
    if not stars: print("Nothing to do."); return

    # Pass 1 – count
    n, stack_info = 0, {}
    for st in stars:
        imgs, _ = read_star_with_optics(st)
        for rel_stack, grp in imgs.groupby(imgs["rlnImageName"].str.split("@").str[1]):
            sp = resolve_stack(rel_stack, st, roots)
            if sp and sp not in stack_info:
                with mrcfile.open(sp, permissive=True) as m:
                    stack_info[sp] = (m.data.shape[0], m.data.shape[1], float(m.voxel_size.x))
            n += len(grp)
    if verbose:
        print(f"Collecting CTF for {n:,} particles across {len(stack_info)} stacks")

    ctf = np.full((n, 9), np.nan, np.float32)

    w_idx = 0
    iterator = tqdm(stars, unit="STAR") if verbose else stars
    for st in iterator:
        imgs, optics = read_star_with_optics(st)
        # build OpticsGroup → (volt, Cs, w, pix) lookup
        defaults = (300.0, 2.7, 0.07, np.nan)   # sensible defaults
        lut = {}
        if optics is not None:
            for _, row in optics.iterrows():
                key = int(row["rlnOpticsGroup"])
                lut[key] = (float(row.get("rlnVoltage",  defaults[0])),
                            float(row.get("rlnSphericalAberration", defaults[1])),
                            float(row.get("rlnAmplitudeContrast",   defaults[2])),
                            float(row.get("rlnImagePixelSize",      defaults[3])))
        img_col = "rlnImageName"
        for rel_stack, rows in imgs.groupby(imgs[img_col].str.split("@").str[1]):
            sp = resolve_stack(rel_stack, st, roots)
            if sp is None: continue
            _, box, psize_stack = stack_info[sp]
            for _, row in rows.iterrows():
                # cols 0–1
                opt = lut.get(int(row["rlnOpticsGroup"]), defaults)
                ctf[w_idx, 0] = box
                ctf[w_idx, 1] = opt[3] if not np.isnan(opt[3]) else psize_stack
                # direct per‑particle cols
                for k, col in COL_DIRECT.items():
                    if k in row and pd.notna(row[k]):
                        ctf[w_idx, col] = float(row[k])
                # optics‑level cols
                ctf[w_idx, 5] = opt[0]   # Voltage
                ctf[w_idx, 6] = opt[1]   # Cs
                ctf[w_idx, 7] = opt[2]   # w
                w_idx += 1

    assert w_idx == n
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, "wb") as fh:
        pickle.dump(ctf, fh, protocol=4)
    if verbose:
        print(f"✅ wrote {out_pkl} (array shape {ctf.shape})")

if __name__ == "__main__":
    sys.exit(main())
