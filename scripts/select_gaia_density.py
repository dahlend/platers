#!/usr/bin/env python3
"""Density-targeted Gaia DR3 selection from a local HEALPix-split copy of gaia_source.

A flat magnitude limit gives a catalog that is far too sparse at high galactic
latitude for narrow fields and needlessly huge in the plane. This instead keeps
a star when either

  * it is one of the `--per-cell` brightest stars in its nested HEALPix cell at
    `--cell-level` (a uniform sky density, reaching deeper where the sky is
    sparse), or
  * it is brighter than `--keep-brighter` (so the result is a superset of the
    old flat-limit catalog).

The default, 4 stars per level-10 cell (3.4' cells, ~1220 stars/deg^2), puts at
least ~24 stars in any 10' field and ~64 in any 15' field. Because the brightest k stars of any coarser cell are
always among the brightest k of its children, every coarser brightest-per-cell
uniformization (k <= per-cell) the index builder runs is preserved.

Input layout (one file per level-7 nested cell, split on the DR3 position):
    <root>/<level2>/<level4>/<level7>/gaia.parquet
with columns source_id, ra, decl, pmra, pmdec, phot_g_mean_mag. Cells are
computed from (ra, dec), the same cells as `platers_core::healpix::ang_to_nested` in
the index builder. (The HEALPix index packed into a Gaia source_id is
NOT used: it reflects a preliminary position and puts ~0.13% of stars in a
neighboring level-10 cell.)
The readme's "Catalog" section describes how to make this layout from ESA's
bulk download of gaia_source.

Output: one `part_<level2>.parquet` (ra, dec, mag, id=source_id, pmra, pmdec)
per level-2 cell. Resumable: finished parts are skipped.

Usage: python select_gaia_density.py --root gaia_healpix7 --out DIR
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = ["source_id", "ra", "decl", "pmra", "pmdec", "phot_g_mean_mag"]
LEAF_LEVEL = 7


def select_leaf(path, leaf, a):
    """Select stars from one level-7 leaf file. Returns (arrays, stats row)."""
    t = pq.read_table(path, columns=COLUMNS)
    sid = t["source_id"].to_numpy()
    g = t["phot_g_mean_mag"].to_numpy(zero_copy_only=False).astype(np.float64)
    ra, dec = t["ra"].to_numpy(), t["decl"].to_numpy()
    n_rows = len(sid)
    all_cells = hp.ang2pix(2**a.cell_level, ra, dec, nest=True, lonlat=True)
    wrong_leaf = int(np.count_nonzero((all_cells >> (2 * (a.cell_level - LEAF_LEVEL))) != leaf))

    valid = np.isfinite(g) & (g <= a.faint_limit)
    n_null = int(np.count_nonzero(~np.isfinite(g)))
    idx = np.flatnonzero(valid)
    sid_v, g_v = sid[idx], g[idx]
    cell = all_cells[idx]

    # Sort by (cell, mag, source_id): rank within the cell is then the offset
    # from the cell's first row. source_id breaks magnitude ties deterministically.
    order = np.lexsort((sid_v, g_v, cell))
    cell_s, g_s = cell[order], g_v[order]
    first = np.flatnonzero(np.r_[True, cell_s[1:] != cell_s[:-1]])
    counts = np.diff(np.r_[first, len(cell_s)])
    rank = np.arange(len(cell_s)) - np.repeat(first, counts)
    by_rank = rank < a.per_cell
    keep = by_rank | (g_s <= a.keep_brighter)
    sel = idx[order[keep]]

    cells_per_leaf = 4 ** (a.cell_level - LEAF_LEVEL)
    n_full = int(np.count_nonzero(counts >= a.per_cell))
    stats = (
        leaf,
        n_rows,
        n_null,
        int(keep.sum()),
        int(np.count_nonzero(g_s <= a.keep_brighter)),
        cells_per_leaf - n_full,  # cells that could not supply `per_cell` stars
        cells_per_leaf - len(counts),  # cells with no usable star at all
        float(g_s[by_rank].max()) if by_rank.any() else np.nan,
        wrong_leaf,
    )
    out = {
        "ra": ra[sel],
        "dec": dec[sel],
        "mag": g[sel],
        "id": sid[sel],
        "pmra": t["pmra"].to_numpy(zero_copy_only=False)[sel].astype(np.float32),
        "pmdec": t["pmdec"].to_numpy(zero_copy_only=False)[sel].astype(np.float32),
    }
    return out, stats


def process_top(args):
    top, a = args
    part = os.path.join(a.out, f"part_{top:03d}.parquet")
    if os.path.exists(part):
        return top, 0, 0, True
    cols = {k: [] for k in ("ra", "dec", "mag", "id", "pmra", "pmdec")}
    stats = []
    top_dir = os.path.join(a.root, str(top))
    # Only the numbered cell directories; skips strays such as .DS_Store.
    def cells(path):
        return sorted((d for d in os.listdir(path) if d.isdigit()), key=int)

    for l4 in cells(top_dir):
        l4_dir = os.path.join(top_dir, l4)
        for leaf in cells(l4_dir):
            out, st = select_leaf(os.path.join(l4_dir, leaf, "gaia.parquet"), int(leaf), a)
            for k in cols:
                cols[k].append(out[k])
            stats.append(st)
    arr = {k: np.concatenate(v) for k, v in cols.items()}
    table = pa.table(
        {
            "ra": pa.array(arr["ra"], type=pa.float64()),
            "dec": pa.array(arr["dec"], type=pa.float64()),
            "mag": pa.array(arr["mag"], type=pa.float64()),
            "id": pa.array(arr["id"], type=pa.int64()),
            # NaN (missing proper motion) -> null
            "pmra": pa.array(arr["pmra"], type=pa.float32(), from_pandas=True),
            "pmdec": pa.array(arr["pmdec"], type=pa.float32(), from_pandas=True),
        }
    )
    stats = np.array(stats, dtype=np.float64)
    pq.write_table(table, part + ".tmp", compression="zstd")
    os.replace(part + ".tmp", part)  # the part's existence marks completion
    return top, int(stats[:, 1].sum()), table.num_rows, False


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", required=True, help="level-7 HEALPix split of gaia_source")
    p.add_argument("--out", required=True)
    p.add_argument("--cell-level", type=int, default=10)
    p.add_argument("--per-cell", type=int, default=4)
    p.add_argument("--keep-brighter", type=float, default=13.5)
    p.add_argument("--faint-limit", type=float, default=21.0)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--tops", type=str, default=None, help="comma list of level-2 cells (testing)")
    a = p.parse_args()
    if not LEAF_LEVEL <= a.cell_level <= 12:
        sys.exit("--cell-level must be between 7 and 12")
    os.makedirs(a.out, exist_ok=True)
    tops = [int(x) for x in a.tops.split(",")] if a.tops else list(range(192))
    area = 41252.96125 / (12 * 4**a.cell_level)
    print(
        f"{a.per_cell} per level-{a.cell_level} cell ({a.per_cell / area:.0f}/deg^2), "
        f"plus all G<={a.keep_brighter}, faint limit G<={a.faint_limit}; {len(tops)} level-2 cells",
        flush=True,
    )
    t0 = time.time()
    done = read = kept = 0
    with Pool(a.workers) as pool:
        for top, n_read, n_kept, skipped in pool.imap_unordered(process_top, [(t, a) for t in tops]):
            done += 1
            read += n_read
            kept += n_kept
            print(
                f"[{done}/{len(tops)}] cell {top:3d}: "
                + ("already done" if skipped else f"{n_read:>11,} read -> {n_kept:>9,} kept")
                + f"  ({time.time() - t0:.0f}s)",
                flush=True,
            )
    print(f"complete: {read:,} read, {kept:,} kept this run in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
