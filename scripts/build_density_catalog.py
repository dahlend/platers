#!/usr/bin/env python3
"""Assemble the density-targeted reference catalog: Gaia DR3 + Tycho-2 bright fill.

Takes the per-cell Gaia selection written by `select_gaia_density.py` and adds
the Tycho-2 stars that Gaia does not contain (the saturated bright end and a
few bright-star gaps). Gaia is preferred on any duplicate.

Tycho-2 positions are at epoch J2000 and Gaia's at 2016.0, so a fast-moving
star sits arcseconds apart in the two catalogs. Matching without correcting for
that keeps the Tycho-2 copy of every high-proper-motion star as a false "Gaia
is missing this" fill. Here each Gaia star is first moved back to the Tycho-2
epoch along its proper motion. A Tycho-2 star is then dropped as a duplicate
when a Gaia star lies

  * within --match-radius (2") and is not far fainter (G <= Tycho mag + 3), or
  * within --wide-radius (5") with nearly the same brightness (|G - mag| <= 1):
    the same star with a poor faint-end Tycho-2 position, or half of a blend.

The magnitude gates matter for a deep catalog: an unrelated faint Gaia star
close to a bright Tycho-2 star must not delete it.

`--per-cell N` thins the Gaia selection to the N brightest stars per cell before
the merge (plus everything brighter than --keep-brighter), with the same
ordering as `select_gaia_density.py`. Thinning a deeper selection this way
gives exactly what selecting at N would have, without re-reading Gaia.

Output columns match `platers_core::load_catalog_parquet`: ra, dec, mag, id,
pmra, pmdec. Gaia rows carry their source_id; Tycho-2 rows keep their packed
TYC id and have null proper motion (positions stay at epoch J2000).

Usage: python scripts/build_density_catalog.py \
    --gaia-parts gaia_parts --tycho2 tycho2.parquet --out catalog.parquet
"""

from __future__ import annotations

import argparse
import glob
import os

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

GAIA_EPOCH = 2016.0


def radec_to_vec(ra, dec):
    r = np.radians(ra)
    d = np.radians(dec)
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


def chord(arcsec):
    return 2.0 * np.sin(np.radians(arcsec / 3600.0) / 2.0)


def thin(gaia, per_cell, cell_level, keep_brighter):
    """Keep the `per_cell` brightest stars per nested HEALPix cell (ties broken
    by source_id), plus every star brighter than `keep_brighter`."""
    mag = gaia["mag"].to_numpy()
    cell = hp.ang2pix(
        2**cell_level, gaia["ra"].to_numpy(), gaia["dec"].to_numpy(), nest=True, lonlat=True
    )
    order = np.lexsort((gaia["id"].to_numpy(), mag, cell))
    cell_s = cell[order]
    first = np.flatnonzero(np.r_[True, cell_s[1:] != cell_s[:-1]])
    counts = np.diff(np.r_[first, len(cell_s)])
    rank = np.empty(len(mag), dtype=np.int64)
    rank[order] = np.arange(len(cell_s)) - np.repeat(first, counts)
    keep = (rank < per_cell) | (mag <= keep_brighter)
    return gaia.filter(pa.array(keep))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gaia-parts", required=True, help="dir of part_*.parquet")
    p.add_argument("--tycho2", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tycho-epoch", type=float, default=2000.0)
    p.add_argument("--match-radius", type=float, default=2.0, help="arcsec")
    p.add_argument("--match-fainter", type=float, default=3.0, help="mag gate at match-radius")
    p.add_argument("--wide-radius", type=float, default=5.0, help="arcsec")
    p.add_argument("--wide-dmag", type=float, default=1.0, help="mag gate at wide-radius")
    p.add_argument("--per-cell", type=int, default=None, help="thin Gaia to N per cell first")
    p.add_argument("--cell-level", type=int, default=10)
    p.add_argument("--keep-brighter", type=float, default=13.5)
    args = p.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; refusing to overwrite")

    parts = sorted(glob.glob(os.path.join(args.gaia_parts, "part_*.parquet")))
    if not parts:
        raise SystemExit(f"no Gaia parts in {args.gaia_parts}")
    gaia = pa.concat_tables([pq.read_table(f) for f in parts]).combine_chunks()
    if args.per_cell is not None:
        n_in = gaia.num_rows
        gaia = thin(gaia, args.per_cell, args.cell_level, args.keep_brighter).combine_chunks()
        print(
            f"thinned to {args.per_cell} per level-{args.cell_level} cell "
            f"(+ all G<={args.keep_brighter}): {n_in:,} -> {gaia.num_rows:,}"
        )
    gra = gaia["ra"].to_numpy()
    gdec = gaia["dec"].to_numpy()
    gmag = gaia["mag"].to_numpy()
    gid = gaia["id"].to_numpy()
    print(f"Gaia: {len(gra):,} stars from {len(parts)} parts (G {gmag.min():.2f}-{gmag.max():.2f})")
    if len(np.unique(gid)) != len(gid):
        raise SystemExit("duplicate Gaia source_ids in the selection")

    ty = pq.read_table(args.tycho2)
    tra, tdec, tmag = (ty[c].to_numpy() for c in ("ra", "dec", "mag"))
    # A Tycho-2 row may have no id; -1 never equals a Gaia source_id.
    tid = ty["id"].fill_null(-1).to_numpy()
    print(f"Tycho-2: {len(tra):,} stars (mag {tmag.min():.2f}-{tmag.max():.2f})")

    # Gaia stars bright enough to be any Tycho-2 star's counterpart, moved back
    # to the Tycho-2 epoch. Stars without a proper motion stay where they are.
    cand = np.flatnonzero(gmag <= tmag.max() + args.match_fainter)
    dt = args.tycho_epoch - GAIA_EPOCH
    pmra = np.nan_to_num(gaia["pmra"].to_numpy(zero_copy_only=False)[cand].astype(np.float64))
    pmdec = np.nan_to_num(gaia["pmdec"].to_numpy(zero_copy_only=False)[cand].astype(np.float64))
    cdec = gdec[cand] + pmdec * dt / 3.6e6
    cra = gra[cand] + pmra * dt / 3.6e6 / np.cos(np.radians(gdec[cand]))
    cmag = gmag[cand]
    print(f"Gaia counterpart candidates (G <= {tmag.max() + args.match_fainter:.1f}): {len(cand):,}")

    # For every candidate, its nearest Tycho-2 stars within the wide radius.
    tree = cKDTree(radec_to_vec(tra, tdec))
    dist, idx = tree.query(
        radec_to_vec(cra, cdec), k=2, distance_upper_bound=chord(args.wide_radius), workers=-1
    )
    matched = np.zeros(len(tra), dtype=bool)
    n_tight = n_wide = 0
    for k in range(2):
        ok = np.isfinite(dist[:, k])
        ti = idx[ok, k]
        d = dist[ok, k]
        dm = cmag[ok] - tmag[ti]
        tight = (d <= chord(args.match_radius)) & (dm <= args.match_fainter)
        wide = (np.abs(dm) <= args.wide_dmag) & ~tight
        matched[ti[tight | wide]] = True
        n_tight += int(tight.sum())
        n_wide += int(wide.sum())
    keep = ~matched
    print(
        f"Tycho-2 kept (no Gaia counterpart): {int(keep.sum()):,} of {len(tra):,} "
        f"[{n_tight:,} pairs within {args.match_radius}\", {n_wide:,} more within {args.wide_radius}\"]"
    )
    hist = np.histogram(tmag[keep], bins=[-5, 3, 6, 8, 10, 11, 12, 99])[0]
    print("  kept by mag  <3:%d  3-6:%d  6-8:%d  8-10:%d  10-11:%d  11-12:%d  >12:%d" % tuple(hist))

    clash = np.isin(tid[keep], gid)
    if clash.any():
        raise SystemExit(f"{int(clash.sum())} Tycho-2 ids collide with Gaia source_ids")

    n_t = int(keep.sum())
    fill = pa.table(
        {
            "ra": pa.array(tra[keep], type=pa.float64()),
            "dec": pa.array(tdec[keep], type=pa.float64()),
            "mag": pa.array(tmag[keep], type=pa.float64()),
            "id": pa.array(tid[keep], type=pa.int64(), mask=tid[keep] < 0),
            "pmra": pa.nulls(n_t, type=pa.float32()),
            "pmdec": pa.nulls(n_t, type=pa.float32()),
        }
    )
    out = pa.concat_tables([gaia.cast(fill.schema), fill])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pq.write_table(out, args.out + ".tmp", compression="snappy", row_group_size=1 << 20)
    os.replace(args.out + ".tmp", args.out)
    print(
        f"catalog: {out.num_rows:,} stars ({len(gra):,} Gaia + {n_t:,} Tycho-2) -> {args.out} "
        f"({os.path.getsize(args.out) / 1e9:.2f} GB)"
    )


if __name__ == "__main__":
    main()
