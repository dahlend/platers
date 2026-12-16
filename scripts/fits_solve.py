#!/usr/bin/env python3
"""Extract sources from a real FITS image and plate-solve it with platers.

This bridges the gap between a raw `.fits` frame and the platers solver, which
ingests a *pre-extracted* star list (JSON `[{"x", "y", "flux"}, ...]`, 0-based
pixels). It also reads the frame's own header WCS, when present, as ground truth
so a solve can be scored automatically.

Pipeline
--------
1. Read the image (first 2-D HDU, e.g. LCO `SCI`) and its header WCS.
2. Detect point sources with photutils `DAOStarFinder` (the default), or read
   an embedded SExtractor `CAT` table (`--extractor cat`).
3. Keep the brightest N (the index is built from the brightest stars).
4. Write the platers star list JSON.
5. With `--solve`, invoke the platers CLI and compare its center / scale /
   rotation to the header WCS.

Examples
--------
    # just extract sources -> frame.stars.json
    python scripts/fits_solve.py frame.fits

    # extract and solve against the all-sky index, scored vs header
    python scripts/fits_solve.py frame.fits --solve \
        --index-dir index

    # batch over a set of frames
    python scripts/fits_solve.py *-e91.fits --solve \
        --index-dir index

Requires: numpy, astropy, and photutils (not needed with `--extractor cat`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales


def first_image_hdu(hdul):
    """The first HDU holding a 2-D image (LCO frames put it in `SCI`)."""
    for hdu in hdul:
        if hdu.data is not None and np.ndim(hdu.data) == 2:
            return hdu
    raise ValueError("no 2-D image HDU found")


def extract_photutils(data, fwhm, threshold_sigma, nstars, edge_margin):
    """Detect point sources with DAOStarFinder; return (N, 3) of x, y, flux.

    Coordinates are 0-based (numpy/array convention), which is exactly what the
    platers solver expects for image pixel coordinates.
    """
    from photutils.detection import DAOStarFinder

    data = np.asarray(data, dtype=float)
    _, median, std = sigma_clipped_stats(data, sigma=3.0)
    # Lower `sharplo` only (default 0.2 -> 0.0): the brightest stars --
    # the ones the index needs -- *saturate* in survey frames, giving flat-topped
    # (low-sharpness) profiles the default cut rejects. Keep `sharphi`/roundness at
    # their defaults so cosmic rays/hot pixels (high-sharpness spikes) stay rejected.
    finder = DAOStarFinder(fwhm=fwhm, threshold=threshold_sigma * std, sharplo=0.0)
    sources = finder(data - median)
    if sources is None or len(sources) == 0:
        return np.empty((0, 3))

    h, w = data.shape
    x = np.asarray(sources["xcentroid"])
    y = np.asarray(sources["ycentroid"])
    flux = np.asarray(sources["flux"])

    # Drop detections hugging the edges (truncated PSFs give biased centroids).
    keep = (
        (x >= edge_margin)
        & (x < w - edge_margin)
        & (y >= edge_margin)
        & (y < h - edge_margin)
        & np.isfinite(flux)
        & (flux > 0)
    )
    x, y, flux = x[keep], y[keep], flux[keep]

    order = np.argsort(flux)[::-1][:nstars]  # brightest first
    return np.column_stack([x[order], y[order], flux[order]])


def extract_cat_extension(hdul, nstars, edge_margin, shape):
    """Read an embedded SExtractor/SEP `CAT` table (LCO BANZAI frames have one).

    SExtractor pixel coordinates are 1-based (FITS convention) -> subtract 1.
    """
    cat = None
    for hdu in hdul:
        if hdu.name.upper() == "CAT" and hdu.data is not None:
            cat = hdu.data
            break
    if cat is None:
        raise ValueError("no CAT extension in this file")

    cols = {c.upper(): c for c in cat.columns.names}

    def pick(*names):
        for n in names:
            if n in cols:
                return np.asarray(cat[cols[n]], dtype=float)
        raise KeyError(f"CAT missing any of {names}; has {list(cols)}")

    x = pick("X", "XWIN_IMAGE", "X_IMAGE") - 1.0
    y = pick("Y", "YWIN_IMAGE", "Y_IMAGE") - 1.0
    flux = pick("FLUX", "FLUX_AUTO", "FLUX_BEST", "PEAK")

    h, w = shape
    keep = (
        (x >= edge_margin)
        & (x < w - edge_margin)
        & (y >= edge_margin)
        & (y < h - edge_margin)
        & np.isfinite(flux)
        & (flux > 0)
    )
    x, y, flux = x[keep], y[keep], flux[keep]
    order = np.argsort(flux)[::-1][:nstars]
    return np.column_stack([x[order], y[order], flux[order]])


def header_truth(header, width, height):
    """Ground-truth (center RA/Dec, pixel scale arcsec/px, rotation deg) from the
    header WCS, or None if the frame has no celestial WCS."""
    try:
        wcs = WCS(header)
        if not wcs.has_celestial:
            return None
        wcs = wcs.celestial
        # FITS-standard geometric center (0-based): pixel centers sit at
        # integers in the 1-based convention, so the array spans [0.5, N+0.5]
        # and the true center is (N-1)/2 here -- matching platers' own
        # reference_pixel, which is anchored at the same point.
        center = wcs.pixel_to_world((width - 1) / 2.0, (height - 1) / 2.0)
        scale = float(np.mean(proj_plane_pixel_scales(wcs)) * 3600.0)
        cd = wcs.pixel_scale_matrix
        rotation = float(np.degrees(np.arctan2(cd[1, 0], cd[1, 1])))
        return {
            "ra": float(center.ra.deg),
            "dec": float(center.dec.deg),
            "scale": scale,
            "rotation": rotation,
        }
    except Exception as e:  # noqa: BLE001 - header WCS is best-effort
        print(f"  (no usable header WCS: {e})")
        return None


def pointing_from_header(header):
    """The telescope's *commanded* pointing (sexagesimal RA/DEC-type keywords),
    independent of the solved CRVAL -- the realistic "I roughly know where I pointed"
    hint. Handles the common keyword spellings (RA/DEC, OBJRA/OBJDEC, TELRA/TELDEC).
    Returns (ra_deg, dec_deg) or None."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    for ra_key, dec_key in [("RA", "DEC"), ("OBJRA", "OBJDEC"), ("TELRA", "TELDEC")]:
        if ra_key in header and dec_key in header:
            try:
                c = SkyCoord(
                    str(header[ra_key]), str(header[dec_key]), unit=(u.hourangle, u.deg)
                )
                return float(c.ra.deg), float(c.dec.deg)
            except Exception:  # noqa: BLE001
                continue
    return None


def angular_sep_arcsec(ra1, dec1, ra2, dec2):
    """Great-circle separation in arcseconds."""
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    cos = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))) * 3600.0)


def epoch_from_header(header):
    """Observation epoch as a decimal Julian year, from OBSMJD / MJD-OBS /
    DATE-OBS -- or None. Lets the solver propagate catalog proper motions to
    the frame's date."""
    mjd = None
    for key in ("OBSMJD", "MJD-OBS", "MJDMID"):
        if key in header:
            try:
                mjd = float(header[key])
                break
            except (TypeError, ValueError):
                continue
    if mjd is None and "DATE-OBS" in header:
        try:
            from astropy.time import Time

            mjd = Time(header["DATE-OBS"]).mjd
        except Exception:  # noqa: BLE001
            return None
    if mjd is None:
        return None
    return 2000.0 + (mjd - 51544.5) / 365.25


def run_platers(args, stars_json, width, height, scale, pointing, truth, epoch=None):
    """Invoke the platers CLI and compare to the header WCS. `pointing` is the
    (ra, dec) hint or None (position-blind). Returns the parsed solution, or None."""
    out_path = stars_json.with_suffix(".solution.json")
    # Numeric options are passed as `--key=value` so a negative declination
    # isn't mis-parsed as a flag by the CLI.
    cmd = args.platers_cmd.split() + [
        "solve",
        "--input",
        str(stars_json),
        "--index-dir",
        str(args.index_dir),
        f"--width={width}",
        f"--height={height}",
        f"--scale-uncertainty={args.scale_uncertainty}",
        "--output",
        str(out_path),
    ]
    if scale is not None:
        cmd += [f"--scale={scale:.4f}"]
    if pointing is not None:
        cmd += [
            f"--ra={pointing[0]:.5f}",
            f"--dec={pointing[1]:.5f}",
            f"--radius={args.radius}",
        ]
    if epoch is not None:
        cmd += [f"--epoch={epoch:.3f}"]

    print(f"  $ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(args.repo_root), capture_output=True, text=True)
    if proc.returncode != 0 or not out_path.exists():
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
        print("  platers did not solve:")
        for line in tail:
            print(f"     {line}")
        return None

    sol = json.loads(out_path.read_text())
    wcs = sol["wcs"]
    ra, dec = wcs["center"]["ra"], wcs["center"]["dec"]
    print(
        f"  solved: RA={ra:.5f} deg  Dec={dec:.5f} deg  "
        f"matches={sol['verification']['num_matches']}  "
        f"log_odds={sol['verification']['log_odds']:.1f}"
    )
    if truth is not None:
        err = angular_sep_arcsec(ra, dec, truth["ra"], truth["dec"])
        verdict = "PASS" if err < 30.0 else "OFF"
        print(
            f'  vs header: center error = {err:.2f}"  [{verdict}]  '
            f"(true RA={truth['ra']:.5f} deg Dec={truth['dec']:.5f} deg)"
        )
    return sol


def process(path: Path, args) -> bool:
    print(f"\n=== {path.name} ===")
    with fits.open(path) as hdul:
        img = first_image_hdu(hdul)
        data = img.data
        height, width = data.shape
        header = img.header
        truth = header_truth(header, width, height)
        pointing = None if args.blind else pointing_from_header(header)
        epoch = epoch_from_header(header)

        if args.extractor == "cat":
            sources = extract_cat_extension(
                hdul, args.nstars, args.edge_margin, data.shape
            )
            method = "embedded CAT table"
        else:
            sources = extract_photutils(
                data, args.fwhm, args.threshold, args.nstars, args.edge_margin
            )
            method = "photutils DAOStarFinder"

    print(f"  {width}x{height} px; extracted {len(sources)} sources ({method})")
    if truth is not None:
        print(
            f"  header WCS: RA={truth['ra']:.5f} deg Dec={truth['dec']:.5f} deg "
            f'scale={truth["scale"]:.3f}"/px rot={truth["rotation"]:.2f} deg'
        )
    if len(sources) < 8:
        print("  too few sources to solve")
        return False

    stars = [{"x": float(x), "y": float(y), "flux": float(f)} for x, y, f in sources]
    out_json = path.with_suffix(".stars.json")
    out_json.write_text(json.dumps(stars))
    print(f"  wrote {out_json.name}")

    if not args.solve:
        scale = truth["scale"] if truth else "<unknown>"
        print(
            f"  to solve: platers-cli solve --input {out_json.name} "
            f"--index-dir {args.index_dir} --width {width} --height {height} "
            f"--scale {scale}"
        )
        return True

    scale = truth["scale"] if (truth and not args.no_scale_hint) else args.scale
    if pointing is not None:
        print(
            f"  pointing hint (commanded): RA={pointing[0]:.5f} deg Dec={pointing[1]:.5f} deg"
        )
    sol = run_platers(args, out_json, width, height, scale, pointing, truth, epoch=epoch)
    return sol is not None


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("fits", nargs="+", type=Path, help="FITS image(s)")
    p.add_argument(
        "--solve", action="store_true", help="run the platers CLI on each frame"
    )
    p.add_argument(
        "--index-dir",
        type=Path,
        default=Path("index"),
        help="directory of .qidx indices (default: index)",
    )
    p.add_argument(
        "--nstars", type=int, default=150, help="keep the brightest N sources"
    )
    p.add_argument(
        "--fwhm", type=float, default=4.0, help="DAOStarFinder FWHM in pixels"
    )
    p.add_argument(
        "--threshold", type=float, default=5.0, help="detection threshold in sigma"
    )
    p.add_argument(
        "--edge-margin",
        type=float,
        default=16.0,
        help="drop sources within N px of an edge",
    )
    p.add_argument(
        "--extractor",
        choices=["photutils", "cat"],
        default="photutils",
        help="source extractor (default: photutils DAOStarFinder)",
    )
    p.add_argument(
        "--blind",
        action="store_true",
        help="don't pass a position hint (default: hint with the header's "
        "commanded RA/Dec)",
    )
    p.add_argument(
        "--no-scale-hint",
        action="store_true",
        help="don't pass a scale hint (default: use the header pixel scale)",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=None,
        help="pixel scale arcsec/px to hint when there's no header WCS",
    )
    p.add_argument("--scale-uncertainty", type=float, default=0.1)
    p.add_argument(
        "--radius", type=float, default=1.0, help="position-hint radius in degrees"
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="process N frames in parallel (extraction dominates; 4-6 is a good "
        "choice on a modern desktop)",
    )
    p.add_argument(
        "--platers-cmd",
        default=None,
        help="how to invoke the platers CLI (default: the prebuilt "
        "target/release/platers-cli if present, else `cargo run`)",
    )
    p.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repo root to run the CLI from",
    )
    args = p.parse_args()

    # Prefer the prebuilt binary -- `cargo run` re-checks the build on every frame,
    # which dominates wall time across a batch. Run `cargo build --release -p
    # platers-cli` once first.
    if args.platers_cmd is None:
        binary = args.repo_root / "target" / "release" / "platers-cli"
        args.platers_cmd = (
            str(binary)
            if binary.exists()
            else "cargo run -q --release -p platers-cli --"
        )

    if args.jobs > 1:
        # Frames are independent; extraction dominates wall time, so a small
        # process pool gives a near-linear speedup. Keep the solver's internal
        # rayon pool from oversubscribing alongside N parallel extractions.
        import os

        os.environ.setdefault(
            "RAYON_NUM_THREADS", str(max(2, (os.cpu_count() or 8) // args.jobs))
        )
        from multiprocessing import get_context

        with get_context("spawn").Pool(args.jobs) as pool:
            results = []
            for ok, text in pool.imap(_process_one, [(f, args) for f in args.fits]):
                sys.stdout.write(text)
                results.append(ok)
    else:
        # One unreadable frame must not kill a batch: count it as unsolved and go on.
        results = [_print_and_return(*_process_one((f, args))) for f in args.fits]
    if args.solve:
        ok = sum(results)
        print(f"\n=== {ok}/{len(results)} solved ===")
        sys.exit(0 if ok == len(results) else 1)


def _process_one(payload):
    """Process one frame, capturing its output (for ordered parallel logs).
    One unreadable frame must not kill a batch: errors count as unsolved."""
    import contextlib
    import io

    f, args = payload
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            ok = process(f, args)
        except Exception as e:  # noqa: BLE001 - per-frame isolation
            print(f"\n=== {f.name} ===\n  ERROR: {e}")
            ok = False
    return ok, buf.getvalue()


def _print_and_return(ok, text):
    sys.stdout.write(text)
    return ok


if __name__ == "__main__":
    main()
