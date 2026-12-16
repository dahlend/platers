<p align="center">
  <img src="assets/logo.svg" alt="Platers logo" width="130">
</p>

# Platers

Platers figures out where in the sky an image was pointed by matching its stars against
a reference catalog. The technical term for this is Plate Solving.

Platers is a Rust library and toolset that identifies star asterisms with geometric
hashing and is built to solve **many images quickly**.

Platers produces a World Coordinate System (WCS) accurate to sub-arcsecond. Squeezing out state-of-the-art
astrometry takes a further refinement pass against a more complete stellar catalog with parallax effects included,
this is outside Platers' scope.

Its important to note that Platers does **not** operate on raw images, pixel coordinates
of stars must be provided as inputs.

## Typical Performance

This tool is designed to be fast, if you have a position hint most WCS solutions are
found in less than 0.25 seconds. Blind searches typically take less than 1 seconds.

Note that we also include proper motion, so if a date of observation is available that
can improve astrometry by a few fractions of an arcsecond.

The default catalog settings are designed for typical ground telescopes, with fields
from about 10 arcminutes to a few degrees across. The catalog builder will happily
function on other scales; fields much narrower than that need a custom stellar catalog
with more stars per unit of sky. See below for more details.

## The dataset

The full dataset is large (multi-GB) and rebuildable. A prebuilt 
catalog.parquet file is available in the initial release assets on github.:

- **the reference catalog** (`catalog.parquet`) - Gaia DR3 selected by
  **density** rather than a flat magnitude cut: the 4 brightest stars in every
  3.4' `HEALPix` cell plus everything to G <= 13.5, with Tycho-2 for the bright
  stars Gaia misses. ~51M stars, ~2 GB. Used to build the index and for
  refinement and distortion (SIP) fitting.

A catalog is just a Parquet table of `ra, dec, mag` in degrees (plus an `id`).

Everything else must be rebuilt from scratch:

- **the all-sky quad index** (`.qidx`) - nine files, one per quad size. Each
  keeps the same number of the brightest stars per quad-sized patch of sky
  (`--stars-per-disk`, default 5), so the files for small fields reach deeper
  than those for wide fields, and small fields still get enough stars.
  `--target-density` or `--stars-per-cell` set one flat density instead.


## How it works

A solve takes a list of detected source pixel positions (plus brightnesses) and
recovers the WCS - where on the sky the image was taken, at what scale and rotation.

1. **Uniformize** the detected stars on a grid sized to the index's `HEALPix`
   cells (brightest-per-cell), so density is even regardless of how crowded the
   field is.
2. **Build quads** -- 4-star asterisms -- and hash each into a 4-D geometric code that
   is invariant to translation, scale, and rotation (and matched in both parities).
3. **Match** image-quad codes against the catalog index via a KD-tree range query.
4. **Verify** each candidate pose with a distance-weighted Bayesian test
   (log-odds), so a real match is distinguished from chance alignments.
5. **Refine** the winning pose with a least-squares TAN fit against the catalog
   stars around the solved center.

## Workspace layout

| crate | purpose |
|---|---|
| `platers-core` | core library -- quad hashing, KD-tree matching, verification, refinement, the mmap'd `.qidx` index format, and the index builder (`build` module) |
| `platers-cli` | command-line tool -- solving (`solve`, `info`) and index building (`build-catalog`, `build-index`) |
| `platers-server` | web service -- submit pixel detections over HTTP, get a WCS back |
| `platers-tests` | integration tests and benchmarks |

## Quickstart

Platers solves against two files: the reference catalog (`catalog.parquet`) and
the quad index (`index/`). Download `catalog.parquet` from the
[release assets](https://github.com/ddahlen/platers/releases) and build the index
from it once -- see [Building the indices](#building-the-indices).

Platers works on a **pre-extracted** star list (it does *not* detect stars), so
hand it your detections as a JSON array of 0-based pixel positions and
brightnesses (`stars.json`):

```json
[
  {"x": 512.5, "y": 512.5, "flux": 1000.0},
  {"x": 312.8, "y": 215.6, "flux": 850.0}
]
```

With `catalog.parquet` and `index/` on disk, one command solves the frame -- pass
the image dimensions and pixel scale (arcsec/pixel):

```bash
cargo run --release -p platers-cli -- solve \
    --input stars.json --index-dir index \
    --width 2048 --height 4096 --scale 1.0 \
    --ra 214.6 --dec -1.7 --radius 3.0 \
    --output solution.json
```

`solution.json` holds the fitted WCS (sky center, scale, rotation) and the number
of catalog stars matched. The `--ra`/`--dec`/`--radius` position hint is optional
but cuts the solve to a fraction of a second; drop it for a blind search.

## Building the indices

### Index

The index is built from `catalog.parquet` in one step. On a 14-core machine
the build takes about two minutes and peaks at about 10 GB of memory; the
finished index is ~8 GB. Always build with `--release`.

```bash
# 1. Build the quad index: one all-sky file per scale tier
cargo run --release -p platers-cli -- build-index \
    --catalog catalog.parquet --output index \
    --min-scale-arcmin 3.0 --max-scale-deg 1.0

# 2. Sanity-check the result (per-tier quad sizes, quad/star counts)
cargo run --release -p platers-cli -- info --index-dir index
```

This writes nine scale tiers, with quads from 3' to 68' across; a solve tries
first the tiers whose largest quad spans 30-60% of the field's short side. To
build only the tiers one instrument needs, pass its field width with
`--fov-arcmin` (repeatable).

### Catalog

Rebuilding `catalog.parquet` itself is only needed for a different density or
source catalog. It needs `pip install numpy scipy pyarrow healpy` and a local
copy of the whole Gaia DR3 `gaia_source` table. There is no script for getting
that copy; this is how to make one in the layout the scripts read:

1. **Download.** ESA publishes the table as 3,386 gzipped ECSV files, about
   750 GB in all, at <https://cdn.gea.esac.esa.int/Gaia/gdr3/gaia_source/>.
   The files are named `GaiaSource_<first>-<last>.csv.gz` and `_MD5SUM.txt` in
   the same directory lists every name with its checksum, so the list of URLs
   comes from that file. Any downloader that can resume will do, for example
   `wget --continue --input-file=urls.txt`; check each file against its MD5.
2. **Read six columns.** Each file starts with about 1,000 `#` comment lines,
   then a header row, then comma-separated rows with missing values written
   as `null`. Only `source_id`, `ra`, `dec`, `pmra`, `pmdec` and
   `phot_g_mean_mag` are used. Positions are ICRS at epoch 2016.0.
3. **Split by position.** Write the rows as one parquet file per level-7
   nested HEALPix cell, at `<root>/<level2>/<level4>/<level7>/gaia.parquet`,
   with `dec` renamed to `decl`. The level-7 cell is the one containing
   `(ra, dec)`, as `healpy.ang2pix(128, ra, dec, nest=True, lonlat=True)`
   gives it, and the directory names are that cell's index and those of its
   level-2 and level-4 parents (`level7 >> 10` and `level7 >> 6`). The numbers
   in the download's file names are level-8 cells taken from `source_id`,
   which is not always the cell the star's position falls in, so a cell's rows
   can come from more than one downloaded file.

The downloaded files can be deleted once the split is written.

```bash
# 0. One-time: convert a Tycho-2 export (VizieR I/259, delimited w/ header)
#    into the bright-star fill catalog
cargo run --release -p platers-cli -- build-catalog \
    --source tycho2 --input tycho2.tsv --max-mag 12.0 \
    --output tycho2.parquet

# 1. Select Gaia DR3 by density: the brightest stars in every 3.4' HEALPix
#    cell, so sparse high-latitude sky is as well covered as the plane
#    (resumable)
python scripts/select_gaia_density.py --root gaia_healpix7 --out gaia_parts

# 2. Merge Gaia + Tycho-2 bright fill into the reference catalog (Gaia wins
#    any duplicate; Tycho-2 fills the saturated bright end)
python scripts/build_density_catalog.py \
    --gaia-parts gaia_parts --tycho2 tycho2.parquet --out catalog.parquet
```

## Solving CLI

[Quickstart](#quickstart) shows the basic solve; this section is the full set of
options. Run your own source detection (`photutils`, `SExtractor`, ...)
first -- Platers does not detect stars.

```bash
cargo run --release -p platers-cli -- solve \
    --input stars.json --index-dir index \
    --width 2048 --height 4096 \
    --scale 1.0 --scale-uncertainty 0.1 \
    --ra 214.6 --dec -1.7 --radius 3.0 \
    --output solution.json --verbose
```

Scale and position hints are optional but make solving much faster; with none, the
solver falls back to a (slower) blind search. By default the final fit refines
against the index's own (uniformized) stars; `--catalog catalog.parquet`
instead refines against the dense catalog around the solved center -- more matched
stars and lower residuals, the same as the server. `--sip-order N` (2-5, off by
default) additionally fits SIP distortion polynomials of order `N` to the final
solution -- for optics with real field distortion; the default solution is a pure
linear TAN WCS. `--epoch YEAR` (e.g. `--epoch 2021.4`, off by default) propagates
catalog proper motions from the catalog epoch (2016.0) to the observation date
before refinement -- worth ~0.1" for frames taken years from the epoch (needs
`--catalog` pointed at a catalog with the `pmra`/`pmdec` columns, since the index's
own stars carry no proper motions). `--output` writes the result as JSON -- the
fitted WCS plus the verification (matched-star count and log-odds) and solve counts.
`--max-quads` / `--max-hypotheses` cap the search (defaults 300000 / 200000).
`--verbose` streams the quad/hypothesis counts and log-odds as it runs, and
`platers-cli info --index-dir index` summarizes an index (quad sizes, the
field sizes each file serves, quad/star counts).

To use the library directly, see `platers-core/examples/`
(`cargo run --release -p platers-core --example solve_from_json`).

To go straight from a raw FITS frame, `scripts/fits_solve.py` extracts sources
with `photutils` and solves against your index, scoring the result against the
frame's header WCS when present. It additionally needs
`pip install numpy astropy photutils` (or pass `--extractor cat` to read sources
from an embedded SExtractor table instead of detecting them):

```bash
python scripts/fits_solve.py frame.fits.gz --index-dir index --solve --radius 3.0
```

## Running the server

For repeated solving, run the service instead of the CLI: it loads the index and
catalog once, keeps them resident (no per-request reload), and answers over HTTP.

```bash
cargo run --release -p platers-server
```

By default it serves on `127.0.0.1:8080` and pre-faults the index into RAM before
accepting requests; point it at your index and catalog with `--index-dir` and
`--catalog`. Flags:

```bash
cargo run --release -p platers-server -- \
    --index-dir index --catalog catalog.parquet \
    --bind 0.0.0.0:8080 \
    --max-concurrency 8 \      # simultaneous solves (default: CPU cores)
    --max-queued 32 \          # extra solves allowed to queue before 503 (default: 4x concurrency)
    --solve-timeout-ms 10000 \ # per-solve wall-clock deadline -> 504 (default: 30000)
    --failure-log failures.jsonl \  # append unsolved frames for offline replay
    --cors-origin '*' \        # allow browser cross-origin calls (repeatable; omit to disable)
    --no-prefault              # skip the startup pre-fault (faster boot, colder first requests)
```

Endpoints:
- `POST /solve` -- body `{ "stars": [{"x","y","flux"}, ...], "width", "height",
  "scale", "scale_uncertainty"?, "ra"?, "dec"?, "radius"?, "sip_order"?, "epoch"? }`.
  `scale` (arcsec/pixel) is required; position is optional; `sip_order` (2-5) opts
  into a SIP distortion fit (default: linear WCS); `epoch` (a Julian year, e.g.
  `2021.4`) propagates catalog proper motions to the observation date. Returns the
  WCS solution, or `{"solved": false, ...}` if it could not solve. Under load it
  sheds with `503` (`Retry-After`).
- `GET /healthz` -- readiness (ready once the dataset is loaded).
- `GET /info` -- per-scale index stats and catalog size.
- `GET /metrics` -- Prometheus counters (outcomes, solve durations).

```bash
curl -s http://127.0.0.1:8080/solve -H 'Content-Type: application/json' \
    -d '{"stars":[{"x":512.5,"y":512.5,"flux":1000}, ...],
         "width":2048,"height":2048,"scale":1.0,"ra":214.6,"dec":-1.7,"radius":3.0}'
```

## Querying from Python

Failing to solve is not an HTTP error -- check the `solved` field on a 200.
Under load the server sheds with 503 (`Retry-After`); a solve past the
deadline is a 504. Needs at least 8 stars; only the brightest 500 are used.

```python
import requests

r = requests.post(
    "http://127.0.0.1:8080/solve",
    json={
        "stars": [
            {"x": x, "y": y, "flux": f} for x, y, f in detections
        ],  # 0-based pixels
        "width": 2048,
        "height": 2048,
        "scale": 1.0,  # arcsec/pixel, required
        "ra": 214.6,
        "dec": -1.7,
        "radius": 3.0,  # optional position hint
    },
    timeout=60,
)
sol = r.json()
if sol["solved"]:
    w = sol["wcs"]  # center.{ra,dec}, reference_pixel.{x,y}, cd1_1..cd2_2 (deg/px)
    print(
        w["center"], sol["verification"]["num_matches"], sol["verification"]["log_odds"]
    )
```

The `wcs` object maps directly onto a FITS TAN WCS (astropy: `crval` =
`center`, `cd` = the CD matrix, `crpix` = `reference_pixel` **+ 1** -- platers
is 0-based, FITS is 1-based).

## Notable details

- **Density-targeted, per-tier index.** Each scale tier carries a uniform sky
  density; fine (small-FOV) tiers reach deeper than wide-field tiers, so small fields
  stay solvable without bloating the index.
- **Both-parity matching.** The geometric hash is not reflection-invariant, so each
  image quad is searched in both handednesses (image flips/negative-parity CDs).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Unless you explicitly state
otherwise, any contribution intentionally submitted for inclusion in this work
by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.
