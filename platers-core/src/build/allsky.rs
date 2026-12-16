//! Multi-scale, all-sky index building (astrometry.net style).
//!
//! For each scale tier this builder writes one `.qidx` file covering the whole
//! sky:
//!
//! 1. **Uniformizes** density -- keeps only the brightest `stars_per_cell` per
//!    fine `HEALPix` cell. The per-cell count is set per scale tier (see
//!    [`IndexConfig::stars_per_disk`]), so a tier holds the same number of stars
//!    per field it serves whatever its scale. This is also the star set
//!    verification matches against.
//! 2. Splits the sky into `HEALPix` **tiles**, purely as units of work: each
//!    tile's quads are built from its stars **plus a margin** of neighboring
//!    stars, and a quad belongs to the tile holding its centroid. Quads that
//!    straddle a tile edge are therefore built, exactly once. Tiles are built
//!    in parallel and never written out. The cap on how many quads a star may
//!    join ([`IndexConfig::max_star_reuse`]) is counted per tile, so a star
//!    near a tile edge can exceed it; with the cap off, the result is exactly
//!    one build over the whole sky.
//! 3. Writes the tier's stars and quads as one file in the mmap'd, pre-sorted
//!    `.qidx` format ([`crate::flatindex`]): the trees are balanced at build
//!    time, so a solve opens the file by mmap alone.
//!
//! Files are named `allsky_q{dmin}-{dmax}_n{scale}.qidx` (quad-diameter band in
//! degrees x600, then the tier number).

use std::path::{Path, PathBuf};

use crate::flatindex::{write_packed, Meta, QuadRec};
use crate::healpix;
use crate::index::band_is_primary_for_width;
use crate::types::{SkyCoord, Star};
use crate::{Error, PlatersResult};
use rayon::prelude::*;

use super::builder::{IndexBuilder, IndexConfig};

const SQRT_2: f64 = std::f64::consts::SQRT_2;

/// Width of the star margin around a tile, in units of the tier's largest quad.
/// A quad's stars lie within 0.75 of a quad diameter of its centroid, and each
/// needs every neighbor within one more diameter to pick the same brightest
/// neighbors a whole-sky build would; 2 covers both.
const MARGIN_QUAD_DIAMETERS: f64 = 2.0;

/// Tiling depth for a scale whose fields are ~`target_fov_deg` across: tiles
/// a few fields wide, which keeps the star margin small next to the tile while
/// leaving enough tiles to build in parallel.
#[allow(clippy::cast_sign_loss, reason = "clamped to [2, 4]")]
fn tile_depth_for_fov(target_fov_deg: f64) -> u8 {
    let ideal_depth = (58.6323 / (6.0 * target_fov_deg.max(1e-3))).log2().round();
    // in [2, 4]
    ideal_depth.clamp(2.0, 4.0) as u8
}

/// `HEALPix` cell containing a sky position, at the given depth.
fn tile_of(depth: u8, p: SkyCoord) -> u64 {
    healpix::ang_to_nested(1 << depth, p.ra.to_radians(), p.dec.to_radians())
}

/// Finest grid [`tiles_touching_disk`] searches.
const DISK_SEARCH_MAX_DEPTH: u8 = 20;

/// Every tile (at `tile_depth`) that a disk of `radius` radians around
/// `(lon, lat)` can touch, sorted. May include a few tiles the disk only comes
/// close to, never fewer than it touches.
///
/// The `HEALPix` disk query returns the pixels whose *centers* are in the disk.
/// To get the tiles the disk *overlaps*, the query is run on a finer grid with
/// the radius widened by that grid's largest center-to-corner distance: any
/// point of the disk lies in a fine pixel whose center is then inside the
/// widened disk. The fine pixels are mapped to the tiles that contain them.
/// The grid is fine enough that the widening is at most the radius itself.
fn tiles_touching_disk(tile_depth: u8, lon: f64, lat: f64, radius: f64) -> Vec<u64> {
    let mut depth = tile_depth;
    while depth < DISK_SEARCH_MAX_DEPTH && healpix::max_pixel_radius(1 << depth) > radius {
        depth += 1;
    }
    let nside = 1_u32 << depth;
    let shift = 2 * u32::from(depth - tile_depth);
    let mut tiles: Vec<u64> =
        healpix::query_disk_nested(nside, lon, lat, radius + healpix::max_pixel_radius(nside))
            .into_iter()
            .map(|pixel| pixel >> shift)
            .collect();
    tiles.sort_unstable();
    tiles.dedup();
    tiles
}

/// One scale tier of the index ladder: quads with diameters in
/// `[min_diameter_deg, max_diameter_deg]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tier {
    /// Position in the ladder (the `n{number}` of the filename).
    pub number: u32,
    /// Smallest quad diameter, degrees.
    pub min_diameter_deg: f64,
    /// Largest quad diameter, degrees.
    pub max_diameter_deg: f64,
}

/// The ladder of scale tiers: quad diameters step by sqrt(2) from
/// `min_quad_diameter_arcmin`, for as long as a tier's smallest quad is under
/// `max_quad_diameter_deg`. Tier numbers and bands depend only on the starting
/// diameter, so a tier built alone is the same tier a full build would make.
#[must_use]
pub fn tier_ladder(min_quad_diameter_arcmin: f64, max_quad_diameter_deg: f64) -> Vec<Tier> {
    let mut tiers = Vec::new();
    let mut min_deg = min_quad_diameter_arcmin / 60.0;
    let mut number = 0_u32;
    while min_deg > 0.0 && min_deg < max_quad_diameter_deg {
        let max_deg = min_deg * SQRT_2;
        tiers.push(Tier {
            number,
            min_diameter_deg: min_deg,
            max_diameter_deg: max_deg,
        });
        min_deg = max_deg;
        number += 1;
    }
    tiers
}

/// The tiers of `ladder` a solve uses first for a field whose short side is
/// `field_width_deg` degrees: those whose largest quad spans 30% to 60% of it
/// (see `crate::index::PRIMARY_QUAD_FRACTION_LO`). On a sqrt(2) ladder
/// that is two adjacent tiers, or fewer at the ends of the ladder.
#[must_use]
pub fn tiers_for_field(ladder: &[Tier], field_width_deg: f64) -> Vec<Tier> {
    ladder
        .iter()
        .copied()
        .filter(|t| band_is_primary_for_width(t.max_diameter_deg, field_width_deg))
        .collect()
}

/// Pick the brightest `stars_per_cell` stars of each fine `HEALPix` cell
/// (astrometry.net's "uniformize" step), as indices into `stars`. This caps
/// density everywhere, so what the index stores -- and therefore its quad count
/// and file size -- is bounded regardless of how crowded a patch of sky is. It
/// is also exactly the star set verification should match against (the detected
/// stars are uniformized the same way at solve time). The result is ordered by
/// cell, brightest first.
fn uniformize_catalog(stars: &[Star], healpix_depth: u8, stars_per_cell: usize) -> Vec<u32> {
    assert!(
        u32::try_from(stars.len()).is_ok(),
        "catalog has more stars than a u32 can index"
    );
    #[allow(clippy::cast_possible_truncation, reason = "checked above")]
    let mut keyed: Vec<(u64, u32)> = stars
        .par_iter()
        .enumerate()
        .map(|(i, s)| (tile_of(healpix_depth, s.position), i as u32))
        .collect();
    keyed.par_sort_unstable_by(|a, b| {
        let (sa, sb) = (&stars[a.1 as usize], &stars[b.1 as usize]);
        a.0.cmp(&b.0)
            .then(sa.magnitude.total_cmp(&sb.magnitude))
            .then(sa.position.ra.total_cmp(&sb.position.ra))
            .then(sa.position.dec.total_cmp(&sb.position.dec))
    });
    let mut out = Vec::new();
    let mut run_cell = u64::MAX;
    let mut run_len = 0_usize;
    for (cell, i) in keyed {
        if cell != run_cell {
            run_cell = cell;
            run_len = 0;
        }
        if run_len < stars_per_cell {
            out.push(i);
            run_len += 1;
        }
    }
    out
}

/// Assign each kept star (`stars[kept[i]]`) to its own tile (as a **core**
/// star) and to every other tile within `margin_deg` of it (as a **margin**
/// star). Returns one entry per tile that has any star: `(tile, core, margin)`,
/// sorted by tile, where the star lists hold positions in `kept`.
fn tile_membership(
    stars: &[Star],
    kept: &[u32],
    tile_depth: u8,
    margin_deg: f64,
) -> Vec<(u64, Vec<u32>, Vec<u32>)> {
    let margin_rad = margin_deg.to_radians();
    // (tile, is_margin, star)
    #[allow(clippy::cast_possible_truncation, reason = "star count fits u32")]
    let mut entries: Vec<(u64, bool, u32)> = kept
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, &k)| {
            let s = &stars[k as usize];
            let (lon, lat) = (s.position.ra.to_radians(), s.position.dec.to_radians());
            let home = healpix::ang_to_nested(1 << tile_depth, lon, lat);
            let mut v = vec![(home, false, i as u32)];
            // Every tile the star's margin-radius cone touches (a superset, so
            // a tile that needs the star always gets it).
            let near = tiles_touching_disk(tile_depth, lon, lat, margin_rad);
            for &tile in &near {
                if tile != home {
                    v.push((tile, true, i as u32));
                }
            }
            v
        })
        .collect();
    entries.par_sort_unstable();

    let mut out: Vec<(u64, Vec<u32>, Vec<u32>)> = Vec::new();
    for (tile, is_margin, star) in entries {
        if out.last().is_none_or(|last| last.0 != tile) {
            out.push((tile, Vec::new(), Vec::new()));
        }
        if let Some(last) = out.last_mut() {
            if is_margin {
                last.2.push(star);
            } else {
                last.1.push(star);
            }
        }
    }
    out
}

/// Tiles built together before their quads join the tier's list. Bounds how
/// many finished tiles are held at once without idling any thread.
const TILES_PER_BATCH: usize = 256;

/// Builds one all-sky index file per scale tier from a catalog.
#[derive(Debug)]
pub struct AllSkyBuilder {
    catalog: Vec<Star>,
    base_config: IndexConfig,
}

impl AllSkyBuilder {
    /// Create a builder over `catalog` with the given base configuration.
    #[must_use]
    pub fn new(catalog: Vec<Star>, base_config: IndexConfig) -> Self {
        Self {
            catalog,
            base_config,
        }
    }

    /// Build every scale tier of the sqrt(2) ladder between the two quad
    /// diameters. Writes one all-sky file per tier into `output_dir` and returns
    /// their paths.
    ///
    /// # Errors
    /// Propagates index-build and file-write failures.
    pub fn build_all_scales(
        &self,
        output_dir: &Path,
        min_quad_diameter_arcmin: f64,
        max_quad_diameter_deg: f64,
    ) -> PlatersResult<Vec<PathBuf>> {
        let ladder = tier_ladder(min_quad_diameter_arcmin, max_quad_diameter_deg);
        self.build_tiers(output_dir, &ladder)
    }

    /// Build the given scale tiers (see [`tier_ladder`], [`tiers_for_field`]).
    /// Writes one all-sky file per tier that has any quad into `output_dir`
    /// and returns their paths.
    ///
    /// # Errors
    /// Propagates index-build and file-write failures.
    pub fn build_tiers(&self, output_dir: &Path, tiers: &[Tier]) -> PlatersResult<Vec<PathBuf>> {
        std::fs::create_dir_all(output_dir)
            .map_err(|e| Error::IOError(format!("creating output directory: {e}")))?;

        let mut paths = Vec::new();
        for tier in tiers {
            paths.extend(self.build_tier(output_dir, *tier)?);
        }
        Ok(paths)
    }

    /// Build one scale tier: uniformize the whole catalog for it, build each
    /// tile's quads, and write them all as one file.
    fn build_tier(&self, output_dir: &Path, tier: Tier) -> PlatersResult<Option<PathBuf>> {
        let config = IndexConfig::for_scale_range(
            tier.min_diameter_deg,
            tier.max_diameter_deg,
            &self.base_config,
        );
        // A quad's owner tile is read off its coverage cell, so tiles must not
        // be finer than the coverage grid.
        let depth = tile_depth_for_fov(config.target_fov_deg).min(config.quad_cell_depth);
        let cells_per_tile = 4_usize.pow(u32::from(config.quad_cell_depth - depth));

        // The tier's star set: brightest-per-cell over the whole sky, as
        // indices into the catalog. Their order here is the tier's star
        // numbering, which the quads refer to.
        let kept = uniformize_catalog(&self.catalog, config.healpix_depth, config.stars_per_cell);
        let margin_deg = MARGIN_QUAD_DIAMETERS * config.max_diameter_deg;
        let members = tile_membership(&self.catalog, &kept, depth, margin_deg);

        println!(
            "Scale {}: quads {:.2}-{:.2}', uniformize depth {} (stars_per_cell {}), coverage depth {} \
             (quads_per_cell {}), {} stars, built as {} tiles of ~{:.2} deg",
            tier.number,
            config.min_diameter_deg * 60.0,
            config.max_diameter_deg * 60.0,
            config.healpix_depth,
            config.stars_per_cell,
            config.quad_cell_depth,
            config.quads_per_cell,
            kept.len(),
            members.len(),
            58.6323 / f64::from(1_u32 << depth),
        );

        // No tile can hold more than its cells' quota, so this never regrows.
        let mut quads: Vec<QuadRec> =
            Vec::with_capacity(members.len() * cells_per_tile * config.quads_per_cell);
        for batch in members.chunks(TILES_PER_BATCH) {
            // Tiles are independent, so a batch is built in parallel; appending
            // in tile order keeps the output the same from run to run.
            let built: Vec<PlatersResult<Vec<QuadRec>>> = batch
                .par_iter()
                .map(|(tile, core, margin)| {
                    self.build_tile(&config, depth, &kept, *tile, core, margin)
                })
                .collect();
            for result in built {
                quads.extend(result?);
            }
        }
        drop(members);

        if quads.is_empty() {
            println!("  no quads; nothing written");
            return Ok(None);
        }

        // The filename carries the *angular* quad-diameter band (degrees x600)
        // and the tier number.
        let num_quads = quads.len();
        #[allow(
            clippy::cast_sign_loss,
            reason = "quad diameters are non-negative by construction"
        )]
        let path = output_dir.join(format!(
            "allsky_q{}-{}_n{:02}.qidx",
            (config.min_diameter_deg * 600.0).round() as u32,
            (config.max_diameter_deg * 600.0).round() as u32,
            tier.number,
        ));
        write_packed(
            &path,
            kept.iter().map(|&i| &self.catalog[i as usize]),
            quads,
            &Meta {
                diameter_range: (config.min_diameter_deg, config.max_diameter_deg),
                healpix_depth: config.healpix_depth,
                stars_per_cell: config.stars_per_cell,
            },
        )
        .map_err(|e| Error::IOError(format!("saving {}: {e}", path.display())))?;
        println!("  wrote {}: {num_quads} quads", path.display());
        Ok(Some(path))
    }

    /// Build the quads of one tile: those whose centroid lies in it, over the
    /// tile's `core` stars plus the `margin` stars around it (both as positions
    /// in `kept`). The quads come back in stored form, numbered by `kept`.
    fn build_tile(
        &self,
        config: &IndexConfig,
        tile_depth: u8,
        kept: &[u32],
        tile: u64,
        core: &[u32],
        margin: &[u32],
    ) -> PlatersResult<Vec<QuadRec>> {
        // Core stars first, then the margin.
        let members: Vec<u32> = core.iter().chain(margin).copied().collect();
        if members.len() < 4 {
            return Ok(Vec::new());
        }
        let local: Vec<Star> = members
            .iter()
            .map(|&i| self.catalog[kept[i as usize] as usize])
            .collect();
        let cell_shift = 2 * u32::from(config.quad_cell_depth - tile_depth);
        let mut builder = IndexBuilder::new(local, config.clone())?;
        builder.build_owned(|cell| (cell >> cell_shift) == tile);

        Ok(builder
            .quads()
            .iter()
            .map(|q| QuadRec::new(&q.hash_code, q.star_indices.map(|si| members[si])))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn tile_depth_is_per_scale_and_bounded() {
        // Narrow FOV -> finer tiles (larger depth); wide FOV -> coarser.
        let narrow = tile_depth_for_fov(0.21);
        let wide = tile_depth_for_fov(1.2);
        assert!(narrow >= wide, "narrow {narrow} should be >= wide {wide}");
        assert!((2..=4).contains(&narrow));
        assert!((2..=4).contains(&wide));
    }

    #[test]
    fn ladder_steps_by_sqrt2_and_is_stable() {
        let ladder = tier_ladder(3.0, 0.45);
        assert_eq!(ladder.len(), 7);
        assert!((ladder[0].min_diameter_deg - 0.05).abs() < 1e-12);
        for pair in ladder.windows(2) {
            assert!((pair[1].min_diameter_deg - pair[0].max_diameter_deg).abs() < 1e-12);
            assert_eq!(pair[1].number, pair[0].number + 1);
        }
        // A longer ladder keeps the same leading tiers.
        let longer = tier_ladder(3.0, 1.0);
        assert_eq!(longer.len(), 9);
        assert_eq!(&longer[..7], &ladder[..]);
    }

    #[test]
    fn a_field_gets_two_adjacent_tiers() {
        let ladder = tier_ladder(3.0, 1.0);
        let pick = |arcmin: f64| -> Vec<u32> {
            tiers_for_field(&ladder, arcmin / 60.0)
                .iter()
                .map(|t| t.number)
                .collect()
        };
        assert_eq!(pick(10.0), vec![0, 1]);
        assert_eq!(pick(15.0), vec![1, 2]);
        assert_eq!(pick(20.0), vec![2, 3]);
        assert_eq!(pick(30.0), vec![3, 4]);
        assert_eq!(pick(60.0), vec![5, 6]);
        // Narrower than the ladder serves in full: only the finest tier.
        assert_eq!(pick(7.5), vec![0]);
    }

    /// A star as an index file gives it back: its position on the file's grid.
    fn as_stored(mut star: Star) -> Star {
        star.position = crate::flatindex::stored_position(star.position);
        star
    }

    /// Stars scattered over a patch that spans several depth-4 tiles.
    fn patch(n: usize, seed: u64) -> Vec<Star> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        (0..n)
            .map(|_| Star::new(40.0 + 8.0 * next(), 10.0 + 8.0 * next(), 8.0 + 8.0 * next()))
            .collect()
    }

    #[test]
    fn uniformize_keeps_brightest_per_cell() {
        let stars = patch(20_000, 1);
        let kept: Vec<Star> = uniformize_catalog(&stars, 8, 3)
            .into_iter()
            .map(|i| stars[i as usize])
            .collect();
        let mut per_cell: HashMap<u64, Vec<f64>> = HashMap::new();
        for s in &stars {
            per_cell
                .entry(tile_of(8, s.position))
                .or_default()
                .push(s.magnitude);
        }
        let mut expected = 0;
        for mags in per_cell.values_mut() {
            mags.sort_by(f64::total_cmp);
            expected += mags.len().min(3);
        }
        assert_eq!(kept.len(), expected);
        for s in &kept {
            let mags = &per_cell[&tile_of(8, s.position)];
            let cut = mags[mags.len().min(3) - 1];
            assert!(s.magnitude <= cut);
        }
    }

    #[test]
    fn margin_reaches_every_tile_within_range() {
        let stars = patch(5_000, 2);
        let margin_deg = 0.3;
        let kept: Vec<u32> = (0..stars.len() as u32).collect();
        let members = tile_membership(&stars, &kept, 4, margin_deg);
        let lookup: HashMap<u64, HashSet<u32>> = members
            .iter()
            .map(|(tile, core, margin)| {
                (*tile, core.iter().chain(margin.iter()).copied().collect())
            })
            .collect();
        // Every core star appears once as core.
        let n_core: usize = members.iter().map(|(_, core, _)| core.len()).sum();
        assert_eq!(n_core, stars.len());
        // Any point within the margin of a star lies in a tile that holds it.
        for (i, s) in stars.iter().enumerate() {
            for step in 0..16 {
                let angle = f64::from(step) * std::f64::consts::TAU / 16.0;
                let d = margin_deg * 0.99;
                let dec = s.position.dec + d * angle.sin();
                let ra = s.position.ra + d * angle.cos() / s.position.dec.to_radians().cos();
                let tile = tile_of(4, SkyCoord::new_normalized(ra, dec));
                assert!(
                    lookup
                        .get(&tile)
                        .is_some_and(|set| set.contains(&(i as u32))),
                    "star {i} missing from tile {tile}"
                );
            }
        }
    }

    #[test]
    fn build_by_tiles_matches_a_single_build() {
        // The quads an all-sky build writes -- built tile by tile -- are the
        // same set a single whole-patch build makes: none lost at tile edges,
        // none built twice.
        let catalog = patch(6_000, 3);
        let base = IndexConfig {
            stars_per_disk: Some(5.0),
            // The reuse cap is counted per build, so it would differ near tile
            // edges; switch it off for an exact comparison.
            max_star_reuse: usize::MAX,
            ..IndexConfig::default()
        };
        let tier = tier_ladder(12.0, 0.25)[0];
        let config =
            IndexConfig::for_scale_range(tier.min_diameter_deg, tier.max_diameter_deg, &base);

        let kept = uniformize_catalog(&catalog, config.healpix_depth, config.stars_per_cell);
        let stars: Vec<Star> = kept.iter().map(|&i| catalog[i as usize]).collect();
        let tile_depth = tile_depth_for_fov(config.target_fov_deg).min(config.quad_cell_depth);
        let tiles: HashSet<u64> = stars
            .iter()
            .map(|s| tile_of(tile_depth, s.position))
            .collect();
        assert!(tiles.len() > 1, "patch should span several tiles");

        let mut whole = IndexBuilder::new(stars, config).unwrap();
        whole.build();
        let key = |stars: [Star; 4]| -> [(u64, u64); 4] {
            let mut k = stars.map(|s| (s.position.ra.to_bits(), s.position.dec.to_bits()));
            k.sort_unstable();
            k
        };
        let expected: HashSet<[(u64, u64); 4]> = whole
            .quads()
            .iter()
            .map(|q| key(q.star_indices.map(|i| as_stored(whole.catalog()[i]))))
            .collect();
        assert!(expected.len() > 1000, "test patch too sparse");

        let dir = std::env::temp_dir().join(format!("platers_margin_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let paths = AllSkyBuilder::new(catalog, base)
            .build_tiers(&dir, &[tier])
            .unwrap();
        assert_eq!(paths.len(), 1, "one file per tier");
        let idx = crate::index::LoadedIndex::open(&paths[0]).unwrap();
        assert_eq!(idx.num_stars(), kept.len());
        let mut got: HashSet<[(u64, u64); 4]> = HashSet::new();
        for qi in 0..idx.num_quads() {
            let q = idx.quad(qi);
            let _ = got.insert(key(q.star_indices.map(|i| idx.star(i))));
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(idx.num_quads(), got.len(), "a quad was built in two tiles");
        assert_eq!(got, expected);
    }
}
