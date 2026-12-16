//! Index builder for creating quad-based plate solving indices.

use crate::{
    geometry::{chord_sq_for_angle, compute_hash_code_sky, HashCode},
    healpix,
    types::{SkyCoord, Star},
    Error, PlatersResult,
};
use std::cell::RefCell;
use std::collections::HashMap;

/// Near-neighbors per anchor the *catalog* pairs with. The field generator
/// pairs with more (`IMAGE_MAX_NEIGHBORS` in the solver), so the catalog's quads
/// stay a **subset** of the field's over the same stars -- every catalog quad
/// can be hit.
const CATALOG_MAX_NEIGHBORS: usize = 12;

/// Largest candidate list (entries) a thread keeps between builds; see
/// [`SCRATCH`]. 2^26 entries is 1 GiB.
const SCRATCH_MAX_CANDIDATES: usize = 1 << 26;

thread_local! {
    /// The candidate list and the accepted-quad list of the last build on this
    /// thread, kept (empty) for the next one.
    ///
    /// An all-sky build runs thousands of tile builds, each growing a candidate list
    /// of tens of megabytes by repeated doubling. Every doubling of a list
    /// that large is a kernel memory-map call, and with one build per core
    /// those calls queue behind each other: the full-sky build spent most of
    /// its time there. Reusing the lists means they grow once per thread.
    static SCRATCH: RefCell<(Vec<[u32; 4]>, Vec<IndexedQuad>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Default quad density: quads per area of one `max_diameter x max_diameter`
/// square. Expressed in quad units so every scale tier carries the same number
/// of quads per field it serves. See [`IndexConfig::quads_per_diameter_sq`].
pub const DEFAULT_QUADS_PER_DIAMETER_SQ: f64 = 16.0;

/// Default cap on how many quads one star may join before the per-cell fill
/// pass. See [`IndexConfig::max_star_reuse`].
pub const DEFAULT_MAX_STAR_REUSE: usize = 8;

/// Configuration for index building.
#[derive(Debug, Clone)]
pub struct IndexConfig {
    /// `HEALPix` depth for spatial partitioning
    pub healpix_depth: u8,
    /// Number of stars to select per `HEALPix` cell
    pub stars_per_cell: usize,
    /// Minimum quad diameter in degrees
    pub min_diameter_deg: f64,
    /// Maximum quad diameter in degrees
    pub max_diameter_deg: f64,

    /// Target field of view this index covers (degrees)
    pub target_fov_deg: f64,

    /// Target uniform **stellar density** for the index, in stars per square
    /// degree. When set, `for_scale_range` derives `stars_per_cell` per tier from
    /// the tier's `HEALPix` cell area, so every scale carries the same sky density
    /// (and the catalog can be far deeper than the index needs). `None` keeps the
    /// flat `stars_per_cell`.
    pub target_density_per_deg2: Option<f64>,

    /// Target stellar density in **quad units**: stars per disk whose diameter
    /// is the tier's largest quad. When set, `for_scale_range` derives each
    /// tier's `stars_per_cell` from it, so every tier keeps the same number of
    /// (brightest) stars per field it serves -- a fine tier is dense, a coarse
    /// tier sparse. Takes precedence over `target_density_per_deg2`.
    pub stars_per_disk: Option<f64>,

    /// Target quad density in quad units: quads per `max_diameter^2` of sky.
    /// `for_scale_range` turns it into `quads_per_cell` for the tier's coverage
    /// grid.
    pub quads_per_diameter_sq: f64,

    /// `HEALPix` depth of the **quad coverage grid**: each quad is charged to the
    /// cell holding its centroid, and each cell keeps at most `quads_per_cell`.
    pub quad_cell_depth: u8,

    /// Quad quota per coverage-grid cell.
    pub quads_per_cell: usize,

    /// Soft cap on how many quads one star may join. Quads are taken
    /// brightest-first while every member is under the cap; cells still short
    /// of their quota are then filled ignoring it. Spreads quads over more
    /// stars, so losing one bright star (saturated, blended, off the chip)
    /// does not remove every quad near it.
    pub max_star_reuse: usize,
}

/// Area of one `HEALPix` cell at `depth` (nside = 2^depth), in square degrees.
/// Whole sky is 41252.96 deg^2 over `12 x 4^depth` equal-area cells.
#[must_use]
pub fn cell_area_deg2(depth: u8) -> f64 {
    41_252.961_25 / (12.0 * 4_f64.powi(i32::from(depth)))
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            healpix_depth: 5,
            stars_per_cell: 10,
            min_diameter_deg: 0.05, // ~3 arcmin
            max_diameter_deg: 0.1,  // ~6 arcmin
            target_fov_deg: 0.3,    // ~18 arcmin (3x max_diameter)
            target_density_per_deg2: None,
            stars_per_disk: None,
            quads_per_diameter_sq: DEFAULT_QUADS_PER_DIAMETER_SQ,
            quad_cell_depth: 5,
            quads_per_cell: 16,
            max_star_reuse: DEFAULT_MAX_STAR_REUSE,
        }
    }
}

impl IndexConfig {
    /// Create a config for a specific scale range (multi-scale index building).
    #[must_use]
    pub fn for_scale_range(
        min_diameter_deg: f64,
        max_diameter_deg: f64,
        base_config: &Self,
    ) -> Self {
        let target_fov = max_diameter_deg * 3.0;

        // Build-grid cells at ~1/3 of the target FOV.
        let cell_size_deg = target_fov / 3.0;
        let healpix_depth = Self::compute_healpix_depth(cell_size_deg);

        // Stars kept per uniformization cell. In order of precedence:
        // - `stars_per_disk`: a density in quad units (stars per disk of the
        //   tier's largest quad), so every tier holds the same number of stars
        //   per field it serves. The cell area steps by 4 between HEALPix depths
        //   while the tier area steps by 2, so the per-cell count alternates.
        // - `target_density_per_deg2`: one sky density for every tier.
        // - otherwise the flat `stars_per_cell` from the base config.
        let cell_area = cell_area_deg2(healpix_depth);
        #[allow(clippy::cast_sign_loss, reason = "stellar density is non-negative")]
        let stars_per_cell = if let Some(per_disk) = base_config.stars_per_disk {
            let disk_area = std::f64::consts::FRAC_PI_4 * max_diameter_deg * max_diameter_deg;
            ((per_disk / disk_area * cell_area).round() as usize).max(1)
        } else if let Some(density) = base_config.target_density_per_deg2 {
            ((density * cell_area).round() as usize).max(4)
        } else {
            base_config.stars_per_cell
        };

        // Quad coverage grid: one level finer than the star grid (cells about
        // half a quad across), with a quota that gives the requested quads per
        // `max_diameter^2`.
        let quad_cell_depth = (healpix_depth + 1).min(29);
        #[allow(clippy::cast_sign_loss, reason = "quad density is non-negative")]
        let quads_per_cell = ((base_config.quads_per_diameter_sq * cell_area_deg2(quad_cell_depth)
            / (max_diameter_deg * max_diameter_deg))
            .round() as usize)
            .max(1);

        Self {
            healpix_depth,
            stars_per_cell,
            min_diameter_deg,
            max_diameter_deg,
            target_fov_deg: target_fov,
            quad_cell_depth,
            quads_per_cell,
            ..base_config.clone()
        }
    }

    /// Compute appropriate `HEALPix` depth for a given cell size.
    #[allow(clippy::cast_sign_loss, reason = "clamped to [0, 29]")]
    fn compute_healpix_depth(cell_size_deg: f64) -> u8 {
        // HEALPix has 12 x 4^depth cells total
        // Average cell area ~ 4pi / (12 x 4^depth) steradians
        // We want sqrt(area) ~ cell_size_deg

        // Approximate: depth ~ log4(4pi / (12 x cell_size_deg^2))
        let cell_size_rad = cell_size_deg.to_radians();
        let area_sr = cell_size_rad * cell_size_rad;
        let total_area_sr = 4.0 * std::f64::consts::PI;
        let num_cells = total_area_sr / area_sr;
        let depth_float = (num_cells / 12.0).log2() / 2.0;

        // Clamp to valid range [0, 29]
        depth_float.clamp(0.0, 29.0).round() as u8
    }
}

/// A quad in the index with its hash code.
#[derive(Debug, Clone)]
pub struct IndexedQuad {
    /// The hash code for this quad
    pub hash_code: HashCode,
    /// Indices of the four stars in the catalog
    pub star_indices: [usize; 4],
}

/// Index builder that constructs quad indices from star catalogs.
#[derive(Debug)]
pub struct IndexBuilder {
    /// Configuration
    config: IndexConfig,
    /// Input catalog of stars (expected already density-capped/uniformized by the
    /// caller, e.g. `AllSkyBuilder`; the builder does no further thinning).
    catalog: Vec<Star>,
    /// Built quads
    quads: Vec<IndexedQuad>,
}

impl IndexBuilder {
    /// Create a new index builder from a catalog.
    ///
    /// # Errors
    /// [`Error::InsufficientData`] if the catalog is empty.
    pub fn new(catalog: Vec<Star>, config: IndexConfig) -> PlatersResult<Self> {
        if catalog.is_empty() {
            return Err(Error::InsufficientData(
                "Cannot build index from empty catalog".to_string(),
            ));
        }
        Ok(Self {
            config,
            catalog,
            quads: Vec::new(),
        })
    }

    /// Build the index by constructing quads, at a **fixed quad density per sky
    /// area**: `quads_per_cell` per cell of the coverage grid
    /// (`quad_cell_depth`), each quad charged to the cell holding its centroid.
    ///
    /// See [`build_owned`](Self::build_owned); this keeps every quad.
    pub fn build(&mut self) {
        self.build_owned(|_| true);
    }

    /// Build quads, keeping only those whose centroid cell (coverage grid)
    /// satisfies `owns`. An all-sky build passes "the cell lies in this tile" and
    /// gives the builder the tile's stars **plus a margin**, so quads that
    /// straddle a tile edge are built exactly once, by the tile holding their
    /// centroid.
    ///
    /// Candidate quads use the **same rule as the field generator**: each star
    /// plus a 3-subset of its brightest neighbors within `max_diameter_deg`,
    /// so a field quad and a catalog quad coincide over the same four stars.
    /// Candidates are taken brightest-first (by their faintest member) in two
    /// passes:
    ///
    /// 1. a quad is kept if its cell is under quota and each of its stars is
    ///    in fewer than `max_star_reuse` quads;
    /// 2. cells still under quota take their remaining candidates, ignoring the
    ///    reuse cap.
    ///
    /// The quota places quads evenly over the sky whatever the star density;
    /// the reuse cap spreads them over stars.
    pub fn build_owned(&mut self, owns: impl Fn(u64) -> bool) {
        self.quads.clear();
        let n = self.catalog.len();
        if n < 4 {
            return;
        }

        // Brightest-first (lowest magnitude); ties broken by position so the
        // order -- and therefore the index -- is deterministic.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            let (sa, sb) = (&self.catalog[a], &self.catalog[b]);
            sa.magnitude
                .total_cmp(&sb.magnitude)
                .then(sa.position.ra.total_cmp(&sb.position.ra))
                .then(sa.position.dec.total_cmp(&sb.position.dec))
        });
        let uv: Vec<[f64; 3]> = order
            .iter()
            .map(|&i| self.catalog[i].position.to_unit_vector())
            .collect();

        let max2 = chord_sq_for_angle(self.config.max_diameter_deg.to_radians());
        let min2 = chord_sq_for_angle(self.config.min_diameter_deg.to_radians());
        // Take this thread's lists (see `SCRATCH`); they go back at the end.
        let (mut candidates, mut accepted) = SCRATCH.with(RefCell::take);
        enumerate_band_quads(&uv, min2, max2, CATALOG_MAX_NEIGHBORS, &mut candidates);
        accepted.clear();
        self.quads = accepted;

        let depth = self.config.quad_cell_depth;
        let quota = self.config.quads_per_cell;
        let reuse_cap = self.config.max_star_reuse;
        let mut per_cell: HashMap<u64, usize> = HashMap::new();
        let mut uses: Vec<usize> = vec![0; n];
        // Candidates held back by the reuse cap, for the fill pass. A cell can
        // take at most its quota from them, so keeping a few more than that
        // per cell (some may turn out degenerate) is enough.
        let mut deferred: Vec<([u32; 4], u64)> = Vec::new();
        let mut deferred_per_cell: HashMap<u64, usize> = HashMap::new();
        let deferred_cap = quota.saturating_mul(2);

        for &c in &candidates {
            let centroid = SkyCoord::from_unit_vector([
                uv[c[0] as usize][0]
                    + uv[c[1] as usize][0]
                    + uv[c[2] as usize][0]
                    + uv[c[3] as usize][0],
                uv[c[0] as usize][1]
                    + uv[c[1] as usize][1]
                    + uv[c[2] as usize][1]
                    + uv[c[3] as usize][1],
                uv[c[0] as usize][2]
                    + uv[c[1] as usize][2]
                    + uv[c[2] as usize][2]
                    + uv[c[3] as usize][2],
            ]);
            let cell = healpix::ang_to_nested(
                1 << depth,
                centroid.ra.to_radians(),
                centroid.dec.to_radians(),
            );
            if !owns(cell) || per_cell.get(&cell).is_some_and(|&k| k >= quota) {
                continue;
            }
            if c.iter().any(|&r| uses[r as usize] >= reuse_cap) {
                let held = deferred_per_cell.entry(cell).or_insert(0);
                if *held < deferred_cap {
                    *held += 1;
                    deferred.push((c, cell));
                }
                continue;
            }
            self.accept(c, cell, &order, &mut per_cell, &mut uses);
        }
        // Fill pass: cells the reuse cap left short take their brightest
        // remaining candidates.
        for (c, cell) in deferred {
            if per_cell.get(&cell).is_some_and(|&k| k >= quota) {
                continue;
            }
            self.accept(c, cell, &order, &mut per_cell, &mut uses);
        }

        // Keep an exactly-sized copy of the quads and hand the lists back.
        let accepted = std::mem::take(&mut self.quads);
        self.quads = accepted.as_slice().to_vec();
        if candidates.capacity() <= SCRATCH_MAX_CANDIDATES {
            SCRATCH.with(|s| *s.borrow_mut() = (candidates, accepted));
        }
    }

    /// Hash and store one candidate quad (`c` holds brightness ranks), charging
    /// it to `cell`. A degenerate quad (no valid hash code) is dropped.
    fn accept(
        &mut self,
        c: [u32; 4],
        cell: u64,
        order: &[usize],
        per_cell: &mut HashMap<u64, usize>,
        uses: &mut [usize],
    ) {
        let star_indices = c.map(|r| order[r as usize]);
        let coords = star_indices.map(|i| self.catalog[i].position);
        let Ok(hash_code) = compute_hash_code_sky(&coords) else {
            return;
        };
        *per_cell.entry(cell).or_insert(0) += 1;
        for &r in &c {
            uses[r as usize] += 1;
        }
        self.quads.push(IndexedQuad {
            hash_code,
            star_indices,
        });
    }

    /// Get the built quads.
    #[must_use]
    pub fn quads(&self) -> &[IndexedQuad] {
        &self.quads
    }

    /// Get the catalog.
    #[must_use]
    pub fn catalog(&self) -> &[Star] {
        &self.catalog
    }
}

/// Squared chord between two unit vectors.
#[inline]
fn chord2(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// Enumerate candidate quads over `uv` (unit vectors, **brightest first**), as
/// sorted brightness ranks: for each star, itself plus every 3-subset of its
/// `max_neighbors` brightest neighbors within the chord `max2` (squared), kept
/// when the quad's diameter -- its largest pairwise separation -- lies in
/// `[min2, max2]`. Deduplicated and ordered by the faintest member's rank, so
/// all-bright quads come first.
///
/// This is the field generator's rule (`LocalQuads` in `crate::query`), with
/// the neighbor search done on a spatial grid and the band filter applied
/// during enumeration. The result replaces the contents of `out`.
fn enumerate_band_quads(
    uv: &[[f64; 3]],
    min2: f64,
    max2: f64,
    max_neighbors: usize,
    out: &mut Vec<[u32; 4]>,
) {
    // Bucket stars into cubes one search radius across: every neighbor of a
    // star lies in its cube or one of the 26 around it.
    let radius = max2.sqrt().max(1e-12);
    #[allow(clippy::cast_possible_truncation, reason = "|v| <= 1, radius > 0")]
    let key = |v: &[f64; 3]| -> [i32; 3] {
        [
            (v[0] / radius).floor() as i32,
            (v[1] / radius).floor() as i32,
            (v[2] / radius).floor() as i32,
        ]
    };
    let mut grid: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
    #[allow(clippy::cast_possible_truncation, reason = "star count fits u32")]
    for (rank, v) in uv.iter().enumerate() {
        grid.entry(key(v)).or_default().push(rank as u32);
    }

    out.clear();
    let mut nbrs: Vec<u32> = Vec::new();
    #[allow(clippy::cast_possible_truncation, reason = "star count fits u32")]
    for (a, va) in uv.iter().enumerate() {
        let a = a as u32;
        let k = key(va);
        nbrs.clear();
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(bucket) = grid.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) else {
                        continue;
                    };
                    for &b in bucket {
                        if b != a && chord2(va, &uv[b as usize]) <= max2 {
                            nbrs.push(b);
                        }
                    }
                }
            }
        }
        // Brightest neighbors first, capped.
        nbrs.sort_unstable();
        nbrs.truncate(max_neighbors);

        for i in 0..nbrs.len() {
            let vi = &uv[nbrs[i] as usize];
            let d_ai = chord2(va, vi);
            for j in (i + 1)..nbrs.len() {
                let vj = &uv[nbrs[j] as usize];
                let d_ij = chord2(vi, vj);
                if d_ij > max2 {
                    continue;
                }
                let d_aj = chord2(va, vj);
                for l in (j + 1)..nbrs.len() {
                    let vl = &uv[nbrs[l] as usize];
                    let d_il = chord2(vi, vl);
                    let d_jl = chord2(vj, vl);
                    if d_il > max2 || d_jl > max2 {
                        continue;
                    }
                    let diam2 = d_ai
                        .max(d_aj)
                        .max(chord2(va, vl))
                        .max(d_ij)
                        .max(d_il)
                        .max(d_jl);
                    if diam2 < min2 {
                        continue;
                    }
                    let mut q = [a, nbrs[i], nbrs[j], nbrs[l]];
                    q.sort_unstable();
                    out.push(q);
                }
            }
        }
    }
    out.sort_unstable_by_key(|q| (q[3], q[2], q[1], q[0]));
    out.dedup();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_catalog() -> Vec<Star> {
        // Create a small test catalog with stars in a known pattern
        vec![
            Star::new(180.0, 0.0, 10.0),
            Star::new(180.05, 0.0, 10.5),
            Star::new(180.0, 0.05, 11.0),
            Star::new(180.05, 0.05, 11.5),
            Star::new(180.1, 0.0, 12.0),
            Star::new(180.0, 0.1, 12.5),
            Star::new(180.1, 0.1, 13.0),
            Star::new(180.15, 0.05, 13.5),
        ]
    }

    #[test]
    fn test_index_config_default() {
        let config = IndexConfig::default();
        assert_eq!(config.healpix_depth, 5);
        assert_eq!(config.stars_per_cell, 10);
    }

    #[test]
    fn test_index_builder_creation() {
        let catalog = create_test_catalog();
        let config = IndexConfig::default();
        let builder = IndexBuilder::new(catalog, config);
        assert!(builder.is_ok());
    }

    #[test]
    fn test_index_builder_empty_catalog() {
        let catalog = Vec::new();
        let config = IndexConfig::default();
        let builder = IndexBuilder::new(catalog, config);
        assert!(builder.is_err());
    }

    #[test]
    fn test_index_building() {
        let catalog = create_test_catalog();
        let config = IndexConfig {
            min_diameter_deg: 0.03,
            max_diameter_deg: 0.15,
            ..IndexConfig::default()
        };

        let mut builder = IndexBuilder::new(catalog, config).unwrap();
        builder.build();

        assert!(!builder.quads().is_empty());
        // Every quad is four distinct stars whose widest pair is in the band.
        for quad in builder.quads() {
            let stars = quad.star_indices.map(|i| builder.catalog()[i].position);
            let mut diameter = 0.0_f64;
            for i in 0..4 {
                for j in (i + 1)..4 {
                    assert_ne!(quad.star_indices[i], quad.star_indices[j]);
                    diameter = diameter.max(stars[i].angular_distance(&stars[j]));
                }
            }
            assert!((0.03..=0.15).contains(&diameter), "diameter {diameter}");
        }
    }

    #[test]
    fn test_quad_diameter_constraints() {
        let catalog = vec![
            Star::new(180.0, 0.0, 10.0),
            Star::new(180.001, 0.0, 10.0), // Very close
            Star::new(180.002, 0.0, 10.0),
            Star::new(180.003, 0.0, 10.0),
        ];

        let config = IndexConfig {
            healpix_depth: 3,
            stars_per_cell: 4,
            min_diameter_deg: 0.01, // Larger than star separations
            max_diameter_deg: 0.02,
            ..IndexConfig::default()
        };

        let mut builder = IndexBuilder::new(catalog, config).unwrap();
        builder.build();

        // Should not build quads because stars are too close
        assert_eq!(builder.quads().len(), 0);
    }
}
