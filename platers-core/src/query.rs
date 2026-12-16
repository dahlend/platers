//! Query processing and hypothesis generation for plate solving.
//!
//! This module implements the core plate solving query engine that:
//! - Generates quads from detected stars
//! - Matches quads against index using hash codes
//! - Generates WCS hypotheses from matches
//! - Optimizes for known FOV/pixel scale (10-100x speedup)

use crate::{
    build::builder::cell_area_deg2,
    errors::{Error, PlatersResult},
    geometry::{compute_hash_code_pixels, HashCode, Quad},
    index::LoadedIndex,
    types::{DetectedField, DetectedStar, PixelCoord},
};
use tracing::info;

/// Configuration for query processing.
#[derive(Debug, Clone)]
pub struct QueryConfig {
    /// Scale hint (HIGHLY RECOMMENDED for 10-100x speedup)
    pub scale_hint: Option<ScaleRange>,

    /// Position hint (optional, for further optimization)
    pub position_hint: Option<PositionHint>,

    /// Maximum number of stars to use for quad generation
    pub max_stars_for_quads: usize,

    /// Ceiling on image quads to generate (the adaptive budget scales with the
    /// star count up to this cap)
    pub max_quads_to_try: usize,

    /// Maximum hypotheses to verify before giving up (a per-solve ceiling,
    /// shared across the breadth-first and full-ball search passes)
    pub max_hypotheses: usize,

    /// Hash code search radius (Euclidean distance in 4D space)
    pub hash_code_tolerance: f64,

    /// Observation epoch as a Julian year (e.g. `2021.4`). When set, catalog
    /// stars that carry a proper motion are propagated from the catalog
    /// reference epoch to this one before refinement matching. `None` (the
    /// default) uses catalog positions as stored.
    pub observation_epoch: Option<f64>,
}

impl Default for QueryConfig {
    /// Production-sized budgets (matching the CLI and server): a confident
    /// solution exits early, so easy fields never pay the full ceiling; a hard
    /// field gets a real search rather than giving up after a token effort.
    fn default() -> Self {
        Self {
            scale_hint: None,
            position_hint: None,
            max_stars_for_quads: 50,
            max_quads_to_try: 300_000,
            max_hypotheses: 200_000,
            hash_code_tolerance: 0.01,
            observation_epoch: None,
        }
    }
}

/// Pixel-scale hint.
///
/// Providing one makes a solve much faster: only the index tiers whose quads
/// suit the field are searched, and hypotheses with a different scale are
/// dropped before verification.
///
/// Most users know their pixel scale to +/-1-5%, making this the common case.
#[derive(Debug, Clone)]
pub struct ScaleRange {
    /// Minimum pixel scale (arcsec/pixel)
    pub min_arcsec_per_pixel: f64,
    /// Maximum pixel scale (arcsec/pixel)
    pub max_arcsec_per_pixel: f64,
    /// Tolerance as fraction (e.g., 0.05 = 5%)
    pub tolerance: f64,
}

impl ScaleRange {
    /// Create a scale range from a nominal value and tolerance.
    ///
    /// # Example
    /// ```
    /// use platers_core::query::ScaleRange;
    ///
    /// // 0.39 arcsec/pixel +/- 5%
    /// let range = ScaleRange::from_nominal(0.39, 0.05);
    /// assert!(range.min_arcsec_per_pixel < 0.39 && range.max_arcsec_per_pixel > 0.39);
    /// ```
    #[must_use]
    pub fn from_nominal(nominal_arcsec_per_pixel: f64, tolerance: f64) -> Self {
        let min = nominal_arcsec_per_pixel * (1.0 - tolerance);
        let max = nominal_arcsec_per_pixel * (1.0 + tolerance);
        Self {
            min_arcsec_per_pixel: min,
            max_arcsec_per_pixel: max,
            tolerance,
        }
    }

    /// Create a scale range from image FOV and dimensions.
    ///
    /// # Example
    /// ```
    /// use platers_core::query::ScaleRange;
    ///
    /// // 13.4' x 9.8' field, 2048 x 1489 pixels
    /// let range = ScaleRange::from_fov(
    ///     0.224, // width in degrees
    ///     0.164, // height in degrees
    ///     2048,  // width in pixels
    ///     1489,  // height in pixels
    ///     0.05   // 5% tolerance
    /// );
    /// ```
    #[must_use]
    pub fn from_fov(
        fov_width_deg: f64,
        fov_height_deg: f64,
        image_width_px: usize,
        image_height_px: usize,
        tolerance: f64,
    ) -> Self {
        // Guard zero dimensions so the scale cannot go infinite.
        let scale_x = (fov_width_deg * 3600.0) / image_width_px.max(1) as f64;
        let scale_y = (fov_height_deg * 3600.0) / image_height_px.max(1) as f64;
        let avg_scale = f64::midpoint(scale_x, scale_y);

        Self::from_nominal(avg_scale, tolerance)
    }
}

/// Position hint for sky location.
#[derive(Debug, Clone)]
pub struct PositionHint {
    /// Right ascension (degrees)
    pub ra: f64,
    /// Declination (degrees)
    pub dec: f64,
    /// Search radius (degrees)
    pub radius: f64,
}

impl PositionHint {
    /// Create a position hint: a cone of `radius` degrees around (`ra`, `dec`).
    #[must_use]
    pub const fn new(ra: f64, dec: f64, radius: f64) -> Self {
        Self { ra, dec, radius }
    }
}

/// A quad generated from detected stars in an image.
#[derive(Debug, Clone)]
pub struct ImageQuad {
    /// The four stars forming this quad (in pixel coordinates)
    pub stars: [DetectedStar; 4],
    /// Indices of stars in the original detection list
    pub star_indices: [usize; 4],
    /// Hash code for this quad
    pub hash_code: HashCode,
    /// Quad geometry in pixel space
    pub geometry: Quad<PixelCoord>,
}

impl ImageQuad {
    /// Create a new image quad from detected stars.
    ///
    /// # Errors
    /// Returns an error if the quad is degenerate or invalid.
    pub fn new(stars: [DetectedStar; 4], star_indices: [usize; 4]) -> PlatersResult<Self> {
        let coords: Vec<PixelCoord> = stars.iter().map(|s| PixelCoord::new(s.x, s.y)).collect();

        // Build geometry quad
        let geometry = Quad::new([coords[0], coords[1], coords[2], coords[3]], star_indices);

        let hash_code = compute_hash_code_pixels(&[
            geometry.stars[0],
            geometry.stars[1],
            geometry.stars[2],
            geometry.stars[3],
        ])?;

        Ok(Self {
            stars,
            star_indices,
            hash_code,
            geometry,
        })
    }
}

/// Uniformize a detected-star list to match how the index selected stars.
///
/// The index builds quads from the **brightest `stars_per_cell` stars in each
/// `HEALPix` cell**, so an image must reproduce that *per-cell* selection for its
/// quads to coincide with index quads. Taking the globally-brightest N across
/// the whole image (the naive approach) picks a different star set and the
/// hashes rarely match -- the root cause of "no hypotheses generated" on sparse
/// indices.
///
/// This bins the detected stars onto an image-space grid whose cell size equals
/// the index's `HEALPix` cell projected to pixels
/// (`cell_pixels = healpix_cell_arcsec / pixel_scale`, per astrometry.net's
/// `verify_get_uniformize_scale`), and keeps the brightest `stars_per_cell` in
/// each bin. Returns the union, brightest-first.
///
/// `healpix_cell_arcsec` is the index's cell side length; `pixel_scale_arcsec`
/// is the (hinted/expected) image scale; `stars_per_cell` matches the index.
#[must_use]
#[allow(
    clippy::cast_sign_loss,
    reason = "negative pixel coordinates saturate to bin 0, which is the intended bin"
)]
pub fn uniformize_field(
    stars: &[DetectedStar],
    image_width: usize,
    image_height: usize,
    healpix_cell_arcsec: f64,
    pixel_scale_arcsec: f64,
    stars_per_cell: usize,
) -> Vec<DetectedStar> {
    use std::collections::HashMap;

    // Cell side in pixels; grid counts across the image (>= 1).
    let cell_pixels = (healpix_cell_arcsec / pixel_scale_arcsec).max(1.0);
    let nw = ((image_width as f64 / cell_pixels).round() as usize).max(1);
    let nh = ((image_height as f64 / cell_pixels).round() as usize).max(1);

    // With a 1x1 grid, uniformizing is a no-op; fall back to all stars.
    if nw == 1 && nh == 1 {
        return stars.to_vec();
    }

    let mut bins: HashMap<(usize, usize), Vec<DetectedStar>> = HashMap::new();
    for s in stars {
        let bx = ((s.x / image_width as f64) * nw as f64) as usize;
        let by = ((s.y / image_height as f64) * nh as f64) as usize;
        let key = (bx.min(nw - 1), by.min(nh - 1));
        bins.entry(key).or_default().push(*s);
    }

    let mut out = Vec::new();
    for stars_in_bin in bins.values_mut() {
        // Brightest first (flux desc), keep top `stars_per_cell`.
        DetectedStar::sort_brightest_first(stars_in_bin);
        stars_in_bin.truncate(stars_per_cell);
        out.extend_from_slice(stars_in_bin);
    }
    DetectedStar::sort_brightest_first(&mut out);
    out
}

/// Reference (eager) form of the local quad rule, which [`LocalQuads`] must
/// reproduce lazily.
///
/// Callers pass stars **brightest-first**. For each star `a`, this gathers up to
/// `max_neighbors` other stars within `radius2` of it (squared metric `dist2`)
/// and emits every quad `{a} + (3-subset of those neighbors)`. Results are
/// deduplicated and sorted (bright-star quads first).
#[cfg(test)]
fn enumerate_distance_bounded_quads(
    n: usize,
    dist2: impl Fn(usize, usize) -> f64,
    radius2: f64,
    max_neighbors: usize,
) -> Vec<[usize; 4]> {
    use std::collections::HashSet;
    let mut set: HashSet<[usize; 4]> = HashSet::new();
    for a in 0..n {
        // Near stars (brightest first, since the caller sorted), capped.
        let mut nbrs: Vec<usize> = Vec::new();
        for b in 0..n {
            if b == a {
                continue;
            }
            if dist2(a, b) <= radius2 {
                nbrs.push(b);
                if nbrs.len() >= max_neighbors {
                    break;
                }
            }
        }
        // Quads = anchor + every 3-subset of its near stars.
        for i in 0..nbrs.len() {
            for j in (i + 1)..nbrs.len() {
                for k in (j + 1)..nbrs.len() {
                    let mut q = [a, nbrs[i], nbrs[j], nbrs[k]];
                    q.sort_unstable();
                    let _ = set.insert(q);
                }
            }
        }
    }
    let mut combos: Vec<[usize; 4]> = set.into_iter().collect();
    // Order by the DEEPEST member's brightness rank (members are ascending, so
    // that's `q[3]`): all-bright quads first, then progressively deeper stars.
    // Lexicographic order would instead drain the generation budget into every
    // combination containing star 0 before star 1 ever anchors a quad -- with a
    // large neighbor cap that starves all but the brightest few anchors.
    combos.sort_unstable_by_key(|q| (q[3], q[2], q[1], q[0]));
    combos
}

/// Generator for image quads from detected stars.
///
/// Two modes:
/// - **Local** (preferred, when a quad scale is known): only sets of four stars
///   that are *mutually close* -- all within `radius_px` of the brightest, the
///   pixel image of a catalog quad's diameter -- are emitted. This mirrors how the
///   index builds quads (within a `HEALPix` cell), so image and catalog quads
///   correspond; it also bounds the count (no `C(n,4)` blow-up) and, crucially,
///   solves *wide* fields, where global enumeration never reaches the per-cell
///   quads within budget.
/// - **Global** (fallback, no scale info): every `C(n,4)` combination,
///   brightest stars first. Fine for narrow fields (~one cell); the broken case for
///   wide ones.
#[derive(Debug)]
pub struct ImageQuadGenerator {
    /// Detected stars sorted by brightness (descending).
    stars: Vec<DetectedStar>,
    /// Number of stars considered (`min(stars.len(), max_stars)`).
    n: usize,
    /// Global mode: the next 4-index combination, or `None` when
    /// exhausted. `None` here in local mode.
    next_combo: Option<[usize; 4]>,
    /// Local mode: each star's near neighbors (see [`LocalQuads`]). `None` in
    /// global mode.
    local: Option<LocalQuads>,
}

/// Lazy enumeration of the local-mode quads: for each star, the quads made of
/// it and three of its brightest near neighbors, all-bright quads first,
/// without listing them all first. A solve usually succeeds on one of the first few quads, and a rich
/// field has hundreds of thousands, so listing them all up front would cost far
/// more than the solve itself.
///
/// The full list is ordered by each quad's faintest member, so it is produced
/// one faintest member `m` at a time: every quad whose faintest star is `m`,
/// sorted, then on to `m + 1`.
#[derive(Debug)]
struct LocalQuads {
    /// `nbrs[a]`: up to `max_neighbors` stars within the radius of star `a`,
    /// brightest first (ascending index).
    nbrs: Vec<Vec<usize>>,
    /// `anchored_by[b]`: every star `a` with `b` in `nbrs[a]`.
    anchored_by: Vec<Vec<usize>>,
    /// The next faintest member to expand.
    next_faintest: usize,
    /// Quads of the current faintest member, sorted, and a cursor into them.
    batch: Vec<[usize; 4]>,
    cursor: usize,
}

impl LocalQuads {
    fn new(stars: &[DetectedStar], radius_px: f64, max_neighbors: usize) -> Self {
        let n = stars.len();
        let radius2 = radius_px * radius_px;
        let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut anchored_by: Vec<Vec<usize>> = vec![Vec::new(); n];
        for a in 0..n {
            for b in 0..n {
                if nbrs[a].len() >= max_neighbors {
                    break;
                }
                if b == a {
                    continue;
                }
                let dx = stars[a].x - stars[b].x;
                let dy = stars[a].y - stars[b].y;
                if dx * dx + dy * dy <= radius2 {
                    nbrs[a].push(b);
                    anchored_by[b].push(a);
                }
            }
        }
        Self {
            nbrs,
            anchored_by,
            next_faintest: 0,
            batch: Vec::new(),
            cursor: 0,
        }
    }

    /// The next 4-index combination, or `None` when exhausted.
    fn next(&mut self) -> Option<[usize; 4]> {
        while self.cursor >= self.batch.len() {
            if self.next_faintest >= self.nbrs.len() {
                return None;
            }
            self.fill_batch(self.next_faintest);
            self.next_faintest += 1;
        }
        let q = self.batch[self.cursor];
        self.cursor += 1;
        Some(q)
    }

    /// Every quad whose faintest member is star `m`: a quad is `{a} + (3 of
    /// nbrs[a])` for some anchor `a`, so either `m` is the anchor and the other
    /// three come from its brighter neighbors, or a brighter star anchors it
    /// and `m` is one of that star's neighbors.
    fn fill_batch(&mut self, m: usize) {
        self.batch.clear();
        self.cursor = 0;
        // Anchor m: 3-subsets of its brighter neighbors (a prefix of the list,
        // which is in ascending order).
        let brighter = &self.nbrs[m][..self.nbrs[m].partition_point(|&b| b < m)];
        for i in 0..brighter.len() {
            for j in (i + 1)..brighter.len() {
                for k in (j + 1)..brighter.len() {
                    self.batch.push([brighter[i], brighter[j], brighter[k], m]);
                }
            }
        }
        // A brighter anchor a with m among its neighbors: a, m, and two more
        // of a's neighbors brighter than m.
        for &a in &self.anchored_by[m] {
            if a > m {
                continue;
            }
            let others = &self.nbrs[a][..self.nbrs[a].partition_point(|&b| b < m)];
            for i in 0..others.len() {
                for j in (i + 1)..others.len() {
                    let mut q = [a, others[i], others[j], m];
                    q[..3].sort_unstable();
                    self.batch.push(q);
                }
            }
        }
        self.batch.sort_unstable_by_key(|q| (q[2], q[1], q[0]));
        self.batch.dedup();
    }
}

impl ImageQuadGenerator {
    /// Create a global-mode generator (every `C(n,4)`). Use when no quad scale is
    /// available; prefer [`new_local`](Self::new_local) otherwise.
    #[must_use]
    pub fn new(mut stars: Vec<DetectedStar>, max_stars: usize) -> Self {
        Self::sort_and_truncate(&mut stars, max_stars);
        let n = stars.len();
        let next_combo = (n >= 4).then_some([0, 1, 2, 3]);
        Self {
            stars,
            n,
            next_combo,
            local: None,
        }
    }

    /// Create a local-mode generator: only quads whose four stars lie within
    /// `radius_px` of their brightest member (~ a catalog quad's diameter in
    /// pixels). `max_neighbors` caps how many near stars each anchor pairs with,
    /// mirroring the index's brightest-per-cell selection.
    #[must_use]
    pub fn new_local(
        mut stars: Vec<DetectedStar>,
        max_stars: usize,
        radius_px: f64,
        max_neighbors: usize,
    ) -> Self {
        Self::sort_and_truncate(&mut stars, max_stars);
        let local = LocalQuads::new(&stars, radius_px, max_neighbors);
        Self {
            n: stars.len(),
            stars,
            next_combo: None,
            local: Some(local),
        }
    }

    fn sort_and_truncate(stars: &mut Vec<DetectedStar>, max_stars: usize) {
        DetectedStar::sort_brightest_first(stars);
        if stars.len() > max_stars {
            stars.truncate(max_stars);
        }
    }

    /// Advance a strictly-increasing 4-index combination over `0..n` to the
    /// next one, or `None` when exhausted.
    ///
    /// The order is by faintest member first (colexicographic): every quad among
    /// the brightest `k` stars comes before any quad that uses star `k`. A
    /// search that stops early has then covered all quads of the brightest
    /// stars. Lexicographic order would instead spend the whole budget on quads
    /// containing the one or two brightest stars, which fails whenever those
    /// are saturated, blended or missing from the index.
    fn advance(mut c: [usize; 4], n: usize) -> Option<[usize; 4]> {
        for p in 0..4 {
            let limit = if p == 3 { n } else { c[p + 1] };
            if c[p] + 1 < limit {
                c[p] += 1;
                for (q, slot) in c.iter_mut().enumerate().take(p) {
                    *slot = q;
                }
                return Some(c);
            }
        }
        None
    }

    /// Generate the next quad, or `None` when exhausted. Combinations that
    /// form a degenerate quad are skipped.
    pub fn next_quad(&mut self) -> Option<ImageQuad> {
        // Local mode: walk the lazily enumerated combinations.
        while let Some(indices) = self.local.as_mut().and_then(LocalQuads::next) {
            if let Some(q) = self.try_quad(indices) {
                return Some(q);
            }
        }
        // Global mode: walk the combination cursor.
        while let Some(indices) = self.next_combo {
            self.next_combo = Self::advance(indices, self.n);
            if let Some(q) = self.try_quad(indices) {
                return Some(q);
            }
        }
        None
    }

    fn try_quad(&self, indices: [usize; 4]) -> Option<ImageQuad> {
        let stars = [
            self.stars[indices[0]],
            self.stars[indices[1]],
            self.stars[indices[2]],
            self.stars[indices[3]],
        ];
        ImageQuad::new(stars, indices).ok()
    }

    /// Get the number of detected stars.
    #[must_use]
    pub fn num_stars(&self) -> usize {
        self.stars.len()
    }
}

/// Near-neighbors per anchor for image-side quad generation. The *builder*
/// pairs each anchor with its 12 brightest stars within a quad diameter, at the
/// tier's own density; the
/// image list carries ~2x that density (the uniformization slack) plus
/// non-catalog contaminants, so covering the same *angular* neighborhood --
/// and with it the tier's widest quads, whose companions rank ~20th-40th
/// nearest at image density -- needs a proportionally larger count.
const IMAGE_MAX_NEIGHBORS: usize = 30;

/// Where one run of image quads comes from.
#[derive(Debug, Clone, Copy)]
enum QuadSource {
    /// Every 4-star combination of the brightest `max_stars` (no scale known).
    Global { max_stars: usize },
    /// Local quads over the field uniformized to one tier grid.
    Grid {
        /// Side of the tier's uniformization cell, arcsec (0 = do not uniformize).
        cell_arcsec: f64,
        /// Pixel scale used to size the grid, arcsec/px.
        pixel_scale: f64,
        /// Stars kept per grid cell.
        keep_per_cell: usize,
        /// Neighbor radius for local quads, pixels.
        radius_px: f64,
    },
}

/// The image quads of one solve, generated on demand and kept, in a fixed
/// order: each source in turn, up to `per_source` quads from it, up to `budget`
/// in total. Searching reads them in chunks; a second pass rereads the ones
/// already made. The sequence is the same however far it is read, so stopping
/// early changes nothing about what a search finds.
#[derive(Debug)]
pub(crate) struct ImageQuadPool<'a> {
    field: &'a DetectedField,
    sources: Vec<QuadSource>,
    next_source: usize,
    current: Option<ImageQuadGenerator>,
    from_current: usize,
    per_source: usize,
    budget: usize,
    quads: Vec<ImageQuad>,
}

impl<'a> ImageQuadPool<'a> {
    fn new(
        field: &'a DetectedField,
        sources: Vec<QuadSource>,
        per_source: usize,
        budget: usize,
    ) -> Self {
        Self {
            field,
            sources,
            next_source: 0,
            current: None,
            from_current: 0,
            per_source,
            budget,
            quads: Vec::new(),
        }
    }

    /// Number of quads generated so far.
    pub(crate) fn generated(&self) -> usize {
        self.quads.len()
    }

    /// Start the generator of one source.
    fn open(&self, source: QuadSource) -> ImageQuadGenerator {
        match source {
            QuadSource::Global { max_stars } => {
                ImageQuadGenerator::new(self.field.stars.clone(), max_stars)
            }
            QuadSource::Grid {
                cell_arcsec,
                pixel_scale,
                keep_per_cell,
                radius_px,
            } => {
                let uniform = if cell_arcsec > 0.0 {
                    uniformize_field(
                        &self.field.stars,
                        self.field.width,
                        self.field.height,
                        cell_arcsec,
                        pixel_scale,
                        keep_per_cell,
                    )
                } else {
                    self.field.stars.clone()
                };
                let n = uniform.len();
                ImageQuadGenerator::new_local(uniform, n, radius_px, IMAGE_MAX_NEIGHBORS)
            }
        }
    }

    /// Generate until `len` quads exist, the budget is spent, or every source
    /// is exhausted.
    fn fill_to(&mut self, len: usize) {
        let target = len.min(self.budget);
        while self.quads.len() < target {
            if self.current.is_none() {
                let Some(&source) = self.sources.get(self.next_source) else {
                    return;
                };
                self.next_source += 1;
                self.current = Some(self.open(source));
                self.from_current = 0;
            }
            let next = if self.from_current < self.per_source {
                self.current
                    .as_mut()
                    .and_then(ImageQuadGenerator::next_quad)
            } else {
                None
            };
            match next {
                Some(quad) => {
                    self.quads.push(quad);
                    self.from_current += 1;
                }
                None => self.current = None,
            }
        }
    }

    /// Quads `start..start + size` of the sequence (fewer at its end, none past
    /// it).
    pub(crate) fn chunk(&mut self, start: usize, size: usize) -> &[ImageQuad] {
        self.fill_to(start + size);
        let end = (start + size).min(self.quads.len());
        &self.quads[start.min(end)..end]
    }
}

impl<'a> ImageQuadPool<'a> {
    /// The image quads for a solve over `indices_to_search` -- uniformized per
    /// tier grid and generated on demand.
    ///
    /// With a scale hint, the field is uniformized to brightest-per-HEALPix-cell to
    /// mirror how the index selected stars. A single grid can't serve every case:
    /// a *coarse* grid keeps only the few bright, widely-spaced stars (right for a
    /// deep survey frame, whose fainter detections aren't in the catalog), while a
    /// *fine* grid keeps many stars (right for a dense field that needs the
    /// redundancy). The selected index spans several scale tiers, each with its own
    /// grid -- so we uniformize and generate at **every** distinct tier grid and pool
    /// the quads. The pool then covers all scales, and depends only on *which*
    /// tiers are present, not on their order. Without a scale hint, falls back
    /// to one global pass.
    pub(crate) fn for_indices(
        field: &'a DetectedField,
        indices_to_search: &[&LoadedIndex],
        config: &QueryConfig,
    ) -> PlatersResult<Self> {
        // Adaptive quad budget. Generation order is brightness-local, so the rank
        // of the *true* quad grows with how many stars compete to anchor quads: a
        // sparse field surfaces it within a few thousand draws, while a rich
        // deep-survey frame can bury it past 100k. Scale the budget with the
        // participating star count, with a floor so tiny fields still get enough
        // draws, and clamp to `max_quads_to_try` (the ceiling) so a dense field
        // can't blow up runtime.
        const QUADS_PER_STAR: usize = 1500;
        const MIN_QUAD_BUDGET: usize = 50_000;
        let ceiling = config.max_quads_to_try;
        let budget =
            (field.stars.len() * QUADS_PER_STAR).clamp(MIN_QUAD_BUDGET.min(ceiling), ceiling);

        let Some(ref scale_range) = config.scale_hint else {
            // No scale: one global pass, truncated to `max_stars_for_quads`.
            return Ok(Self::new(
                field,
                vec![QuadSource::Global {
                    max_stars: config.max_stars_for_quads,
                }],
                budget,
                budget,
            ));
        };

        let pixel_scale = f64::midpoint(
            scale_range.min_arcsec_per_pixel,
            scale_range.max_arcsec_per_pixel,
        );

        // Distinct tier grids (depth, stars_per_cell) with each grid's own
        // widest quad diameter, order-independent. The generation radius must be
        // TIER-LOCAL, mirroring the builder: with one global (widest-tier)
        // radius, the brightness-capped neighbor list of every anchor fills
        // with far-but-bright stars and a fine tier's genuinely local quads
        // become unreachable.
        let mut grids: Vec<(u8, usize, f64)> = Vec::new();
        for index in indices_to_search {
            let key = (index.healpix_depth, index.stars_per_cell);
            let diam = index.diameter_range.1;
            match grids.iter_mut().find(|(d, s, _)| (*d, *s) == key) {
                Some((_, _, max_diam)) => *max_diam = max_diam.max(diam),
                None => grids.push((key.0, key.1, diam)),
            }
        }
        grids.sort_unstable_by_key(|&(d, s, _)| (d, s));
        if !grids.iter().any(|&(_, _, diam)| diam > 0.0) {
            return Err(Error::InsufficientData(
                "No valid quads could be generated from detected stars".to_string(),
            ));
        }
        let per_grid = (budget / grids.len().max(1)).max(1);

        let mut sources = Vec::new();
        for &(depth, stars_per_cell, max_diam_deg) in &grids {
            let radius_px = (max_diam_deg * 3600.0 / pixel_scale) * 1.2;
            if radius_px <= 0.0 {
                continue;
            }
            let cell_arcsec = cell_area_deg2(depth).sqrt() * 3600.0;
            // Keep 2x the index's per-cell count: the image's brightness ordering
            // is in the *detector's* band, the index's in catalog G, and in a
            // crowded cell (many stars within the band-difference scatter) the
            // per-cell winners diverge -- the index's choices must survive the
            // reshuffle or no shared quad exists. High-airmass survey frames at
            // low galactic latitude are the worst case (extinction reorders by
            // up to a magnitude).
            sources.push(QuadSource::Grid {
                cell_arcsec,
                pixel_scale,
                keep_per_cell: stars_per_cell * 2,
                radius_px,
            });
        }
        info!(
            "Image quads pooled over {} tier grid(s), budget {} for {} stars",
            sources.len(),
            budget,
            field.stars.len()
        );
        Ok(Self::new(field, sources, per_grid, budget))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lazy local generator yields exactly the sequence the eager
    /// enumeration does -- same quads, same order.
    #[test]
    fn lazy_local_quads_match_eager_enumeration() {
        let mut state = 99_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for (n, radius, cap) in [
            (5, 2000.0, 30),
            (40, 300.0, 30),
            (60, 600.0, 8),
            (90, 150.0, 30),
        ] {
            let mut stars: Vec<DetectedStar> = (0..n)
                .map(|i| {
                    DetectedStar::new(1000.0 * next(), 1000.0 * next(), 1e6 / f64::from(i + 1))
                })
                .collect();
            DetectedStar::sort_brightest_first(&mut stars);
            let eager = enumerate_distance_bounded_quads(
                stars.len(),
                |a, b| {
                    let dx = stars[a].x - stars[b].x;
                    let dy = stars[a].y - stars[b].y;
                    dx * dx + dy * dy
                },
                radius * radius,
                cap,
            );
            let mut lazy = LocalQuads::new(&stars, radius, cap);
            let mut got = Vec::new();
            while let Some(q) = lazy.next() {
                got.push(q);
            }
            assert!(!eager.is_empty(), "case n={n} should produce quads");
            assert_eq!(got, eager, "n={n} radius={radius} cap={cap}");
        }
    }

    /// Uniformization keeps the brightest `stars_per_cell` per grid bin and
    /// drops the rest, so a bin crowded with faint stars can't dominate.
    #[test]
    fn test_uniformize_field_keeps_brightest_per_bin() {
        // 1000x1000 image; cell 250 arcsec at 1 arcsec/px = 250 px -> 4x4 grid.
        // Put 5 stars in the top-left bin (0..250, 0..250) with varying flux,
        // and 1 star in a far bin.
        let mut stars = vec![
            DetectedStar::new(10.0, 10.0, 100.0),
            DetectedStar::new(20.0, 20.0, 500.0), // brightest in bin
            DetectedStar::new(30.0, 30.0, 50.0),
            DetectedStar::new(40.0, 40.0, 300.0),
            DetectedStar::new(50.0, 50.0, 10.0), // faintest, should be dropped
            DetectedStar::new(900.0, 900.0, 5.0), // lone star in another bin
        ];

        // Keep top 3 per bin.
        let out = uniformize_field(&stars, 1000, 1000, 250.0, 1.0, 3);

        // Top-left bin had 5 -> keep 3 brightest (500, 300, 100); the lone star
        // in its own bin survives. Total 4.
        assert_eq!(out.len(), 4, "got {out:?}");
        // The two faintest in the crowded bin (50, 10) must be gone.
        assert!(!out.iter().any(|s| s.flux == 50.0));
        assert!(!out.iter().any(|s| s.flux == 10.0));
        // The lone faint star (5.0) survives -- it's alone in its bin.
        assert!(out.iter().any(|s| s.flux == 5.0));
        // Output is brightest-first.
        assert!(out.windows(2).all(|w| w[0].flux >= w[1].flux));

        // A 1x1 grid (cell larger than the image) is a no-op.
        stars.truncate(6);
        let nop = uniformize_field(&stars, 1000, 1000, 1_000_000.0, 1.0, 3);
        assert_eq!(nop.len(), stars.len());
    }

    #[test]
    fn test_scale_range_from_nominal() {
        let range = ScaleRange::from_nominal(0.39, 0.05);
        assert!((range.min_arcsec_per_pixel - 0.3705).abs() < 1e-12);
        assert!((range.max_arcsec_per_pixel - 0.4095).abs() < 1e-12);
    }

    #[test]
    fn test_scale_range_from_fov() {
        // SDSS-like: 13.4' x 9.8', 2048 x 1489 pixels
        let range = ScaleRange::from_fov(0.224, 0.164, 2048, 1489, 0.05);

        // Should be around 0.396 arcsec/pixel
        assert!(range.min_arcsec_per_pixel < 0.40);
        assert!(range.max_arcsec_per_pixel > 0.39);
    }

    #[test]
    fn test_image_quad_generator() {
        let stars = vec![
            DetectedStar::new(100.0, 100.0, 1000.0),
            DetectedStar::new(200.0, 100.0, 900.0),
            DetectedStar::new(100.0, 200.0, 800.0),
            DetectedStar::new(200.0, 200.0, 700.0),
            DetectedStar::new(150.0, 150.0, 600.0),
        ];

        let mut generator = ImageQuadGenerator::new(stars, 5);
        assert_eq!(generator.num_stars(), 5);

        // Should generate at least one quad
        let quad_result = generator.next_quad();
        assert!(quad_result.is_some());

        if let Some(quad) = quad_result {
            // Quad should have 4 stars
            assert_eq!(quad.stars.len(), 4);
            assert_eq!(quad.star_indices.len(), 4);

            // Hash code should be valid (components in [0, 1])
            assert!(quad.hash_code.components[0] >= 0.0 && quad.hash_code.components[0] <= 1.0);
        }
    }

    /// The resumable cursor must enumerate exactly the C(n,4) unique
    /// 4-combinations, each strictly increasing, faintest member first, with
    /// no repeats.
    #[test]
    fn test_quad_generator_enumerates_all_combinations() {
        // 8 collinear-free stars on a jittered grid so quads are non-degenerate.
        let stars: Vec<DetectedStar> = (0..8)
            .map(|i| {
                let f = f64::from(i);
                let x = 100.0 + f64::from(i % 4) * 130.0 + f * 3.0;
                let y = 100.0 + f64::from(i / 4) * 170.0 + f * 5.0;
                DetectedStar::new(x, y, 1000.0 - f)
            })
            .collect();

        let mut g = ImageQuadGenerator::new(stars, 8);
        let mut combos = Vec::new();
        while let Some(q) = g.next_quad() {
            combos.push(q.star_indices);
        }

        // Every emitted combo is strictly increasing.
        for c in &combos {
            assert!(
                c[0] < c[1] && c[1] < c[2] && c[2] < c[3],
                "not increasing: {c:?}"
            );
        }
        // Ordered by faintest member first, then the next faintest, and so on
        // (no repeats).
        let key = |c: &[usize; 4]| [c[3], c[2], c[1], c[0]];
        for w in combos.windows(2) {
            assert!(
                key(&w[0]) < key(&w[1]),
                "out of order or repeated: {:?} !< {:?}",
                w[0],
                w[1]
            );
        }
        // Exactly C(8,4) = 70 combinations (no quad is degenerate here).
        assert_eq!(combos.len(), 70, "expected C(8,4)=70, got {}", combos.len());
    }

    #[test]
    fn test_query_config_default() {
        let config = QueryConfig::default();
        assert!(config.scale_hint.is_none());
        assert_eq!(config.max_stars_for_quads, 50);
        assert_eq!(config.hash_code_tolerance, 0.01);
    }
}
