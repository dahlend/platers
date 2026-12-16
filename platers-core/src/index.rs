//! Index loading and matching for plate solving queries.
//!
//! This module handles:
//! - Loading serialized indices from disk
//! - Filtering indices by scale range
//! - Matching image quads to catalog quads
//! - Managing multi-scale index sets

use crate::{
    errors::PlatersResult, flatindex::FlatCodeIndex, geometry::HashCode, query::ScaleRange,
    types::Star,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Usable quad diameter as a fraction of the image's short side -- the **wide** window
/// that decides which tiers a solve may search at all. A quad smaller than
/// `F_LO` of the frame is noise-dominated; one larger than `F_HI` rarely fits
/// in the frame. A solve tries the narrower *primary* window first
/// ([`PRIMARY_QUAD_FRACTION_LO`]) and only falls back to every tier in this
/// one, so a generous `F_HI` costs nothing on a normal solve and rescues
/// star-poor fields, where the only four stars available are far apart.
const QUAD_FRACTION_LO: f64 = 0.15;
const QUAD_FRACTION_HI: f64 = 0.70;

/// Does a quad-diameter band `(d_lo, d_hi)` degrees produce usefully-sized quads
/// for an image whose short side is `short_side_px` pixels, at some pixel scale
/// in `scale` arcsec/px?
///
/// A quad of angular diameter `D` spans `D_arcsec / s` pixels, i.e. a fraction
/// `(D_arcsec / s) / W` of the short side `W`. Requiring that fraction to lie
/// in `[F_LO, F_HI]` gives, for the band, a pixel-scale range
/// `[d_lo*3600 / (F_HI*W), d_hi*3600 / (F_LO*W)]`; the band matches if that
/// overlaps the requested `scale`.
#[must_use]
pub fn band_matches_image(d_lo: f64, d_hi: f64, short_side_px: usize, scale: &ScaleRange) -> bool {
    if short_side_px == 0 {
        return true;
    }
    let w = short_side_px as f64;
    let band_s_lo = d_lo * 3600.0 / (QUAD_FRACTION_HI * w);
    let band_s_hi = d_hi * 3600.0 / (QUAD_FRACTION_LO * w);
    band_s_lo <= scale.max_arcsec_per_pixel && band_s_hi >= scale.min_arcsec_per_pixel
}

/// **Primary** quad-size window, as a fraction of the field's short side: a
/// tier is primary for a field when its *largest* quad spans more than `LO` and
/// at most `HI` of that side. The window is a factor of two wide and tiers step
/// by sqrt(2), so a field has exactly two primary tiers. They are the coarsest
/// tiers whose quads still fit in the frame, so they hold the fewest, brightest
/// stars per field -- the ones a solve should try first. Indices are built to
/// match: each tier's star and quad density is set for the fields it is primary
/// for.
pub const PRIMARY_QUAD_FRACTION_LO: f64 = 0.3;
/// Upper edge of the primary window; see [`PRIMARY_QUAD_FRACTION_LO`].
pub const PRIMARY_QUAD_FRACTION_HI: f64 = 0.6;

/// Relative slack on the primary window's edges (absorbs float rounding).
const PRIMARY_EDGE_SLACK: f64 = 1e-6;

/// Is a tier whose largest quad is `d_hi` degrees **primary** for a field whose
/// short side is `field_side_deg` degrees? See [`PRIMARY_QUAD_FRACTION_LO`].
#[must_use]
pub fn band_is_primary_for_width(d_hi: f64, field_side_deg: f64) -> bool {
    // Both edges carry the same small slack, so a tier that sits exactly on an
    // edge (a 6 arcmin tier and a 10 arcmin field) is decided the same way
    // whatever the rounding, and the window still holds exactly two tiers.
    let side = field_side_deg * (1.0 + PRIMARY_EDGE_SLACK);
    d_hi > PRIMARY_QUAD_FRACTION_LO * side && d_hi <= PRIMARY_QUAD_FRACTION_HI * side
}

/// Is a tier whose largest quad is `d_hi` degrees **primary** for an image whose
/// short side is `short_side_px` pixels, at some pixel scale in `scale`
/// (arcsec/px)? With an exact scale this selects two adjacent tiers; a scale
/// *range* selects every tier that is primary somewhere in the range.
#[must_use]
pub fn band_is_primary(d_hi: f64, short_side_px: usize, scale: &ScaleRange) -> bool {
    if short_side_px == 0 {
        return true;
    }
    let side = short_side_px as f64 * (1.0 + PRIMARY_EDGE_SLACK);
    // The tier is primary at pixel scales in [s_lo, s_hi).
    let s_lo = d_hi * 3600.0 / (PRIMARY_QUAD_FRACTION_HI * side);
    let s_hi = d_hi * 3600.0 / (PRIMARY_QUAD_FRACTION_LO * side);
    s_lo <= scale.max_arcsec_per_pixel && s_hi > scale.min_arcsec_per_pixel
}

/// A loaded index ready for querying -- a thin view over an mmap'd `.qidx` file.
/// The catalog stars and quads are *not* copied into owned vectors; they are read
/// straight out of the mmap via the accessors ([`star`](Self::star),
/// [`quad`](Self::quad)) and the pre-sorted quad/star trees are searched in
/// place.
#[derive(Debug, Clone)]
pub struct LoadedIndex {
    /// Path to the index file
    pub path: PathBuf,

    /// `HEALPix` depth of the build grid.
    pub healpix_depth: u8,

    /// Brightest-per-cell cap used at build time.
    pub stars_per_cell: usize,

    /// Quad diameter range (degrees)
    pub diameter_range: (f64, f64),

    /// mmap'd, pre-sorted quad + star backing (`.qidx`) -- the sole storage. Quad
    /// matching and the catalog spatial queries search it in place; the accessors
    /// reconstruct `Star`/`CatalogQuad` on demand without owning a copy.
    flat: Arc<FlatCodeIndex>,
}

impl LoadedIndex {
    /// Open a `.qidx` index file. Opening is just the mmap plus a header check
    /// -- no tree construction and no copy; quad matching and the catalog
    /// spatial queries run over the mapped, pre-built trees.
    ///
    /// # Errors
    /// Returns an error if the file cannot be opened/mapped or is not a valid
    /// `.qidx`.
    pub fn open<P: AsRef<Path>>(path: P) -> PlatersResult<Self> {
        let path = path.as_ref();
        let flat = Arc::new(FlatCodeIndex::open(path)?);
        Ok(Self {
            path: path.to_path_buf(),
            healpix_depth: flat.healpix_depth,
            stars_per_cell: flat.stars_per_cell,
            diameter_range: flat.diameter_range,
            flat,
        })
    }

    /// The mmap'd, pre-sorted `.qidx` backing -- quad matching and the catalog
    /// spatial queries (`nearest`/`stars_near`) run over its mapped, pre-built
    /// trees.
    #[must_use]
    pub(crate) fn flat(&self) -> &Arc<FlatCodeIndex> {
        &self.flat
    }

    /// Number of catalog stars in this index.
    #[must_use]
    pub fn num_stars(&self) -> usize {
        self.flat.num_stars()
    }

    /// Number of quads in this index.
    #[must_use]
    pub fn num_quads(&self) -> usize {
        self.flat.num_quads()
    }

    /// Force this index's mapping resident (see `FlatCodeIndex::prefault`).
    /// Returns the mapping size in bytes.
    #[must_use]
    pub fn prefault(&self) -> usize {
        self.flat.prefault()
    }

    /// Catalog star `i` (original star order), read from the mmap.
    #[must_use]
    pub fn star(&self, i: usize) -> Star {
        self.flat.star(i)
    }

    /// Quad `i` (star indices + hash code), read from the mmap.
    #[must_use]
    pub fn quad(&self, i: usize) -> CatalogQuad {
        CatalogQuad {
            star_indices: self.flat.quad_star_indices(i),
            hash_code: self.flat.quad_hash(i),
        }
    }

    /// The field sizes (short side, degrees) this tier is **primary** for: those
    /// its largest quad spans 60% down to 30% of.
    #[must_use]
    pub fn primary_field_range_deg(&self) -> (f64, f64) {
        (
            self.diameter_range.1 / PRIMARY_QUAD_FRACTION_HI,
            self.diameter_range.1 / PRIMARY_QUAD_FRACTION_LO,
        )
    }

    /// The quads within `tolerance` of a hash code as `(hash distance, quad
    /// index)` pairs, without reading their stars. A blind search's tolerance
    /// ball can hold thousands of quads of which the solver keeps a handful, so
    /// it selects on these pairs and calls [`quad_stars`](Self::quad_stars) only
    /// for the ones it keeps.
    #[must_use]
    pub fn matching_quad_ids(&self, hash_code: &HashCode, tolerance: f64) -> Vec<(f64, usize)> {
        let num_stars = self.num_stars();
        let mut ids = self.flat.search(&hash_code.components, tolerance);
        // A corrupt index file could carry star ids past the catalog; skip such
        // quads rather than indexing out of bounds.
        ids.retain(|&(_, idx)| {
            self.flat
                .quad_star_indices(idx)
                .iter()
                .all(|&si| si < num_stars)
        });
        ids
    }

    /// The four catalog stars of quad `quad_idx`.
    #[must_use]
    pub fn quad_stars(&self, quad_idx: usize) -> [Star; 4] {
        self.flat
            .quad_star_indices(quad_idx)
            .map(|si| self.flat.star(si))
    }

    /// The mean direction of a matched quad's four stars as a unit vector (for
    /// the position-cone test), for a quad returned by
    /// [`matching_quad_ids`](Self::matching_quad_ids).
    #[must_use]
    pub(crate) fn quad_centroid(&self, quad_idx: usize) -> [f64; 3] {
        self.flat.quad_centroid(quad_idx)
    }
}

/// A quad from a catalog.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct CatalogQuad {
    /// Indices of the four stars in the catalog
    pub star_indices: [usize; 4],

    /// Hash code for this quad
    pub hash_code: HashCode,
}

/// Multi-scale index set for efficient querying.
#[derive(Debug, Clone)]
pub struct IndexSet {
    /// All loaded indices
    indices: Vec<LoadedIndex>,
}

impl IndexSet {
    /// Create a new empty index set.
    #[must_use]
    pub fn new() -> Self {
        Self {
            indices: Vec::new(),
        }
    }

    /// Add an index to the set.
    pub fn add(&mut self, index: LoadedIndex) {
        self.indices.push(index);
    }

    /// Load every `.qidx` index file in a directory into one set. Opening a
    /// file only maps it; pages are read as a solve touches them.
    ///
    /// # Errors
    /// Returns an error if the directory cannot be read or a `.qidx` file fails to
    /// open.
    pub fn load_from_directory<P: AsRef<Path>>(dir: P) -> PlatersResult<Self> {
        let dir = dir.as_ref();
        let mut set = Self::new();

        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().and_then(std::ffi::OsStr::to_str) == Some("qidx") {
                set.add(LoadedIndex::open(&path)?);
            }
        }

        set.indices
            .sort_by(|a, b| a.diameter_range.0.total_cmp(&b.diameter_range.0));
        Ok(set)
    }

    /// Select the tiers for a solve by **field fit**: the band's angular quad
    /// diameter against the image's short side and pixel-scale hint (see
    /// [`band_matches_image`]). With no scale hint every tier is returned.
    #[must_use]
    pub fn select_for(
        &self,
        short_side_px: usize,
        scale_range: Option<&ScaleRange>,
    ) -> Vec<&LoadedIndex> {
        self.indices
            .iter()
            .filter(|idx| {
                scale_range.is_none_or(|sr| {
                    band_matches_image(
                        idx.diameter_range.0,
                        idx.diameter_range.1,
                        short_side_px,
                        sr,
                    )
                })
            })
            .collect()
    }

    /// Every loaded index, finest tier first.
    #[must_use]
    pub fn all_indices(&self) -> &[LoadedIndex] {
        &self.indices
    }

    /// Get the number of indices in this set.
    #[must_use]
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    /// Pre-fault every loaded index so the whole working set is resident before
    /// serving (uniform query latency from the first request). Returns the total
    /// bytes touched.
    pub fn prefault(&self) -> usize {
        self.indices.iter().map(LoadedIndex::prefault).sum()
    }

    /// Check if the set is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

impl Default for IndexSet {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_index_set_creation() {
        let set = IndexSet::new();
        assert_eq!(set.len(), 0);
        assert!(set.is_empty());
    }

    #[test]
    fn primary_window_selects_two_adjacent_tiers() {
        // The sqrt(2) ladder from 3 arcmin: largest quads of 4.24, 6, 8.49, ...
        let d_hi: Vec<f64> = (1..=9)
            .map(|k| 3.0 / 60.0 * std::f64::consts::SQRT_2.powi(k))
            .collect();
        for width_arcmin in [7.5, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 100.0] {
            let width = width_arcmin / 60.0;
            let picked: Vec<usize> = (0..d_hi.len())
                .filter(|&k| band_is_primary_for_width(d_hi[k], width))
                .collect();
            assert!(
                (1..=2).contains(&picked.len()),
                "{width_arcmin}': picked {picked:?}"
            );
            if picked.len() == 2 {
                assert_eq!(picked[1], picked[0] + 1, "tiers must be adjacent");
            }
            // The pixel form agrees at an exact scale, and every primary tier
            // is also selected by the wide window.
            let px = 2000_usize;
            let s = width * 3600.0 / px as f64;
            for (k, &hi) in d_hi.iter().enumerate() {
                let exact = ScaleRange::from_nominal(s, 0.0);
                let primary = band_is_primary(hi, px, &exact);
                assert_eq!(primary, picked.contains(&k));
                if primary {
                    let d_lo = hi / std::f64::consts::SQRT_2;
                    assert!(band_matches_image(d_lo, hi, px, &exact));
                }
            }
        }
        // 10 arcmin -> the 4.24 and 6.0 arcmin tiers; 20 arcmin -> 8.49 and 12.
        assert!(band_is_primary_for_width(d_hi[0], 10.0 / 60.0));
        assert!(band_is_primary_for_width(d_hi[1], 10.0 / 60.0));
        assert!(!band_is_primary_for_width(d_hi[2], 10.0 / 60.0));
        assert!(band_is_primary_for_width(d_hi[2], 20.0 / 60.0));
        assert!(band_is_primary_for_width(d_hi[3], 20.0 / 60.0));
    }
}
