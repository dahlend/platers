//! High-level plate solving query API.
//!
//! This module provides the main entry point for plate solving queries,
//! orchestrating all the components:
//! - Image quad generation
//! - Index loading and filtering
//! - Quad matching
//! - WCS hypothesis generation
//! - Optional iterative refinement for improved accuracy

use crate::{
    catalog_index::CatalogIndex,
    errors::{Error, PlatersResult},
    geometry::{
        chord_sq_for_angle, compute_hash_code_pixels_with_permutation,
        compute_hash_code_sky_with_permutation,
    },
    index::{band_is_primary, IndexSet, LoadedIndex},
    query::{ImageQuad, ImageQuadPool, QueryConfig, ScaleRange},
    refinement::{IterativeRefiner, RefinementConfig, RefinementResult},
    types::{DetectedField, DetectedStar, PixelCoord, SkyCoord, Star},
    verification::{VerificationConfig, VerificationResult, Verifier},
    wcs::WcsHypothesis,
};
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Mutex,
};
use tracing::{debug, info};

/// Log-odds at which we stop searching: 20.0 ~ e^20 ~ 5x10^8 Bayes factor.
const EARLY_TERMINATION_THRESHOLD: f64 = 20.0;
/// Reject hypotheses implying an unrealistically small pixel scale (arcsec/px).
const MIN_REALISTIC_SCALE: f64 = 0.01;
/// Reject hypotheses implying an unrealistically large pixel scale (arcsec/px).
const MAX_REALISTIC_SCALE: f64 = 20.0;
/// Most hypotheses the primary-tier pass of a scale-hinted solve may verify
/// before the search widens to every tier matching the scale.
const PRIMARY_PASS_HYPOTHESES: usize = 20_000;
/// Most image quads processed per interleaved match+verify chunk. Balances
/// early-exit latency (smaller = stop sooner) against per-chunk overhead.
const INTERLEAVE_CHUNK: usize = 256;
/// Size of the first chunk; each later chunk doubles, up to
/// [`INTERLEAVE_CHUNK`]. Every quad of a chunk is matched against the index
/// before any is verified, and one match against a large all-sky index costs
/// far more than generating the quad, so a field that solves on its first few
/// quads should not pay for a full chunk. Chunk boundaries do not change which
/// candidate wins -- that is always the first, in quad order, to pass.
const INTERLEAVE_CHUNK_START: usize = 8;
/// Cap on catalog-quad candidates kept per image quad (closest by hash
/// distance). See the selectivity note in `chunk_candidates`.
const MAX_MATCHES_PER_QUAD: usize = 16;

/// A candidate image-quad <-> catalog-quad correspondence awaiting verification.
#[derive(Debug, Clone)]
struct CandidateMatch {
    image_coords: [PixelCoord; 4],
    catalog_coords: [SkyCoord; 4],
}

/// The result of the interleaved match+verify search ([`PlateSolver::search_chunked`]):
/// the best verified hypothesis plus the counts needed to assemble the `SolveResult`.
struct SearchOutcome {
    num_hypotheses_tested: usize,
    num_quads_matched: usize,
    best_log_odds: f64,
    best_result: Option<VerificationResult>,
}

/// Result of a plate solving query.
#[non_exhaustive]
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct SolveResult {
    /// Best WCS solution found (after refinement if enabled)
    pub wcs: WcsHypothesis,

    /// Verification result for the best solution
    pub verification: VerificationResult,

    /// Number of hypotheses tested
    pub num_hypotheses_tested: usize,

    /// Number of quads matched
    pub num_quads_matched: usize,

    /// Number of image quads generated
    pub num_image_quads: usize,

    /// Paths of the index files used for matching
    pub indices_used: Vec<PathBuf>,

    /// Whether a solution was found
    pub solved: bool,

    /// Refinement result (if refinement was performed)
    pub refinement: Option<RefinementResult>,
}

/// Explain why no index was selected: what quad sizes the field needs and what
/// the loaded indices hold.
fn no_matching_index_message(
    field: &DetectedField,
    scale_range: Option<&ScaleRange>,
    index_set: &IndexSet,
) -> String {
    let Some(scale) = scale_range else {
        return "No indices are loaded".to_string();
    };
    let (s_lo, s_hi) = (scale.min_arcsec_per_pixel, scale.max_arcsec_per_pixel);
    let short_side = field.width.min(field.height) as f64;
    let side_lo = short_side * s_lo / 60.0;
    let side_hi = short_side * s_hi / 60.0;
    let mut bands: Vec<(f64, f64)> = index_set
        .all_indices()
        .iter()
        .map(|i| (i.diameter_range.0 * 60.0, i.diameter_range.1 * 60.0))
        .collect();
    bands.sort_by(|a, b| a.0.total_cmp(&b.0));
    bands.dedup();
    let have = if bands.is_empty() {
        "no index files were found for this field".to_string()
    } else {
        let list: Vec<String> = bands
            .iter()
            .map(|(lo, hi)| format!("{lo:.1}-{hi:.1}'"))
            .collect();
        format!("the loaded indices hold quads of {}", list.join(", "))
    };
    format!(
        "No indices match the scale range: a field {side_lo:.1}-{side_hi:.1}' across (short side) \
         is best served by index tiers whose largest quad is {:.1}-{:.1}', but {have}",
        crate::index::PRIMARY_QUAD_FRACTION_LO * side_lo,
        crate::index::PRIMARY_QUAD_FRACTION_HI * side_hi,
    )
}

/// Whether verification result `a` is a better solution than `b`: one that
/// passes the acceptance threshold beats one that does not, then the higher
/// log-odds wins.
fn outranks(a: &VerificationResult, b: &VerificationResult) -> bool {
    (a.passes_threshold, a.log_odds) > (b.passes_threshold, b.log_odds)
}

/// High-level plate solver.
#[derive(Debug)]
pub struct PlateSolver {
    /// Set of indices to query
    index_set: IndexSet,

    /// Query configuration
    config: QueryConfig,

    /// Verification configuration
    verification_config: VerificationConfig,
}

impl PlateSolver {
    /// Create a new plate solver with the given index set and configuration.
    #[must_use]
    pub fn new(index_set: IndexSet, config: QueryConfig) -> Self {
        Self {
            index_set,
            config,
            verification_config: VerificationConfig::default(),
        }
    }

    /// Create a new plate solver with custom verification config.
    #[must_use]
    pub fn with_verification(
        index_set: IndexSet,
        config: QueryConfig,
        verification_config: VerificationConfig,
    ) -> Self {
        Self {
            index_set,
            config,
            verification_config,
        }
    }

    /// Coarse solve only (Stage 1): quad matching + verification, returning the
    /// best hypothesis with its WCS re-anchored to the image center.
    ///
    /// This is the fast "good first guess" -- accurate scale/rotation and an
    /// image-centered field position, but no multi-star refinement. Most callers
    /// want [`solve`](Self::solve), which runs this and then refines. Use
    /// `solve_coarse` when you specifically want the unrefined pose (e.g. to
    /// measure coarse accuracy, or as a seed for custom refinement).
    ///
    /// Steps:
    /// 1. Generate quads from detected stars
    /// 2. Filter indices by scale (if scale hint provided)
    /// 3. Match image quads to catalog quads
    /// 4. Generate + verify WCS hypotheses, keep the best
    ///
    /// # Errors
    /// Returns an error if no solution can be found or if there are I/O errors.
    pub fn solve_coarse(&self, field: &DetectedField) -> PlatersResult<SolveResult> {
        // Stage 1 -- index selection. Derive the scale/cone filters and pick the
        // tiers to search.
        let scale_range = self.config.scale_hint.as_ref();
        if let Some(sr) = scale_range {
            info!(
                "Using scale hint: {:.4} - {:.4} arcsec/pixel",
                sr.min_arcsec_per_pixel, sr.max_arcsec_per_pixel
            );
        }
        let cone = self.position_cone(field);
        let index_set = &self.index_set;
        let short_side = field.width.min(field.height);
        let indices_to_search: Vec<&LoadedIndex> = index_set.select_for(short_side, scale_range);

        info!(
            "Searching {} indices (of {} total)",
            indices_to_search.len(),
            self.index_set.len()
        );

        if indices_to_search.is_empty() {
            return Err(Error::NoSolution(no_matching_index_message(
                field,
                scale_range,
                index_set,
            )));
        }

        // Search the **primary** tiers first: the (two) tiers whose largest quad
        // spans 30-60% of the field's short side. They are the coarsest tiers
        // whose quads fit the frame, so they hold the fewest, brightest stars
        // per field, and an index built for this field size is densest in
        // quads exactly there. Fewer tiers also means fewer tree searches per
        // image quad and an undivided quad budget. If they give no solution,
        // fall through to every tier that matches the scale, with whatever is
        // left of the hypothesis budget.
        let mut spent = 0;
        if let Some(sr) = scale_range {
            let primary: Vec<&LoadedIndex> = indices_to_search
                .iter()
                .copied()
                .filter(|idx| band_is_primary(idx.diameter_range.1, short_side, sr))
                .collect();
            if !primary.is_empty() && primary.len() < indices_to_search.len() {
                info!(
                    "Trying {} primary tier file(s) first (of {} matching the scale)",
                    primary.len(),
                    indices_to_search.len()
                );
                // A small share of the budget: the primary tiers solve a field
                // early or not at all, and a field they cannot solve is often
                // solved at once by the larger quads of a coarser tier.
                let budget = PRIMARY_PASS_HYPOTHESES.min(self.config.max_hypotheses / 2);
                let (result, tested) = self.search_indices(field, &primary, cone, budget);
                if result.is_ok() {
                    return result;
                }
                spent = tested;
                info!("Primary tiers gave no solution; searching every matching tier");
            }
        }
        let (result, _) = self.search_indices(
            field,
            &indices_to_search,
            cone,
            self.config.max_hypotheses - spent,
        );
        result.map(|mut r| {
            r.num_hypotheses_tested += spent;
            r
        })
    }

    /// Stages 2-6 of [`solve_coarse`](Self::solve_coarse) over a chosen set of
    /// indices: generate image quads for their grids, match, verify, and
    /// assemble the coarse result. Verifies at most `budget` hypotheses and
    /// also returns how many it did verify.
    fn search_indices(
        &self,
        field: &DetectedField,
        indices_to_search: &[&LoadedIndex],
        cone: Option<(SkyCoord, f64)>,
        budget: usize,
    ) -> (PlatersResult<SolveResult>, usize) {
        // Stage 2 -- uniformize the field and generate image quads, pooling over
        // every selected scale tier's grid (see `ImageQuadPool::for_indices`).
        // Quads are produced on demand: a solve usually succeeds within the
        // first few, and a rich field has hundreds of thousands.
        let mut image_quads =
            match ImageQuadPool::for_indices(field, indices_to_search, &self.config) {
                Ok(pool) => pool,
                Err(e) => return (Err(e), 0),
            };
        if image_quads.chunk(0, 1).is_empty() {
            return (
                Err(Error::InsufficientData(
                    "No valid quads could be generated from detected stars".to_string(),
                )),
                0,
            );
        }

        // Stage 4 -- build the catalog spatial index once for verification.
        let catalog_index = CatalogIndex::from_indices(indices_to_search);

        // Stage 5 -- interleaved match + verify with early termination, in two
        // passes. Pass 1 is breadth-first: only each image quad's closest-by-hash
        // candidate, so the hypothesis budget reaches EVERY generated quad even
        // when a dense hash region floods the tolerance ball (the true match is
        // almost always the closest candidate). Pass 2 (only if pass 1 found
        // nothing) descends into the full tolerance ball, depth-first. The
        // budget is shared: pass 2 gets only whatever pass 1 left unspent.
        //
        // With a position hint the cone has already emptied the tolerance
        // ball, so one full-ball pass tests everything both passes would and
        // matches each image quad against the index once instead of twice.
        let closest_first = cone.is_none();
        let mut outcome = self.search_chunked(
            &mut image_quads,
            indices_to_search,
            &catalog_index,
            field,
            cone,
            closest_first,
            budget,
        );
        if closest_first
            && !outcome
                .best_result
                .as_ref()
                .is_some_and(|r| r.passes_threshold)
        {
            let deep = self.search_chunked(
                &mut image_quads,
                indices_to_search,
                &catalog_index,
                field,
                cone,
                false,
                budget.saturating_sub(outcome.num_hypotheses_tested),
            );
            outcome = SearchOutcome {
                num_hypotheses_tested: outcome.num_hypotheses_tested + deep.num_hypotheses_tested,
                num_quads_matched: outcome.num_quads_matched.max(deep.num_quads_matched),
                best_log_odds: outcome.best_log_odds.max(deep.best_log_odds),
                best_result: match (outcome.best_result, deep.best_result) {
                    (Some(a), Some(b)) => Some(if outranks(&b, &a) { b } else { a }),
                    (a, b) => a.or(b),
                },
            };
        }

        // Stage 6 -- assemble the coarse result (re-anchored to the image center).
        let tested = outcome.num_hypotheses_tested;
        (
            Self::assemble_coarse_result(outcome, indices_to_search, image_quads.generated()),
            tested,
        )
    }

    /// The sky cone a quad match must fall in, from the position hint: the hint
    /// uncertainty plus the field's own angular half-diagonal (so every in-field
    /// star is reachable). `None` without a position hint.
    fn position_cone(&self, field: &DetectedField) -> Option<(SkyCoord, f64)> {
        let hint = self.config.position_hint.as_ref()?;
        // Field size needs a pixel scale; use the scale hint midpoint, or a
        // conservative default when blind in scale.
        let scale_arcsec = self.config.scale_hint.as_ref().map_or(2.0, |s| {
            f64::midpoint(s.min_arcsec_per_pixel, s.max_arcsec_per_pixel)
        });
        // In f64 so absurd dimensions cannot overflow the integer square.
        let diagonal_px = (field.width as f64).hypot(field.height as f64);
        let radius = hint.radius + 0.5 * diagonal_px * scale_arcsec / 3600.0 + 0.1;
        info!(
            "Using position cone: {radius:.3} deg around ({:.4}, {:.4})",
            hint.ra, hint.dec
        );
        Some((SkyCoord::new_normalized(hint.ra, hint.dec), radius))
    }

    /// Stage 5 (see [`solve_coarse`](Self::solve_coarse)): interleaved match +
    /// verify with early termination. Rather than match ALL image quads into one big
    /// candidate list and only then verify (making a hard field pay the full
    /// match+canonicalize cost before any early-out), process image quads in chunks:
    /// build that chunk's candidates ([`chunk_candidates`](Self::chunk_candidates)),
    /// verify them in parallel, and stop as soon as a confident solution appears. An
    /// easy field exits after the first chunk; a hard field still scans everything.
    /// Mirrors astrometry.net's `logratio_stoplooking`.
    ///
    /// With `best_only`, each image quad contributes only its closest-by-hash
    /// candidate (the breadth-first pass -- see
    /// [`solve_coarse`](Self::solve_coarse)). `budget` caps the number of
    /// hypotheses this call may verify (the caller splits `max_hypotheses`
    /// across the two passes).
    ///
    /// The result is DETERMINISTIC despite the parallel verification: the
    /// accepted hypothesis is the first (in candidate order) to clear the
    /// early-termination threshold, not whichever thread happens to win a race,
    /// and the reported hypothesis count is the serial-equivalent count up to
    /// that winner. Same input, same output -- run to run.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal stage function; the arguments are the solve pipeline's state"
    )]
    fn search_chunked(
        &self,
        image_quads: &mut ImageQuadPool<'_>,
        indices_to_search: &[&LoadedIndex],
        catalog_index: &CatalogIndex,
        field: &DetectedField,
        cone: Option<(SkyCoord, f64)>,
        best_only: bool,
        budget: usize,
    ) -> SearchOutcome {
        let mut outcome = SearchOutcome {
            num_hypotheses_tested: 0,
            num_quads_matched: 0,
            best_log_odds: f64::NEG_INFINITY,
            best_result: None,
        };
        if budget == 0 {
            return outcome;
        }
        info!(
            "Matching image quads against {} indices (interleaved, {})...",
            indices_to_search.len(),
            if best_only {
                "closest candidates"
            } else {
                "full tolerance ball"
            }
        );

        let verifier = Verifier::new(self.verification_config.clone());
        let num_tested = AtomicUsize::new(0);
        // Best-so-far as (candidate ordinal, result). Ties break toward the
        // earlier candidate, so the kept result is a function of the candidate
        // order alone, never of which thread locked first.
        let best_slot: Mutex<(usize, Option<VerificationResult>)> = Mutex::new((usize::MAX, None));

        let mut start = 0;
        let mut chunk_size = INTERLEAVE_CHUNK_START;
        loop {
            // The next chunk of image quads, generated now if this is the first
            // pass to reach it.
            let chunk = image_quads.chunk(start, chunk_size);
            if chunk.is_empty() {
                break;
            }
            start += chunk.len();
            chunk_size = (chunk_size * 2).min(INTERLEAVE_CHUNK);
            // Build this chunk's candidate correspondences (match + canonical
            // ordering), bounding the up-front match cost to the chunk.
            let candidates = self.chunk_candidates(chunk, indices_to_search, cone, best_only);
            if candidates.is_empty() {
                continue;
            }
            let base = outcome.num_quads_matched;
            outcome.num_quads_matched += candidates.len();

            // Respect the hypothesis budget across chunks.
            let remaining = budget.saturating_sub(num_tested.load(Ordering::Relaxed));
            if remaining == 0 {
                break;
            }
            let to_test = candidates.len().min(remaining);

            // Verify this chunk's candidates in parallel. Early exit is keyed to
            // the smallest candidate index that clears the early-termination
            // threshold: threads skip only candidates AFTER the current winner,
            // so every candidate before the final winner is always verified and
            // the winner is exactly what a serial scan would accept. (No earlier
            // candidate can out-score it: scoring above the threshold at a
            // smaller index would have claimed the winner slot itself.)
            let winner = AtomicUsize::new(usize::MAX);
            let tested_at_chunk_start = num_tested.load(Ordering::Relaxed);
            candidates[..to_test]
                .par_iter()
                .enumerate()
                .for_each(|(i, candidate)| {
                    if i > winner.load(Ordering::Relaxed) {
                        return;
                    }

                    let Some(wcs) = self.hypothesis_from(candidate, field) else {
                        return;
                    };
                    let result = verifier.verify_excluding(
                        &wcs,
                        &field.stars,
                        catalog_index,
                        &candidate.image_coords,
                    );
                    let tested_count = num_tested.fetch_add(1, Ordering::Relaxed) + 1;

                    {
                        let mut best = best_slot
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let better = best.1.as_ref().is_none_or(|kept| {
                            outranks(&result, kept) || (!outranks(kept, &result) && base + i < best.0)
                        });
                        if better {
                            debug!(
                                "New best #{}: log_odds={:.2}, matches={}, center=({:.3}, {:.3}), scale={:.4}",
                                tested_count,
                                result.log_odds,
                                result.num_matches,
                                wcs.center.ra,
                                wcs.center.dec,
                                wcs.scale_arcsec_per_pixel()
                            );
                            *best = (base + i, Some(result.clone()));
                        }
                    }

                    if result.passes_threshold && result.log_odds > EARLY_TERMINATION_THRESHOLD {
                        let prev = winner.fetch_min(i, Ordering::SeqCst);
                        if i < prev {
                            info!(
                                "Found confident solution! log-odds={:.1}",
                                result.log_odds
                            );
                        }
                    }
                });

            let w = winner.load(Ordering::Relaxed);
            if w != usize::MAX {
                // Threads in flight past the winner also verified and counted
                // themselves; rebuild the serial-equivalent state so the output
                // does not depend on scheduling. The count is the candidates up
                // to the winner that reached the verifier, and the kept result
                // is the winner's own (re-verified -- cheap, once per solve; an
                // in-flight later candidate may have posted a higher score that
                // a serial scan would never have tested).
                let serial_tested = candidates[..=w]
                    .iter()
                    .filter(|c| self.hypothesis_from(c, field).is_some())
                    .count();
                num_tested.store(tested_at_chunk_start + serial_tested, Ordering::Relaxed);
                if let Some(wcs) = self.hypothesis_from(&candidates[w], field) {
                    let result = verifier.verify_excluding(
                        &wcs,
                        &field.stars,
                        catalog_index,
                        &candidates[w].image_coords,
                    );
                    let mut best = best_slot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *best = (base + w, Some(result));
                }
                break;
            }
        }

        let (_, best_result) = best_slot
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        outcome.num_hypotheses_tested = num_tested.into_inner();
        outcome.best_log_odds = best_result
            .as_ref()
            .map_or(f64::NEG_INFINITY, |r| r.log_odds);
        outcome.best_result = best_result;
        outcome
    }

    /// The cheap pre-verification gates: fit a WCS from the candidate
    /// correspondence and require a physically plausible (and hint-consistent)
    /// pixel scale. `None` means the candidate never reaches the verifier.
    fn hypothesis_from(
        &self,
        candidate: &CandidateMatch,
        field: &DetectedField,
    ) -> Option<WcsHypothesis> {
        let wcs = WcsHypothesis::from_quad_match(
            &candidate.image_coords,
            &candidate.catalog_coords,
            field.width,
            field.height,
        )
        .ok()?;
        // The scale hint clamped to the physically realistic bounds, or those
        // bounds alone when solving blind in scale.
        let hint = self.config.scale_hint.as_ref();
        let scale_lo = hint.map_or(MIN_REALISTIC_SCALE, |r| {
            r.min_arcsec_per_pixel.max(MIN_REALISTIC_SCALE)
        });
        let scale_hi = hint.map_or(MAX_REALISTIC_SCALE, |r| {
            r.max_arcsec_per_pixel.min(MAX_REALISTIC_SCALE)
        });
        let scale = wcs.scale_arcsec_per_pixel();
        (scale_lo..=scale_hi).contains(&scale).then_some(wcs)
    }

    /// Match one chunk of image quads against the selected indices and return the
    /// candidate correspondences in canonical star order.
    ///
    /// Each quad is tried at BOTH parities. The geometric hash encodes the
    /// handedness of the quad (the sign of C/D perpendicular to the A-B axis), so
    /// a mirror-flipped field -- a North-down / negative-vs-positive-parity
    /// detector, e.g. ZTF vs LCO -- hashes to the *reflection* of the catalog code
    /// and never matches. The mirror variant negates one pixel axis; either way
    /// the candidate is built from the *real* pixel positions, so
    /// `from_quad_match`'s free fit recovers the true pose at whichever parity.
    fn chunk_candidates(
        &self,
        chunk: &[ImageQuad],
        indices_to_search: &[&LoadedIndex],
        cone: Option<(SkyCoord, f64)>,
        best_only: bool,
    ) -> Vec<CandidateMatch> {
        // Quads are independent, and the hash-tree searches dominate a hard
        // field's wall time, so match them in parallel. `flat_map_iter` keeps
        // the chunk's quad order, so the candidate stream (and therefore the
        // budget's reach) is identical to the serial version.
        // The cone as a unit vector and a squared chord, so the test below needs
        // no trigonometry per match.
        let cone_chord = cone.map(|(center, radius_deg)| {
            (
                center.to_unit_vector(),
                // A cone of 180 degrees or more is the whole sphere.
                chord_sq_for_angle(radius_deg.clamp(0.0, 180.0).to_radians()),
            )
        });
        chunk
            .par_iter()
            .flat_map_iter(|image_quad| {
                let mut candidates: Vec<CandidateMatch> = Vec::new();
                let image_pixels: [PixelCoord; 4] = image_quad.stars.map(Into::into);
                let mirrored_pixels: [PixelCoord; 4] =
                    image_pixels.map(|p| PixelCoord { x: -p.x, y: p.y });

                for quad_pixels in [&image_pixels, &mirrored_pixels] {
                    let Ok((hash, perm)) = compute_hash_code_pixels_with_permutation(quad_pixels)
                    else {
                        continue; // degenerate image quad
                    };

                    // Gather this quad-parity's tolerance-ball matches across
                    // every index, dropping matches outside the position cone.
                    // The cone is padded (hint radius + the field's
                    // half-diagonal), so a quad anchored near the frame edge
                    // of an off-center field is never rejected here.
                    // Selection works on (hash distance, index, quad) triples;
                    // the stars of a match are read only for the few kept.
                    let mut matches: Vec<(f64, &LoadedIndex, usize)> = Vec::new();
                    for index in indices_to_search {
                        matches.extend(
                            index
                                .matching_quad_ids(&hash, self.config.hash_code_tolerance)
                                .into_iter()
                                .filter(|&(_, quad)| {
                                    let Some((hint, chord_sq)) = &cone_chord else {
                                        return true;
                                    };
                                    let c = index.quad_centroid(quad);
                                    let d = [c[0] - hint[0], c[1] - hint[1], c[2] - hint[2]];
                                    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= *chord_sq
                                })
                                .map(|(distance, quad)| (distance, *index, quad)),
                        );
                    }

                    if best_only {
                        // Breadth-first pass: this quad-parity contributes only
                        // its single closest-by-hash candidate.
                        if let Some(&(_, index, quad)) =
                            matches.iter().min_by(|a, b| a.0.total_cmp(&b.0))
                        {
                            let stars = index.quad_stars(quad);
                            if let Some(c) = Self::candidate_from(&stars, &image_pixels, perm) {
                                candidates.push(c);
                            }
                        }
                        continue;
                    }

                    // An unselective quad -- one whose tolerance ball holds
                    // hundreds of catalog quads -- carries almost no
                    // information, yet verifying its whole ball exhausts the
                    // hypothesis budget before selective quads deeper in the
                    // enumeration are ever reached. The true match sits at
                    // noise-scale hash distance, so keep only the closest few:
                    // a flat cap over ALL searched indices, so the per-quad
                    // budget does not multiply with the tier count.
                    if matches.len() > MAX_MATCHES_PER_QUAD {
                        matches.sort_by(|a, b| a.0.total_cmp(&b.0));
                        matches.truncate(MAX_MATCHES_PER_QUAD);
                    }
                    candidates.extend(matches.iter().filter_map(|&(_, index, quad)| {
                        Self::candidate_from(&index.quad_stars(quad), &image_pixels, perm)
                    }));
                }
                candidates
            })
            .collect()
    }

    /// Pair a catalog quad match with the real image pixels, both in canonical
    /// star order. `perm` indexes the four stars (identity is unchanged by the
    /// mirror). `None` if the catalog quad is degenerate.
    fn candidate_from(
        catalog_stars: &[Star; 4],
        image_pixels: &[PixelCoord; 4],
        perm: [usize; 4],
    ) -> Option<CandidateMatch> {
        let catalog_sky = catalog_stars.map(|s| s.position);
        let (_cat_hash, cat_perm) = compute_hash_code_sky_with_permutation(&catalog_sky).ok()?;
        Some(CandidateMatch {
            image_coords: [
                image_pixels[perm[0]],
                image_pixels[perm[1]],
                image_pixels[perm[2]],
                image_pixels[perm[3]],
            ],
            catalog_coords: [
                catalog_sky[cat_perm[0]],
                catalog_sky[cat_perm[1]],
                catalog_sky[cat_perm[2]],
                catalog_sky[cat_perm[3]],
            ],
        })
    }

    /// Stage 6 (see [`solve_coarse`](Self::solve_coarse)): turn the search outcome
    /// into a `SolveResult` -- error if nothing matched or nothing passed the
    /// threshold, then re-anchor the accepted pose so its reported center is the
    /// *image* center rather than the quad centroid (falls back to the
    /// quad-anchored WCS if the re-anchor fails).
    fn assemble_coarse_result(
        outcome: SearchOutcome,
        indices_to_search: &[&LoadedIndex],
        num_image_quads: usize,
    ) -> PlatersResult<SolveResult> {
        let SearchOutcome {
            num_hypotheses_tested,
            num_quads_matched,
            best_log_odds,
            best_result,
        } = outcome;

        if num_quads_matched == 0 {
            return Err(Error::NoSolution(
                "No matching quads found in any index".to_string(),
            ));
        }
        info!(
            "Tested {} hypotheses from {} quad matches",
            num_hypotheses_tested, num_quads_matched
        );

        let best_result = best_result
            .ok_or_else(|| Error::NoSolution("No hypotheses were generated".to_string()))?;
        if !best_result.passes_threshold {
            return Err(Error::NoSolution(format!(
                "No hypothesis passed verification threshold (best log-odds: {best_log_odds:.2})"
            )));
        }

        let coarse_wcs = best_result
            .wcs
            .re_anchored_to_image_center()
            .unwrap_or_else(|_| best_result.wcs.clone());

        info!(
            "Solution found: log-odds={:.1}, matches={}, center=({:.3}, {:.3})",
            best_result.log_odds,
            best_result.num_matches,
            coarse_wcs.center.ra,
            coarse_wcs.center.dec
        );

        Ok(SolveResult {
            wcs: coarse_wcs,
            verification: best_result.clone(),
            num_hypotheses_tested,
            num_quads_matched,
            num_image_quads,
            indices_used: indices_to_search
                .iter()
                .map(|idx| idx.path.clone())
                .collect(),
            solved: true,
            refinement: None,
        })
    }

    /// Solve for WCS -- the main entry point (Stage 1 + Stage 2).
    ///
    /// Runs a coarse solve ([`solve_coarse`](Self::solve_coarse)) and then
    /// iterative multi-star refinement, returning the refined WCS. If refinement
    /// cannot run (too few matched stars, etc.) the accurate-enough coarse result
    /// is returned instead, so a solvable field always yields a solution.
    ///
    /// For the unrefined coarse pose, use [`solve_coarse`](Self::solve_coarse);
    /// to control the refinement, use
    /// [`solve_with_refinement`](Self::solve_with_refinement).
    ///
    /// # Errors
    /// Returns an error only if no coarse solution can be found.
    pub fn solve(&self, field: &DetectedField) -> PlatersResult<SolveResult> {
        self.solve_with_refinement(field, None, None)
    }

    /// Solve, then refine with an explicit [`RefinementConfig`] (`None` =
    /// default) and, optionally, against an external dense catalog instead of
    /// the index's own embedded stars. Falls back to the coarse result if
    /// refinement cannot run.
    ///
    /// The on-disk index stores only the *uniformized* (brightest-per-cell) subset
    /// of the catalog, which is all that quad matching needs. The final least-squares
    /// / SIP fit, however, is better conditioned with a denser star list around the
    /// solved center -- more matched stars, lower residuals. A caller that keeps the
    /// full catalog resident (e.g. the server) passes it here as a [`CatalogIndex`].
    ///
    /// `external_catalog = None` refines against the index's own stars.
    ///
    /// # Errors
    /// Returns an error only if no coarse solution can be found.
    pub fn solve_with_refinement(
        &self,
        field: &DetectedField,
        refinement_config: Option<RefinementConfig>,
        external_catalog: Option<&CatalogIndex>,
    ) -> PlatersResult<SolveResult> {
        let coarse = self.solve_coarse(field)?;
        Ok(self.apply_refinement(coarse, &field.stars, refinement_config, external_catalog))
    }

    /// Refine a coarse solve result in place. On any refinement failure the
    /// coarse `result` is returned unchanged (refinement is best-effort polish).
    fn apply_refinement(
        &self,
        mut result: SolveResult,
        detected_stars: &[DetectedStar],
        refinement_config: Option<RefinementConfig>,
        external_catalog: Option<&CatalogIndex>,
    ) -> SolveResult {
        debug!(
            "Refining: initial center=({:.6}, {:.6}), scale={:.4} arcsec/px",
            result.wcs.center.ra,
            result.wcs.center.dec,
            result.wcs.scale_arcsec_per_pixel()
        );

        // Spatial index over the catalog for refinement matching, bounded to the
        // solved field. Pad by the image half-diagonal so edge stars are included.
        let half_diag_deg = 0.5
            * (result.wcs.image_width as f64).hypot(result.wcs.image_height as f64)
            * result.wcs.scale_arcsec_per_pixel()
            / 3600.0;
        let cone_radius = half_diag_deg + 0.1;

        // Source the refinement stars. Prefer a dense external catalog when the
        // caller supplies one (more stars around the center -> a better-conditioned
        // least-squares / SIP fit). Otherwise fall back to the index's own embedded
        // (uniformized) stars near the solved center.
        let catalog_index = if let Some(external) = external_catalog {
            CatalogIndex::new(
                self.at_observation_epoch(external.stars_near(result.wcs.center, cone_radius)),
            )
        } else {
            let scale_range = self.config.scale_hint.as_ref();
            // Only the tiers that suit the field: each embeds its own stars,
            // so every tier would be a needlessly large set.
            let short_side = result.wcs.image_width.min(result.wcs.image_height);
            let indices_to_use = self.index_set.select_for(short_side, scale_range);
            let full = CatalogIndex::from_indices(&indices_to_use);
            CatalogIndex::new(
                self.at_observation_epoch(full.stars_near(result.wcs.center, cone_radius)),
            )
        };

        let config = refinement_config.unwrap_or_default();
        let refiner = IterativeRefiner::new(config);

        match refiner.refine(result.wcs.clone(), detected_stars, &catalog_index) {
            Ok(refinement_result) => {
                info!(
                    "Refined: {} stars, {} iters, RMS={:.3} arcsec, center=({:.6}, {:.6})",
                    refinement_result.matched_stars.len(),
                    refinement_result.iterations,
                    refinement_result.rms_residual_arcsec,
                    refinement_result.refined_wcs.center.ra,
                    refinement_result.refined_wcs.center.dec,
                );
                result.wcs = refinement_result.refined_wcs.clone();
                result.refinement = Some(refinement_result);
            }
            Err(e) => {
                debug!("Refinement skipped ({e}); returning coarse result");
            }
        }
        result
    }

    /// Propagate catalog stars to the query's observation epoch along their
    /// proper motions. A no-op when no epoch was given, or for stars without
    /// a proper motion (index-embedded stars never carry one). Runs on the
    /// cone-selected refinement subset, so the cost is negligible.
    fn at_observation_epoch(&self, mut stars: Vec<Star>) -> Vec<Star> {
        let Some(epoch) = self.config.observation_epoch else {
            return stars;
        };
        for star in &mut stars {
            star.position = star.position_at_epoch(epoch);
        }
        stars
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DetectedStar;

    #[test]
    fn test_solver_creation() {
        let index_set = IndexSet::new();
        let config = QueryConfig::default();
        let _solver = PlateSolver::new(index_set, config);
    }

    #[test]
    fn test_solve_with_no_indices() {
        let index_set = IndexSet::new();
        let config = QueryConfig::default();
        let solver = PlateSolver::new(index_set, config);

        let stars = vec![
            DetectedStar::new(100.0, 100.0, 1000.0),
            DetectedStar::new(200.0, 100.0, 900.0),
            DetectedStar::new(100.0, 200.0, 800.0),
            DetectedStar::new(200.0, 200.0, 700.0),
        ];

        // Should fail with no indices
        let result = solver.solve(&DetectedField::new(stars, 512, 512));
        assert!(result.is_err());
    }
}
