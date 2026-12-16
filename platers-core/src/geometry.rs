//! Geometric hash code computation and coordinate transformations.
//!
//! This module implements the geometric hashing algorithm for quad-based
//! astrometric pattern matching, as described in the astrometry.net paper.

use crate::errors::{Error, PlatersResult};
use crate::types::{PixelCoord, SkyCoord};
use serde::{Deserialize, Serialize};

/// A quad of four stars used for pattern matching.
///
/// The quad consists of four stars where:
/// - Stars A and B are the most widely separated pair (defining the quad diameter)
/// - Stars C and D are no farther from A or B than those are from each other
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quad<T> {
    /// The four stars forming the quad (ordered: A, B, C, D)
    pub stars: [T; 4],
    /// Indices of the stars in the original list
    pub indices: [usize; 4],
}

impl<T: Copy> Quad<T> {
    /// Create a new quad from four stars and their indices.
    #[must_use]
    pub const fn new(stars: [T; 4], indices: [usize; 4]) -> Self {
        Self { stars, indices }
    }
}

/// A 4D geometric hash code for a quad.
///
/// The hash code is invariant to translation, rotation, and scaling.
/// It represents the positions of stars C and D in a frame fixed by the
/// widest pair A-B: x runs from 0 at A to 1 at B, and y is the offset from the
/// AB line, scaled and centered so that it also lies in [0, 1].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HashCode {
    /// Hash code components: (`x_c`, `y_c`, `x_d`, `y_d`)
    pub components: [f64; 4],
}

impl HashCode {
    /// Create a new hash code from components.
    ///
    /// # Errors
    /// [`Error::Geometry`] if components are not in [0, 1].
    pub fn new(components: [f64; 4]) -> PlatersResult<Self> {
        for (i, &val) in components.iter().enumerate() {
            if !(0.0..=1.0).contains(&val) {
                return Err(Error::Geometry(format!(
                    "Component {i} = {val} is not in [0, 1]"
                )));
            }
        }
        Ok(Self { components })
    }

    /// Create a hash code without validation (for internal use).
    #[must_use]
    pub const fn new_unchecked(components: [f64; 4]) -> Self {
        Self { components }
    }

    /// Get the hash code as a slice.
    #[must_use]
    pub const fn as_slice(&self) -> &[f64; 4] {
        &self.components
    }

    /// Compute Euclidean distance to another hash code in 4D space.
    #[must_use]
    pub fn distance(&self, other: &Self) -> f64 {
        let mut sum = 0.0;
        for i in 0..4 {
            let diff = self.components[i] - other.components[i];
            sum += diff * diff;
        }
        sum.sqrt()
    }
}

/// Compute the geometric hash code for a quad of pixel coordinates.
///
/// The hash code is computed by:
/// 1. Finding the most widely separated pair (A, B)
/// 2. Defining a local frame along A-B
/// 3. Transforming the other two stars (C, D) to this frame
/// 4. Choosing which end is A and which star is C by geometry, so the code
///    does not depend on the order of `stars`
///
/// # Errors
/// [`Error::Geometry`] if the stars are too close together
/// or in a degenerate configuration.
pub fn compute_hash_code_pixels(stars: &[PixelCoord; 4]) -> PlatersResult<HashCode> {
    let (hash, _perm) = compute_hash_code_pixels_with_permutation(stars)?;
    Ok(hash)
}

/// Compute hash code for pixel coordinates and return the canonical permutation.
///
/// Returns (`hash_code`, permutation) where `permutation[i]` is the index in the
/// original array of the i-th star in canonical (A,B,C,D) order where A-B is the
/// widest pair.
///
/// # Errors
/// [`Error::Geometry`] if the stars are too close together or in a degenerate
/// configuration.
pub fn compute_hash_code_pixels_with_permutation(
    stars: &[PixelCoord; 4],
) -> PlatersResult<(HashCode, [usize; 4])> {
    // The most widely separated pair is A-B; the other two are C and D.
    let (mut a_idx, mut b_idx, mut max_dist) = (0, 1, 0.0);
    for i in 0..4 {
        for j in (i + 1)..4 {
            let dist = stars[i].distance(&stars[j]);
            if dist > max_dist {
                (a_idx, b_idx, max_dist) = (i, j, dist);
            }
        }
    }
    if max_dist < 1e-6 {
        return Err(Error::Geometry(
            "All stars are too close together".to_string(),
        ));
    }
    let mut rest = (0..4).filter(|&i| i != a_idx && i != b_idx);
    let (mut c_idx, mut d_idx) = (rest.next().unwrap_or(0), rest.next().unwrap_or(0));

    // Compute the hash code and which swaps put the quad in canonical order.
    let (hash_code, a_b_swapped, c_d_swapped) = compute_hash_from_points_with_swap(
        &stars[a_idx],
        &stars[b_idx],
        &stars[c_idx],
        &stars[d_idx],
    )?;
    if a_b_swapped {
        std::mem::swap(&mut a_idx, &mut b_idx);
    }
    if c_d_swapped {
        std::mem::swap(&mut c_idx, &mut d_idx);
    }
    Ok((hash_code, [a_idx, b_idx, c_idx, d_idx]))
}

/// Compute hash code for sky coordinates (RA/Dec).
///
/// The stars are projected onto the plane tangent to the sphere at their
/// centroid (a gnomonic projection, the same one a camera makes), and the code
/// is computed there. The widest pair is found in the projected plane too, so
/// the sky side and the image side pick the same pair.
///
/// # Errors
/// [`Error::Geometry`] if the stars are too close together.
pub fn compute_hash_code_sky(stars: &[SkyCoord; 4]) -> PlatersResult<HashCode> {
    let (hash, _perm) = compute_hash_code_sky_with_permutation(stars)?;
    Ok(hash)
}

/// Compute hash code for sky coordinates and return the canonical permutation.
///
/// # Errors
/// [`Error::Geometry`] if the stars are too close together.
pub fn compute_hash_code_sky_with_permutation(
    stars: &[SkyCoord; 4],
) -> PlatersResult<(HashCode, [usize; 4])> {
    compute_hash_code_pixels_with_permutation(&project_to_tangent_plane(stars)?)
}

/// Compute the hash code of a quad whose widest pair is `a`-`b`.
///
/// The code must not depend on the order the four stars were listed in, because
/// a catalog and an image rank the same stars differently. Two choices are
/// free: which end of the widest pair is A, and which of the other two stars is
/// C. Both are settled by geometry alone:
///
/// 1. A is the end that makes `x_c + x_d <= 1`. Taking the other end turns
///    the frame by 180 degrees, which maps every component `v` to `1 - v`.
/// 2. C is the star with the smaller x.
///
/// An exact tie in either rule is settled the same way on y.
///
/// Returns (`hash_code`, `a_b_swapped`, `c_d_swapped`): whether A/B and C/D
/// were exchanged relative to the arguments.
fn compute_hash_from_points_with_swap(
    a: &PixelCoord,
    b: &PixelCoord,
    c: &PixelCoord,
    d: &PixelCoord,
) -> PlatersResult<(HashCode, bool, bool)> {
    // Vector from A to B
    let ab_x = b.x - a.x;
    let ab_y = b.y - a.y;

    // Magnitude of AB
    let ab_mag = (ab_x * ab_x + ab_y * ab_y).sqrt();

    if ab_mag < 1e-10 {
        return Err(Error::Geometry(
            "Stars A and B are at the same position".to_string(),
        ));
    }

    let (mut x_c, mut y_c) = transform_to_local(a, ab_x, ab_y, ab_mag, c);
    let (mut x_d, mut y_d) = transform_to_local(a, ab_x, ab_y, ab_mag, d);

    // Rule 1: x_c + x_d <= 1, else anchor the frame at the other end of AB.
    let x_sum = x_c + x_d;
    #[allow(clippy::float_cmp, reason = "an exact tie falls through to y")]
    let a_b_swapped = x_sum > 1.0 || (x_sum == 1.0 && y_c + y_d > 1.0);
    if a_b_swapped {
        (x_c, y_c) = (1.0 - x_c, 1.0 - y_c);
        (x_d, y_d) = (1.0 - x_d, 1.0 - y_d);
    }

    // Rule 2: x_c <= x_d.
    #[allow(clippy::float_cmp, reason = "an exact tie falls through to y")]
    let c_d_swapped = x_c > x_d || (x_c == x_d && y_c > y_d);
    if c_d_swapped {
        std::mem::swap(&mut x_c, &mut x_d);
        std::mem::swap(&mut y_c, &mut y_d);
    }

    // Every component already lies in [0, 1] (see `transform_to_local`); the
    // clamp only absorbs rounding error.
    let code = [x_c, y_c, x_d, y_d].map(|v| v.clamp(0.0, 1.0));
    Ok((HashCode::new_unchecked(code), a_b_swapped, c_d_swapped))
}

/// Transform a point to the quad's local frame: `x` runs along AB, 0 at A and 1
/// at B; `y` is the signed offset from the AB line in units of `2 |AB|`,
/// centered on 0.5.
///
/// C and D are no farther from A or B than those are from each other (AB is the
/// widest pair), so `x` is in [0, 1] and the offset from the line is at most
/// `sqrt(3)/2 |AB|`, which keeps `y` in [0.067, 0.933]. Nothing is clipped, so
/// all four components of a code carry information.
fn transform_to_local(
    a: &PixelCoord,
    ab_x: f64,
    ab_y: f64,
    ab_mag: f64,
    point: &PixelCoord,
) -> (f64, f64) {
    // Vector from A to point
    let ap_x = point.x - a.x;
    let ap_y = point.y - a.y;

    let ab_mag2 = ab_mag * ab_mag;
    // Projection onto AB, and the signed offset from it (cross product: which
    // side of AB the point is on).
    let along = (ap_x * ab_x + ap_y * ab_y) / ab_mag2;
    let across = (ab_x * ap_y - ab_y * ap_x) / ab_mag2;
    (along, 0.5 + across / 2.0)
}

/// Squared chord length on the unit sphere for a given angular radius.
///
/// For angle `theta`, the chord between two unit vectors is `2 sin(theta/2)`, so
/// the squared chord is `2 (1 - cos theta)`. KD-tree range queries over unit
/// vectors use squared Euclidean distance, which equals this squared chord.
#[must_use]
pub fn chord_sq_for_angle(angle_rad: f64) -> f64 {
    let h = (angle_rad / 2.0).sin();
    4.0 * h * h
}

/// Convert a squared chord length back to an angular distance in arcseconds.
///
/// Inverse of [`chord_sq_for_angle`]: `chord = 2 sin(theta/2)`, so
/// `theta = 2 asin(chord/2)`.
#[must_use]
pub fn chord_sq_to_arcsec(chord_sq: f64) -> f64 {
    let half_chord = (chord_sq.max(0.0).sqrt() / 2.0).clamp(-1.0, 1.0);
    let angle_rad = 2.0 * half_chord.asin();
    angle_rad.to_degrees() * 3600.0
}

/// Radians to arcseconds; the projected plane is in arcseconds.
const ARCSEC_PER_RADIAN: f64 = 206_264.806_247_096_36;

/// Gnomonic projection of four sky positions onto the plane tangent to the
/// sphere at their centroid.
///
/// x is negated (it grows westward), so the plane has the handedness of an
/// image with north up and east left, and sky and pixel codes agree. The
/// tangent point depends only on the four positions, not their order, and the
/// projection is done with unit vectors, so it is exact at the poles and
/// across RA = 0.
fn project_to_tangent_plane(stars: &[SkyCoord; 4]) -> PlatersResult<[PixelCoord; 4]> {
    let vectors = stars.map(|s| s.to_unit_vector());
    let mut r = [0.0_f64; 3];
    for v in &vectors {
        for k in 0..3 {
            r[k] += v[k];
        }
    }
    let norm = dot(&r, &r).sqrt();
    if norm < 1e-9 {
        return Err(Error::Geometry(
            "Stars are spread over the whole sphere".to_string(),
        ));
    }
    let r = r.map(|c| c / norm);

    // East and north at the tangent point. At a pole east is undefined; any
    // direction serves, since the code does not depend on rotation.
    let mut east = [-r[1], r[0], 0.0];
    let east_norm = dot(&east, &east).sqrt();
    if east_norm < 1e-12 {
        east = [0.0, 1.0, 0.0];
    } else {
        east = east.map(|c| c / east_norm);
    }
    let north = [
        r[1] * east[2] - r[2] * east[1],
        r[2] * east[0] - r[0] * east[2],
        r[0] * east[1] - r[1] * east[0],
    ];

    let mut out = [PixelCoord::new(0.0, 0.0); 4];
    for (slot, v) in out.iter_mut().zip(&vectors) {
        let along_axis = dot(v, &r);
        if along_axis <= 0.0 {
            return Err(Error::Geometry(
                "Stars are more than 90 degrees apart".to_string(),
            ));
        }
        let scale = ARCSEC_PER_RADIAN / along_axis;
        *slot = PixelCoord::new(-dot(v, &east) * scale, dot(v, &north) * scale);
    }
    Ok(out)
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_code_ignores_star_order() {
        // A catalog and an image list the same four stars in different
        // orders; the code and the canonical star roles must not care.
        let stars = [
            PixelCoord::new(120.0, 80.0),
            PixelCoord::new(910.0, 640.0),
            PixelCoord::new(300.0, 520.0),
            PixelCoord::new(700.0, 150.0),
        ];
        let (reference, ref_perm) = compute_hash_code_pixels_with_permutation(&stars).unwrap();
        let mut orders = 0;
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    for d in 0..4 {
                        let order = [a, b, c, d];
                        let mut seen = order;
                        seen.sort_unstable();
                        if seen != [0, 1, 2, 3] {
                            continue;
                        }
                        orders += 1;
                        let shuffled = order.map(|i| stars[i]);
                        let (hash, perm) =
                            compute_hash_code_pixels_with_permutation(&shuffled).unwrap();
                        assert!(hash.distance(&reference) < 1e-12, "order {order:?}");
                        // The same physical star takes each role (A, B, C, D).
                        assert_eq!(perm.map(|i| order[i]), ref_perm, "order {order:?}");
                    }
                }
            }
        }
        assert_eq!(orders, 24);
    }

    #[test]
    fn hash_code_ties_do_not_depend_on_star_order() {
        // C and D level along AB (rule 2 tie), and C and D balanced about
        // the middle of AB (rule 1 tie).
        for stars in [
            [(0.0, 0.0), (10.0, 0.0), (4.0, 2.0), (4.0, -3.0)],
            [(0.0, 0.0), (16.0, 0.0), (4.0, 2.0), (12.0, 5.0)],
        ] {
            let stars = stars.map(|(x, y)| PixelCoord::new(x, y));
            let (reference, ref_perm) = compute_hash_code_pixels_with_permutation(&stars).unwrap();
            for order in [[1, 0, 2, 3], [0, 1, 3, 2], [3, 2, 1, 0], [2, 0, 3, 1]] {
                let shuffled = order.map(|i| stars[i]);
                let (hash, perm) = compute_hash_code_pixels_with_permutation(&shuffled).unwrap();
                assert!(hash.distance(&reference) < 1e-12, "order {order:?}");
                assert_eq!(perm.map(|i| order[i]), ref_perm, "order {order:?}");
            }
        }
    }

    /// Rotate a sky position about the y axis, then about the z axis (degrees).
    fn rotated(p: SkyCoord, about_y: f64, about_z: f64) -> SkyCoord {
        let v = p.to_unit_vector();
        let (sin, cos) = about_y.to_radians().sin_cos();
        let v = [cos * v[0] + sin * v[2], v[1], -sin * v[0] + cos * v[2]];
        let (sin, cos) = about_z.to_radians().sin_cos();
        SkyCoord::from_unit_vector([cos * v[0] - sin * v[1], sin * v[0] + cos * v[1], v[2]])
    }

    #[test]
    fn sky_hash_is_the_same_everywhere_on_the_sphere() {
        // A one-degree quad on the equator, then the same rigid figure moved
        // to high declination, onto the pole, and across RA = 0.
        let quad = [
            SkyCoord::new(180.0, 0.0),
            SkyCoord::new(181.0, 0.2),
            SkyCoord::new(180.3, 0.6),
            SkyCoord::new(180.7, -0.4),
        ];
        let (reference, ref_perm) = compute_hash_code_sky_with_permutation(&quad).unwrap();
        for (about_y, about_z) in [(-60.0, 0.0), (-85.0, 40.0), (-90.2, 0.0), (0.0, 179.6)] {
            let moved = quad.map(|p| rotated(p, about_y, about_z));
            let (hash, perm) = compute_hash_code_sky_with_permutation(&moved).unwrap();
            assert!(
                hash.distance(&reference) < 1e-9,
                "moved by ({about_y}, {about_z}): {:?} vs {:?}",
                hash.components,
                reference.components
            );
            assert_eq!(perm, ref_perm);
            // And it does not depend on which star is listed first.
            let order = [2, 3, 0, 1];
            let (hash, perm) =
                compute_hash_code_sky_with_permutation(&order.map(|i| moved[i])).unwrap();
            assert!(hash.distance(&reference) < 1e-9);
            assert_eq!(perm.map(|i| order[i]), ref_perm);
        }
    }

    #[test]
    fn hash_code_components_are_never_clipped() {
        // A widely spread quad: every component must stay strictly
        // inside (0, 1) so that it still distinguishes quads.
        let stars = [
            PixelCoord::new(0.0, 0.0),
            PixelCoord::new(1000.0, 0.0),
            PixelCoord::new(400.0, 800.0),
            PixelCoord::new(450.0, -820.0),
        ];
        let hash = compute_hash_code_pixels(&stars).unwrap();
        for c in hash.components {
            assert!(c > 0.01 && c < 0.99, "{:?}", hash.components);
        }
    }
    use approx::assert_relative_eq;

    #[test]
    fn test_hash_code_creation() {
        let hash = HashCode::new([0.5, 0.5, 0.3, 0.7]).unwrap();
        assert_eq!(hash.components, [0.5, 0.5, 0.3, 0.7]);
    }

    #[test]
    fn test_hash_code_invalid() {
        assert!(HashCode::new([1.5, 0.5, 0.3, 0.7]).is_err());
        assert!(HashCode::new([-0.1, 0.5, 0.3, 0.7]).is_err());
    }

    #[test]
    fn test_hash_code_distance() {
        let h1 = HashCode::new_unchecked([0.5, 0.5, 0.3, 0.7]);
        let h2 = HashCode::new_unchecked([0.5, 0.5, 0.3, 0.7]);
        assert_relative_eq!(h1.distance(&h2), 0.0, epsilon = 1e-10);

        let h3 = HashCode::new_unchecked([0.6, 0.5, 0.3, 0.7]);
        let dist = h1.distance(&h3);
        assert_relative_eq!(dist, 0.1, epsilon = 1e-10);
    }

    #[test]
    fn test_compute_hash_simple_square() {
        // Square with corners at (0,0), (1,0), (0,1), (1,1)
        let stars = [
            PixelCoord::new(0.0, 0.0),
            PixelCoord::new(1.0, 0.0),
            PixelCoord::new(0.0, 1.0),
            PixelCoord::new(1.0, 1.0),
        ];

        let hash = compute_hash_code_pixels(&stars).unwrap();

        // All components should be in [0, 1]
        for &val in &hash.components {
            assert!((0.0..=1.0).contains(&val));
        }
    }

    #[test]
    fn test_compute_hash_invariance_translation() {
        // Test that hash code is invariant to translation
        let stars1 = [
            PixelCoord::new(0.0, 0.0),
            PixelCoord::new(10.0, 0.0),
            PixelCoord::new(3.0, 4.0),
            PixelCoord::new(7.0, 6.0),
        ];

        // Translate by (100, 200)
        let stars2 = [
            PixelCoord::new(100.0, 200.0),
            PixelCoord::new(110.0, 200.0),
            PixelCoord::new(103.0, 204.0),
            PixelCoord::new(107.0, 206.0),
        ];

        let hash1 = compute_hash_code_pixels(&stars1).unwrap();
        let hash2 = compute_hash_code_pixels(&stars2).unwrap();

        // Should be identical (or very close due to numerical errors)
        assert_relative_eq!(hash1.distance(&hash2), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_compute_hash_invariance_scaling() {
        // Test that hash code is invariant to scaling
        let stars1 = [
            PixelCoord::new(0.0, 0.0),
            PixelCoord::new(10.0, 0.0),
            PixelCoord::new(3.0, 4.0),
            PixelCoord::new(7.0, 6.0),
        ];

        // Scale by 2.0
        let stars2 = [
            PixelCoord::new(0.0, 0.0),
            PixelCoord::new(20.0, 0.0),
            PixelCoord::new(6.0, 8.0),
            PixelCoord::new(14.0, 12.0),
        ];

        let hash1 = compute_hash_code_pixels(&stars1).unwrap();
        let hash2 = compute_hash_code_pixels(&stars2).unwrap();

        assert_relative_eq!(hash1.distance(&hash2), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_compute_hash_invariance_rotation() {
        // Test rotation invariance - rotate by 90 degrees
        let stars1 = [
            PixelCoord::new(0.0, 0.0),
            PixelCoord::new(10.0, 0.0),
            PixelCoord::new(3.0, 4.0),
            PixelCoord::new(7.0, 6.0),
        ];

        // Rotate 90 degrees counterclockwise around origin
        let stars2 = [
            PixelCoord::new(0.0, 0.0),
            PixelCoord::new(0.0, 10.0),
            PixelCoord::new(-4.0, 3.0),
            PixelCoord::new(-6.0, 7.0),
        ];

        let hash1 = compute_hash_code_pixels(&stars1).unwrap();
        let hash2 = compute_hash_code_pixels(&stars2).unwrap();

        assert_relative_eq!(hash1.distance(&hash2), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_degenerate_quad() {
        // All stars at the same position
        let stars = [
            PixelCoord::new(0.0, 0.0),
            PixelCoord::new(0.0, 0.0),
            PixelCoord::new(0.0, 0.0),
            PixelCoord::new(0.0, 0.0),
        ];

        assert!(compute_hash_code_pixels(&stars).is_err());
    }

    #[test]
    fn test_sky_coord_hash() {
        // Test with sky coordinates
        let stars = [
            SkyCoord::new(180.0, 0.0),
            SkyCoord::new(180.1, 0.0),
            SkyCoord::new(180.0, 0.05),
            SkyCoord::new(180.05, 0.05),
        ];

        let hash = compute_hash_code_sky(&stars).unwrap();

        // All components should be in [0, 1]
        for &val in &hash.components {
            assert!((0.0..=1.0).contains(&val), "Component {val} not in [0, 1]");
        }
    }
}
