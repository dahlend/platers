//! mmap'd, pre-sorted quad index -- the `.qidx` format.
//!
//! The balanced 4D KD-tree over the quad hash codes is built **once, at
//! index-build time**, and written to disk in the exact array order the search
//! walks (an *implicit* median tree: the node of any sub-range `[lo, hi)` is its
//! midpoint, splitting on dimension `depth % 4`). At solve time the file is
//! **mmap'd** and the range search runs directly over the borrowed code array --
//! no deserialize, no tree construction, and the OS page cache keeps a hot index
//! resident across solves.
//!
//! The stars are stored the same way: one record per star, in the order of an
//! implicit-median **3D tree** over their unit vectors, so the star list *is*
//! the tree used for verification. A solve does no spatial-tree construction
//! over the catalog either -- just mmap and query.
//!
//! ## Layout (`.qidx` version 2, little-endian, sections 16-byte aligned)
//! - `Header` (96 bytes): magic, version, counts, the quad-diameter band, the
//!   byte offset of each section, and the range the quad codes are scaled to.
//! - `quads`: `n_quads x QuadRec` (24 bytes) -- the four star indices as 32-bit
//!   integers, then the four code components as 16-bit integers, in
//!   implicit-median tree order.
//! - `stars`: `n_stars x StarRec` (24 bytes) -- catalog id, unit vector as three
//!   32-bit integers, magnitude; in implicit-median tree order. Quad star
//!   indices refer to this order.
//!
//! The records are sized for the large fine-scale indices, which hold over a
//! hundred million quads:
//! - A code component is stored in steps of 1/65535 of the code range (about
//!   1.5e-5), far below the matching tolerance (0.01).
//! - A unit-vector component is stored in steps of 2^-31, about 0.1
//!   milliarcsecond on the sky. Right ascension and declination are derived
//!   from it on read.
//!
//! The reader casts each section straight out of the mmap with `bytemuck` (the
//! record alignments divide 16 and the offsets are 16-aligned, and the mmap
//! base is page-aligned, so every cast is aligned).
//! `FlatCodeIndex::search` is the quad matcher for
//! [`crate::index::LoadedIndex`] -- a within-tolerance range query over the code
//! tree, tested against brute force.

use crate::errors::{Error, PlatersResult};
use crate::geometry::{chord_sq_for_angle, HashCode};
use crate::types::{SkyCoord, Star};
use bytemuck::{Pod, Zeroable};
use memmap2::{Advice, Mmap};
use std::io::Write;

/// Page stride for pre-faulting. 4 KiB is the smallest common page size, so
/// touching every 4 KiB touches at least once per page on any platform.
const PAGE_SIZE: usize = 4096;
use std::path::Path;

/// File magic for a `.qidx` index.
const MAGIC: [u8; 8] = *b"PLQTIDX\0";
/// On-disk format version (bumped on any incompatible layout change).
/// Version 1 stored 32-bit float codes and three separate star sections.
const FORMAT_VERSION: u32 = 2;
/// Sentinel star id meaning "no id" (catalog star had `id == None`).
const NO_ID: u64 = u64::MAX;
/// Largest stored code value: a component spans `0..=CODE_LEVELS` over the
/// header's code range.
const CODE_LEVELS: f64 = 65535.0;
/// Scale of a stored unit-vector component: `1.0` is stored as this.
const UNIT_SCALE: f64 = 2_147_483_647.0;

/// Fixed-size file header. `#[repr(C)]` with naturally-aligned fields and no
/// padding (the 32-byte prefix is 8-aligned, so the `f64`/`u64` tail is too),
/// which keeps it a valid `Pod`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Header {
    magic: [u8; 8],
    version: u32,
    n_quads: u32,
    n_stars: u32,
    /// `HEALPix` depth of the build grid (uniformization meta; carried for tools).
    healpix_depth: u32,
    /// Brightest-per-cell cap used at build (uniformization meta).
    stars_per_cell: u32,
    _pad0: u32,
    /// Unused; written as zero.
    reserved: [f64; 2],
    diam_min: f64,
    diam_max: f64,
    off_quads: u64,
    off_stars: u64,
    /// Code value stored as 0, and as `CODE_LEVELS`.
    code_min: f64,
    code_max: f64,
}

const HEADER_SIZE: usize = size_of::<Header>();

/// One quad: its 4D hash code (each component scaled to 16 bits over the
/// header's code range) and the four stars it is built from, as indices into
/// the star section. Stored in implicit-median KD-tree order.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct QuadRec {
    star_ids: [u32; 4],
    code: [u16; 4],
}

impl QuadRec {
    /// The stored form of a quad: its code scaled to 16 bits per component.
    pub(crate) fn new(hash: &HashCode, star_ids: [u32; 4]) -> Self {
        let scale = CODE_LEVELS / (CODE_RANGE.1 - CODE_RANGE.0);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to 0..=65535"
        )]
        let code = hash
            .components
            .map(|c| ((c - CODE_RANGE.0) * scale).round().clamp(0.0, CODE_LEVELS) as u16);
        Self { star_ids, code }
    }
}

/// One star: catalog id (`NO_ID` = none), unit vector (each component scaled by
/// `UNIT_SCALE`) and magnitude. Stored in implicit-median 3D tree order (split
/// dim = `depth % 3`), so the section is both the star list and its search tree.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct StarRec {
    id: u64,
    xyz: [i32; 3],
    magnitude: f32,
}

/// Round a byte length up to the next 16-byte boundary (keeps every section
/// 16-aligned, so `bytemuck` slice casts out of the page-aligned mmap are sound).
const fn align16(n: usize) -> usize {
    (n + 15) & !15
}

/// Arrange `recs` in place into implicit-median KD-tree order: the node of any
/// sub-range `[lo, hi)` is its midpoint, partitioned so the left half holds the
/// smaller values in dimension `depth % 4`. Recursing the same way at search time
/// reproduces the tree without any stored child pointers.
fn arrange(recs: &mut [QuadRec], depth: u32) {
    if recs.len() <= 1 {
        return;
    }
    let dim = (depth % 4) as usize;
    let mid = recs.len() / 2;
    let _ = recs.select_nth_unstable_by_key(mid, |r| r.code[dim]);
    let (left, rest) = recs.split_at_mut(mid);
    arrange(left, depth + 1);
    arrange(&mut rest[1..], depth + 1);
}

/// Implicit-median arrange for the 3D star tree (split dim = `depth % 3`).
/// Each entry carries the star's index in the caller's list, so quad star
/// indices can be rewritten to the new order.
fn arrange_stars(nodes: &mut [(StarRec, u32)], depth: u32) {
    if nodes.len() <= 1 {
        return;
    }
    let dim = (depth % 3) as usize;
    let mid = nodes.len() / 2;
    let _ = nodes.select_nth_unstable_by_key(mid, |n| n.0.xyz[dim]);
    let (left, rest) = nodes.split_at_mut(mid);
    arrange_stars(left, depth + 1);
    arrange_stars(&mut rest[1..], depth + 1);
}

/// The stored form of a sky position: its unit vector, each component scaled by
/// `UNIT_SCALE` and rounded.
///
/// The position read back is the *direction* of the stored integer vector,
/// whose length is not exactly `UNIT_SCALE`. Rounding that direction again
/// could land one step away, so a star would drift a little on every rewrite.
/// The loop settles on an integer vector that
/// reproduces itself, which makes a write-read-write round trip exact.
fn pack_position(position: SkyCoord) -> [i32; 3] {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "|component| <= 1, so the scaled value fits an i32"
    )]
    let round = |v: [f64; 3]| v.map(|c| (c * UNIT_SCALE).round() as i32);
    let mut packed = round(position.to_unit_vector());
    for _ in 0..4 {
        let v = packed.map(f64::from);
        let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if norm == 0.0 {
            break;
        }
        let again = round(v.map(|c| c / norm));
        if again == packed {
            break;
        }
        packed = again;
    }
    packed
}

/// The sky position of a stored unit vector.
fn unpack_position(xyz: [i32; 3]) -> SkyCoord {
    let [x, y, z] = xyz.map(f64::from);
    let ra = y.atan2(x).to_degrees().rem_euclid(360.0);
    let dec = z.atan2(x.hypot(y)).to_degrees();
    SkyCoord::new_normalized(ra, dec)
}

/// The position a star has after being written to a `.qidx` file and read
/// back: the input rounded to the file's 0.1 milliarcsecond grid. Stable under
/// repetition (`stored_position(stored_position(p)) == stored_position(p)`).
#[must_use]
pub fn stored_position(position: SkyCoord) -> SkyCoord {
    unpack_position(pack_position(position))
}

/// A query unit vector in the stored integer scale, so the star-tree walks
/// compare it with the stored coordinates directly.
fn scaled_query(q: [f64; 3]) -> [f64; 3] {
    q.map(|c| c * UNIT_SCALE)
}

/// Squared Euclidean distance between a scaled query vector and a stored star,
/// in squared stored units (divide by `UNIT_SCALE` squared for a unit sphere).
fn dist2(q: &[f64; 3], xyz: [i32; 3]) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        let df = q[k] - f64::from(xyz[k]);
        d2 += df * df;
    }
    d2
}

/// Nearest-neighbor descent over the implicit-median 3D star tree on `[lo, hi)`.
/// Updates `best = (dist2, star_index)`. Visits the near child first, then the far
/// child only when the splitting plane is closer than the current best -- standard
/// KD nearest-neighbor pruning.
fn nn_recurse(
    stars: &[StarRec],
    q: &[f64; 3],
    lo: usize,
    hi: usize,
    depth: u32,
    best: &mut (f64, usize),
) {
    if lo >= hi {
        return;
    }
    let mid = lo + (hi - lo) / 2;
    let xyz = stars[mid].xyz;
    let d2 = dist2(q, xyz);
    if d2 < best.0 {
        *best = (d2, mid);
    }
    let dim = (depth % 3) as usize;
    let diff = q[dim] - f64::from(xyz[dim]);
    let (near_lo, near_hi, far_lo, far_hi) = if diff <= 0.0 {
        (lo, mid, mid + 1, hi)
    } else {
        (mid + 1, hi, lo, mid)
    };
    nn_recurse(stars, q, near_lo, near_hi, depth + 1, best);
    if diff * diff < best.0 {
        nn_recurse(stars, q, far_lo, far_hi, depth + 1, best);
    }
}

/// Write a `.qidx` file from a star list and its quads.
///
/// `quads` are `(hash_code, star_indices)` pairs; the star indices reference
/// `stars`. Quads and stars are both pre-sorted into KD-tree order here so the
/// reader never has to build a tree; the star indices are rewritten to the
/// stars' new order, so a reader sees the stars in a different order than
/// `stars`.
///
/// # Errors
/// Returns an error on I/O failure, or if a star index is out of range.
#[cfg(test)]
fn write_qidx<P: AsRef<Path>>(
    path: P,
    stars: &[Star],
    quads: &[(HashCode, [usize; 4])],
    diameter_range: (f64, f64),
    healpix_depth: u8,
    stars_per_cell: usize,
) -> PlatersResult<()> {
    let recs: Vec<QuadRec> = quads
        .iter()
        .map(|(hash, idx)| {
            // An index too large for a u32 becomes u32::MAX, which the range
            // check in `write_packed` rejects.
            QuadRec::new(hash, idx.map(|si| u32::try_from(si).unwrap_or(u32::MAX)))
        })
        .collect();
    write_packed(
        path.as_ref(),
        stars.iter(),
        recs,
        &Meta {
            diameter_range,
            healpix_depth,
            stars_per_cell,
        },
    )
}

/// The code range of every file: hash code components lie in [0, 1].
const CODE_RANGE: (f64, f64) = (0.0, 1.0);

/// Header values that describe a file's contents.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Meta {
    /// (min, max) quad diameter the index covers (degrees).
    pub(crate) diameter_range: (f64, f64),
    /// `HEALPix` build-grid depth.
    pub(crate) healpix_depth: u8,
    /// Brightest-per-cell cap used at build time.
    pub(crate) stars_per_cell: usize,
}

/// Write a `.qidx` file from stars and quads already in stored form
/// ([`QuadRec::new`]), so a whole-sky build never holds its quads in a wider
/// form. On entry each quad's star ids index `stars`; both are sorted into
/// tree order here and the ids rewritten to the stars' new order.
pub(crate) fn write_packed<'a>(
    path: &Path,
    stars: impl Iterator<Item = &'a Star>,
    mut recs: Vec<QuadRec>,
    meta: &Meta,
) -> PlatersResult<()> {
    // Stars into tree order, each with its input position;
    // `new_index[i]` is where input star `i` ends up.
    let mut nodes: Vec<(StarRec, u32)> = Vec::with_capacity(stars.size_hint().0);
    for star in stars {
        let original = u32::try_from(nodes.len())
            .map_err(|_| Error::ValueError("too many stars for one index file".to_string()))?;
        nodes.push((
            StarRec {
                id: star.id.unwrap_or(NO_ID),
                xyz: pack_position(star.position),
                magnitude: star.magnitude as f32,
            },
            original,
        ));
    }
    let n_stars = nodes.len();
    if u32::try_from(recs.len()).is_err() {
        return Err(Error::ValueError(
            "too many quads for one index file".to_string(),
        ));
    }
    arrange_stars(&mut nodes, 0);
    let mut new_index = vec![0_u32; n_stars];
    #[allow(clippy::cast_possible_truncation, reason = "star count fits u32")]
    for (pos, (_, original)) in nodes.iter().enumerate() {
        new_index[*original as usize] = pos as u32;
    }

    for rec in &mut recs {
        for slot in &mut rec.star_ids {
            let si = *slot as usize;
            if si >= n_stars {
                return Err(Error::ValueError(format!(
                    "quad star index {si} out of range (n_stars = {n_stars})"
                )));
            }
            *slot = new_index[si];
        }
    }
    drop(new_index);
    arrange(&mut recs, 0);

    let off_quads = align16(HEADER_SIZE);
    let off_stars = align16(off_quads + size_of_val(recs.as_slice()));
    let total = align16(off_stars + n_stars * size_of::<StarRec>());

    #[allow(clippy::cast_possible_truncation, reason = "counts checked above")]
    let header = Header {
        magic: MAGIC,
        version: FORMAT_VERSION,
        n_quads: recs.len() as u32,
        n_stars: n_stars as u32,
        healpix_depth: u32::from(meta.healpix_depth),
        stars_per_cell: meta.stars_per_cell as u32,
        _pad0: 0,
        reserved: [0.0; 2],
        diam_min: meta.diameter_range.0,
        diam_max: meta.diameter_range.1,
        off_quads: off_quads as u64,
        off_stars: off_stars as u64,
        code_min: CODE_RANGE.0,
        code_max: CODE_RANGE.1,
    };

    // Stream the sections out (padding each to its 16-aligned offset) rather
    // than assembling a second copy of the whole file in memory.
    // Written under a temporary name and renamed when complete, so a failed
    // build never leaves a truncated index behind.
    let tmp = path.with_extension("qidx.tmp");
    let io_err = |e: std::io::Error| {
        let _ = std::fs::remove_file(&tmp);
        Error::IOError(format!("writing {}: {e}", tmp.display()))
    };
    let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(io_err)?);
    let pad = |out: &mut std::io::BufWriter<std::fs::File>, bytes: usize| {
        out.write_all(&vec![0_u8; bytes])
    };
    let header_bytes = bytemuck::bytes_of(&header);
    out.write_all(header_bytes).map_err(io_err)?;
    pad(&mut out, off_quads - header_bytes.len()).map_err(io_err)?;
    let quad_bytes: &[u8] = bytemuck::cast_slice(recs.as_slice());
    out.write_all(quad_bytes).map_err(io_err)?;
    pad(&mut out, off_stars - off_quads - quad_bytes.len()).map_err(io_err)?;
    // Stars are written one record at a time, straight from the sorted nodes,
    // so no second copy of the star list is made.
    for (rec, _) in &nodes {
        out.write_all(bytemuck::bytes_of(rec)).map_err(io_err)?;
    }
    pad(&mut out, total - off_stars - n_stars * size_of::<StarRec>()).map_err(io_err)?;
    out.flush().map_err(io_err)?;
    drop(out);
    std::fs::rename(&tmp, path)
        .map_err(|e| Error::IOError(format!("finalizing {}: {e}", path.display())))?;
    Ok(())
}

/// A read-only, mmap'd, pre-sorted quad index. Searches run directly over the
/// mapped quad array; `quad_star_indices`/`quad_hash` and the star accessors
/// read records straight out of the mapping, so loading does no tree
/// construction.
#[derive(Debug)]
pub(crate) struct FlatCodeIndex {
    mmap: Mmap,
    n_quads: usize,
    n_stars: usize,
    off_quads: usize,
    off_stars: usize,
    /// Code value of a stored 0, and the size of one stored step.
    code_min: f64,
    code_step: f64,
    /// (min, max) quad diameter this index covers (degrees).
    pub(crate) diameter_range: (f64, f64),
    /// `HEALPix` build-grid depth.
    pub(crate) healpix_depth: u8,
    /// Brightest-per-cell cap used at build time.
    pub(crate) stars_per_cell: usize,
}

impl FlatCodeIndex {
    /// Open and validate a `.qidx` file, mapping it into memory.
    ///
    /// # Errors
    /// Returns an error if the file cannot be opened/mapped, the magic or version
    /// is wrong, or the section offsets do not fit the file.
    pub(crate) fn open<P: AsRef<Path>>(path: P) -> PlatersResult<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path)
            .map_err(|e| Error::IOError(format!("opening {}: {e}", path.display())))?;
        // SAFETY: we only ever read the mapping, and the file is a fixed index
        // artifact; a concurrent truncation would be a build/deploy bug, not a
        // normal condition.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| Error::IOError(format!("mmap {}: {e}", path.display())))?;

        if mmap.len() < HEADER_SIZE {
            return Err(Error::IOError(format!(
                "{}: too small to be a qidx file",
                path.display()
            )));
        }
        let header: Header = *bytemuck::from_bytes(&mmap[..HEADER_SIZE]);
        if header.magic != MAGIC {
            return Err(Error::IOError(format!(
                "{}: bad magic (not a qidx file)",
                path.display()
            )));
        }
        if header.version != FORMAT_VERSION {
            return Err(Error::IOError(format!(
                "{}: qidx version {} != supported {FORMAT_VERSION}; rebuild the index with \
                 this version's build tools",
                path.display(),
                header.version
            )));
        }

        let n_quads = header.n_quads as usize;
        let n_stars = header.n_stars as usize;
        let off_quads = header.off_quads as usize;
        let off_stars = header.off_stars as usize;
        let end = |off: usize, count: usize, rec: usize| {
            count
                .checked_mul(rec)
                .and_then(|bytes| off.checked_add(bytes))
        };
        let fits = [
            end(off_quads, n_quads, size_of::<QuadRec>()),
            end(off_stars, n_stars, size_of::<StarRec>()),
        ]
        .iter()
        .all(|e| e.is_some_and(|x| x <= mmap.len()));
        if !fits {
            return Err(Error::IOError(format!(
                "{}: section offsets exceed file length",
                path.display()
            )));
        }
        // The writer 16-aligns every section. Require that here so the
        // `bytemuck::cast_slice` accessors can never hit an alignment panic on a
        // corrupt or hand-crafted header (the mmap base is page-aligned, so a
        // 16-aligned offset is aligned for every record type).
        let aligned = [off_quads, off_stars]
            .iter()
            .all(|&off| off >= HEADER_SIZE && off % 16 == 0);
        if !aligned {
            return Err(Error::IOError(format!(
                "{}: misaligned section offsets",
                path.display()
            )));
        }
        let code_step = (header.code_max - header.code_min) / CODE_LEVELS;
        if !(code_step.is_finite() && code_step > 0.0) {
            return Err(Error::IOError(format!(
                "{}: invalid code range",
                path.display()
            )));
        }

        Ok(Self {
            mmap,
            n_quads,
            n_stars,
            off_quads,
            off_stars,
            code_min: header.code_min,
            code_step,
            diameter_range: (header.diam_min, header.diam_max),
            healpix_depth: header.healpix_depth as u8,
            stars_per_cell: header.stars_per_cell as usize,
        })
    }

    /// Force the whole mapping resident: advise the kernel we will need it, then
    /// touch one byte per page so the pages are faulted in now rather than on the
    /// first query (uniform latency from request #1). Returns the mapping size in
    /// bytes. Best-effort -- the advise is ignored where `madvise` is unavailable.
    #[must_use]
    pub(crate) fn prefault(&self) -> usize {
        let _ = self.mmap.advise(Advice::WillNeed);
        let bytes: &[u8] = &self.mmap;
        let mut acc: u8 = 0;
        let mut i = 0;
        while i < bytes.len() {
            acc = acc.wrapping_add(bytes[i]);
            i += PAGE_SIZE;
        }
        let _ = std::hint::black_box(acc);
        bytes.len()
    }

    fn quads(&self) -> &[QuadRec] {
        bytemuck::cast_slice(
            &self.mmap[self.off_quads..self.off_quads + self.n_quads * size_of::<QuadRec>()],
        )
    }

    fn stars(&self) -> &[StarRec] {
        bytemuck::cast_slice(
            &self.mmap[self.off_stars..self.off_stars + self.n_stars * size_of::<StarRec>()],
        )
    }

    fn star_of(rec: &StarRec) -> Star {
        Star {
            position: unpack_position(rec.xyz),
            magnitude: f64::from(rec.magnitude),
            id: (rec.id != NO_ID).then_some(rec.id),
            // The `.qidx` format does not store proper motions (index star
            // positions only feed quad matching + verification, whose
            // tolerances dwarf a decade of PM).
            proper_motion: None,
        }
    }

    /// Reconstruct catalog star `i` (file order) from its record, reading the
    /// mmap directly (no owned copy of the catalog).
    #[must_use]
    pub(crate) fn star(&self, i: usize) -> Star {
        Self::star_of(&self.stars()[i])
    }

    /// Number of quads in the index.
    #[must_use]
    pub(crate) fn num_quads(&self) -> usize {
        self.n_quads
    }

    /// Number of stars in the index.
    #[must_use]
    pub(crate) fn num_stars(&self) -> usize {
        self.n_stars
    }

    /// Materialize the star catalog (for building a [`crate::catalog_index::CatalogIndex`]
    /// and for verification). This is an `O(n_stars)` copy -- no tree construction.
    #[cfg(test)]
    pub(crate) fn catalog(&self) -> Vec<Star> {
        self.stars().iter().map(Self::star_of).collect()
    }

    /// All catalog stars within `radius_deg` of `center` (great-circle), via the
    /// star section's own tree order -- no spatial-tree build at solve time.
    #[must_use]
    pub(crate) fn stars_near(&self, center: SkyCoord, radius_deg: f64) -> Vec<Star> {
        let stars = self.stars();
        if stars.is_empty() {
            return Vec::new();
        }
        // Query and radius in the stored integer scale.
        let q = scaled_query(center.to_unit_vector());
        let r = chord_sq_for_angle(radius_deg.to_radians()).sqrt() * UNIT_SCALE;
        let r2 = r * r;
        let mut out = Vec::new();
        let mut stack: Vec<(usize, usize, u32)> = vec![(0, stars.len(), 0)];
        while let Some((lo, hi, depth)) = stack.pop() {
            if lo >= hi {
                continue;
            }
            let mid = lo + (hi - lo) / 2;
            let rec = &stars[mid];
            if dist2(&q, rec.xyz) <= r2 {
                out.push(Self::star_of(rec));
            }
            let dim = (depth % 3) as usize;
            let diff = q[dim] - f64::from(rec.xyz[dim]);
            if diff <= r {
                stack.push((lo, mid, depth + 1));
            }
            if diff >= -r {
                stack.push((mid + 1, hi, depth + 1));
            }
        }
        out
    }

    /// The single nearest catalog star to `sky`, with its great-circle distance in
    /// arcseconds (recomputed from the star's position). `None` only if the index
    /// has no stars.
    #[must_use]
    pub(crate) fn nearest(&self, sky: SkyCoord) -> Option<(Star, f64)> {
        let stars = self.stars();
        if stars.is_empty() {
            return None;
        }
        let q = scaled_query(sky.to_unit_vector());
        let mut best = (f64::INFINITY, 0_usize); // (dist2 in stored units, star index)
        nn_recurse(stars, &q, 0, stars.len(), 0, &mut best);
        let star = Self::star_of(&stars[best.1]);
        Some((star, sky.angular_distance(&star.position) * 3600.0))
    }

    /// The four catalog-star indices of quad `quad_idx` (in this index's catalog
    /// order, i.e. the order [`catalog`](Self::catalog) returns).
    #[must_use]
    pub(crate) fn quad_star_indices(&self, quad_idx: usize) -> [usize; 4] {
        self.quads()[quad_idx].star_ids.map(|id| id as usize)
    }

    /// The mean direction of quad `quad_idx`'s four stars as a unit vector, taken
    /// straight from the stored vectors (no trigonometry). The caller must have
    /// checked the quad's star indices against [`num_stars`](Self::num_stars).
    #[must_use]
    pub(crate) fn quad_centroid(&self, quad_idx: usize) -> [f64; 3] {
        let stars = self.stars();
        let ids = self.quads()[quad_idx].star_ids;
        let mut sum = [0.0_f64; 3];
        for id in ids {
            let xyz = stars[id as usize].xyz;
            for k in 0..3 {
                sum[k] += f64::from(xyz[k]);
            }
        }
        let norm = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
        if norm < 1e-3 {
            // Antipodal cancellation: no meaningful mean, use the first star.
            return stars[ids[0] as usize]
                .xyz
                .map(|c| f64::from(c) / UNIT_SCALE);
        }
        sum.map(|c| c / norm)
    }

    /// Find every quad whose code is within Euclidean `tolerance` of `query`,
    /// returning `(distance, quad_idx)` pairs. It walks the implicit-median tree,
    /// pruning a far subtree only when the split plane is more than `tolerance`
    /// away.
    #[must_use]
    pub(crate) fn search(&self, query: &[f64; 4], tolerance: f64) -> Vec<(f64, usize)> {
        let quads = self.quads();
        // Work in stored units: one step of the 16-bit code scale.
        let q = query.map(|c| (c - self.code_min) / self.code_step);
        let tol = tolerance / self.code_step;
        let tol2 = tol * tol;
        let mut out = Vec::new();
        // Explicit stack of (lo, hi, depth) sub-ranges to visit.
        let mut stack: Vec<(usize, usize, u32)> = vec![(0, quads.len(), 0)];
        while let Some((lo, hi, depth)) = stack.pop() {
            if lo >= hi {
                continue;
            }
            let mid = lo + (hi - lo) / 2;
            let c = quads[mid].code;
            let mut d2 = 0.0;
            for k in 0..4 {
                let df = q[k] - f64::from(c[k]);
                d2 += df * df;
            }
            if d2 <= tol2 {
                out.push((d2.sqrt() * self.code_step, mid));
            }
            let dim = (depth % 4) as usize;
            let diff = q[dim] - f64::from(c[dim]);
            if diff <= tol {
                stack.push((lo, mid, depth + 1));
            }
            if diff >= -tol {
                stack.push((mid + 1, hi, depth + 1));
            }
        }
        out
    }

    /// The hash code of quad `quad_idx` (as stored, to one 16-bit step).
    #[must_use]
    pub(crate) fn quad_hash(&self, quad_idx: usize) -> HashCode {
        let c = self.quads()[quad_idx].code;
        HashCode::new_unchecked(c.map(|v| self.code_min + f64::from(v) * self.code_step))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng_codes(n: usize) -> Vec<[f64; 4]> {
        // Deterministic pseudo-random codes in [0, 1)^4 (no rand dep needed).
        let mut s = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1_u64 << 53) as f64
        };
        (0..n).map(|_| [next(), next(), next(), next()]).collect()
    }

    #[test]
    fn open_rejects_files_that_are_not_a_current_index() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("platers_reject_{}.qidx", std::process::id()));
        let stars: Vec<Star> = (0..8)
            .map(|i| Star::with_id(f64::from(i), 0.0, 10.0, 0))
            .collect();
        let quads = vec![(HashCode::new_unchecked([0.1, 0.2, 0.3, 0.4]), [0, 1, 2, 3])];
        write_qidx(&path, &stars, &quads, (0.1, 0.2), 5, 10).unwrap();
        let good = std::fs::read(&path).unwrap();
        assert!(FlatCodeIndex::open(&path).is_ok());

        // Another format version (the version follows the 8-byte magic).
        let mut other_version = good.clone();
        other_version[8] ^= 0xff;
        std::fs::write(&path, &other_version).unwrap();
        let err = FlatCodeIndex::open(&path).unwrap_err().to_string();
        assert!(err.contains("version"), "{err}");

        // Not an index at all.
        let mut bad_magic = good.clone();
        bad_magic[0] ^= 0xff;
        std::fs::write(&path, &bad_magic).unwrap();
        assert!(FlatCodeIndex::open(&path).is_err());

        // Cut short, in the header and in the data.
        for len in [10, good.len() - 8] {
            std::fs::write(&path, &good[..len]).unwrap();
            assert!(FlatCodeIndex::open(&path).is_err(), "length {len}");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn flat_search_matches_bruteforce() {
        let codes = rng_codes(2000);
        let stars: Vec<Star> = (0..codes.len() * 4)
            .map(|i| Star::with_id(i as f64 % 360.0, 0.0, 10.0, i as u64))
            .collect();
        let quads: Vec<(HashCode, [usize; 4])> = codes
            .iter()
            .enumerate()
            .map(|(i, c)| {
                (
                    HashCode::new_unchecked(*c),
                    [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3],
                )
            })
            .collect();

        let dir = std::env::temp_dir().join(format!("qidx_eq_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.qidx");
        write_qidx(&path, &stars, &quads, (0.1, 0.2), 5, 10).unwrap();
        let flat = FlatCodeIndex::open(&path).unwrap();

        let tol = 0.03;
        for q in rng_codes(200) {
            // The tree search must return exactly the codes a brute-force scan
            // finds within `tol`. Compare the SET of stored code-vectors (the
            // flat file is re-sorted, so indices differ). Codes are stored in
            // steps of 1/65535, so the scan is over the stored values.
            let found = flat.search(&q, tol);
            for &(distance, idx) in &found {
                let stored = flat.quad_hash(idx).components;
                let d2: f64 = q.iter().zip(&stored).map(|(a, b)| (a - b) * (a - b)).sum();
                assert!((distance - d2.sqrt()).abs() < 1e-12);
            }
            let mut a: Vec<[u16; 4]> = found
                .into_iter()
                .map(|(_, idx)| flat.quads()[idx].code)
                .collect();
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "test codes are in [0, 1)"
            )]
            let stored = |c: &[f64; 4]| c.map(|v| (v * CODE_LEVELS).round() as u16);
            let mut b: Vec<[u16; 4]> = codes
                .iter()
                .map(stored)
                .filter(|c| {
                    let d2: f64 = q
                        .iter()
                        .zip(c.iter())
                        .map(|(a, b)| {
                            let df = a * CODE_LEVELS - f64::from(*b);
                            df * df
                        })
                        .sum();
                    d2 <= (tol * CODE_LEVELS) * (tol * CODE_LEVELS)
                })
                .collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "flat vs brute-force mismatch for query {q:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stored_codes_are_within_one_step() {
        let codes = rng_codes(500);
        let stars: Vec<Star> = (0..4).map(|i| Star::new(f64::from(i), 0.0, 10.0)).collect();
        let quads: Vec<(HashCode, [usize; 4])> = codes
            .iter()
            .map(|c| (HashCode::new_unchecked(*c), [0, 1, 2, 3]))
            .collect();
        let dir = std::env::temp_dir().join(format!("qidx_code_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.qidx");
        write_qidx(&path, &stars, &quads, (0.1, 0.2), 5, 10).unwrap();
        let flat = FlatCodeIndex::open(&path).unwrap();
        // Every input code is found at a distance of at most half a step per
        // component (1e-5 is far below the 0.01 matching tolerance).
        for c in &codes {
            let nearest = flat
                .search(c, 2e-5)
                .into_iter()
                .map(|(d, _)| d)
                .fold(f64::INFINITY, f64::min);
            assert!(nearest <= 1.6e-5, "code {c:?} stored {nearest} away");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stored_positions_are_exact_under_rewrite() {
        let mut s = 0x0BAD_5EED_0000_0001_u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1_u64 << 53) as f64
        };
        let mut worst = 0.0_f64;
        for i in 0..20_000 {
            // Include the poles and the RA wrap.
            let p = match i {
                0 => SkyCoord::new_normalized(0.0, 90.0),
                1 => SkyCoord::new_normalized(123.0, -90.0),
                2 => SkyCoord::new_normalized(359.999_999_99, 0.0),
                _ => SkyCoord::new_normalized(next() * 360.0, next() * 180.0 - 90.0),
            };
            let once = stored_position(p);
            worst = worst.max(p.angular_distance(&once) * 3.6e6);
            let twice = stored_position(once);
            assert_eq!(
                (once.ra.to_bits(), once.dec.to_bits()),
                (twice.ra.to_bits(), twice.dec.to_bits()),
                "position {p:?} moved on rewrite"
            );
        }
        // Milliarcseconds: the stored grid is about 0.1 mas.
        assert!(worst < 0.15, "worst rounding {worst} mas");
    }

    #[test]
    fn roundtrip_catalog_and_quads() {
        let stars = vec![
            Star::with_id(10.0, 20.0, 9.5, 42),
            Star::new(11.0, 20.0, 10.0),
            Star::with_id(12.0, 21.0, 8.0, 7),
            Star::with_id(13.0, 19.0, 11.0, 9),
        ];
        let quads = vec![(HashCode::new_unchecked([0.1, 0.2, 0.3, 0.4]), [0, 1, 2, 3])];
        let dir = std::env::temp_dir().join(format!("qidx_rt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.qidx");
        write_qidx(&path, &stars, &quads, (0.1, 0.2), 5, 10).unwrap();

        let flat = FlatCodeIndex::open(&path).unwrap();
        assert_eq!(flat.num_quads(), 1);
        assert_eq!(flat.num_stars(), 4);
        assert_eq!(flat.diameter_range, (0.1, 0.2));

        // The file keeps the stars in its own (tree) order; the quad's star
        // indices follow them, so the quad still names the same four stars in
        // the same order.
        let cat = flat.catalog();
        assert_eq!(cat.len(), 4);
        let quad_stars = flat.quad_star_indices(0).map(|i| cat[i]);
        for (got, want) in quad_stars.iter().zip(&stars) {
            assert_eq!(got.id, want.id);
            assert!(got.position.angular_distance(&want.position) * 3.6e6 < 0.15);
            assert!((got.magnitude - want.magnitude).abs() < 1e-6);
            assert_eq!(flat.star(flat.quad_star_indices(0)[0]).id, stars[0].id);
        }
        let code = flat.quad_hash(0).components;
        for (got, want) in code.iter().zip([0.1, 0.2, 0.3, 0.4]) {
            assert!((got - want).abs() < 1e-5);
        }
    }

    #[test]
    fn star_tree_matches_bruteforce() {
        // Pseudo-random stars over the sphere; compare the mmap'd star tree's
        // nearest + stars_near against brute force.
        let mut s = 0xDEAD_BEEF_0000_0001_u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1_u64 << 53) as f64
        };
        let stars: Vec<Star> = (0..3000_u32)
            .map(|i| Star::with_id(next() * 360.0, next() * 180.0 - 90.0, 10.0, u64::from(i)))
            .collect();
        let quads = vec![(HashCode::new_unchecked([0.1, 0.2, 0.3, 0.4]), [0, 1, 2, 3])];

        let dir = std::env::temp_dir().join(format!("qidx_star_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.qidx");
        write_qidx(&path, &stars, &quads, (0.1, 0.2), 5, 10).unwrap();
        let flat = FlatCodeIndex::open(&path).unwrap();

        for _ in 0..100 {
            let query = SkyCoord::new_normalized(next() * 360.0, next() * 180.0 - 90.0);

            // nearest: same star id as a brute-force scan.
            let (got, _d) = flat.nearest(query).unwrap();
            let bf = stars
                .iter()
                .min_by(|a, b| {
                    query
                        .angular_distance(&a.position)
                        .total_cmp(&query.angular_distance(&b.position))
                })
                .unwrap();
            assert_eq!(got.id, bf.id, "nearest mismatch at {query:?}");

            // stars_near: same SET of ids as a brute-force radius scan.
            let radius = 5.0;
            let mut tree_ids: Vec<u64> = flat
                .stars_near(query, radius)
                .iter()
                .filter_map(|s| s.id)
                .collect();
            let mut bf_ids: Vec<u64> = stars
                .iter()
                .filter(|s| query.angular_distance(&s.position) <= radius)
                .filter_map(|s| s.id)
                .collect();
            tree_ids.sort_unstable();
            bf_ids.sort_unstable();
            assert_eq!(tree_ids, bf_ids, "stars_near mismatch at {query:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
