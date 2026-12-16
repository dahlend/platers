//! Index building.
//!
//! This module builds the quad-based `.qidx` indices used for blind astrometric
//! calibration. [`AllSkyBuilder`] writes one all-sky file per scale tier; a solve
//! loads the tiers that suit its field. The on-disk format is
//! [`crate::flatindex`].

pub mod allsky;
pub mod builder;
pub mod catalog_import;

pub use allsky::{tier_ladder, tiers_for_field, AllSkyBuilder, Tier};
pub use builder::{IndexBuilder, IndexConfig, IndexedQuad};
pub use catalog_import::{
    import_catalog, CatalogSource, GaiaDr3, ImportFilter, ImportStats, Tycho2,
};
