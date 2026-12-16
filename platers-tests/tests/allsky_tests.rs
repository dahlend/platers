//! All-sky index files: build them from the fixture catalog, then solve a field
//! against them with and without a position hint.

use platers_core::build::{AllSkyBuilder, IndexConfig};
use platers_core::{
    index::IndexSet, query::PositionHint, DetectedField, PlateSolver, QueryConfig, ScaleRange,
    VerificationConfig,
};
use platers_tests::test_utils::{
    generate_test_case, validate_solution, TestCaseConfig, TestHarness,
};

fn lenient_verification() -> VerificationConfig {
    VerificationConfig {
        sigma_arcsec: 2.0,
        background_density_per_sqdeg: 1000.0,
        match_radius_arcsec: 5.0,
        min_matches: 4,
        log_odds_threshold: 10.0,
        max_stars_to_verify: 100,
        ..Default::default()
    }
}

#[test]
fn allsky_build_and_solve() {
    let harness = TestHarness::new().expect("Failed to create test harness");

    // Build the index from the catalog into a unique temp dir.
    let dir = std::env::temp_dir().join(format!("platers_allsky_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let builder = AllSkyBuilder::new(harness.catalog().to_vec(), IndexConfig::default());
    let paths = builder
        .build_all_scales(&dir, 3.0, 0.4)
        .expect("index build failed");
    assert!(!paths.is_empty(), "build should emit files");
    assert!(
        paths.iter().all(|p| p
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("allsky_"))),
        "index files should be named allsky_*"
    );
    let index = IndexSet::load_from_directory(&dir).expect("load index");
    assert_eq!(index.len(), paths.len(), "one tier per file");

    let config = TestCaseConfig::new()
        .center(180.0, 45.0)
        .fov(2048.0 / 60.0, 1489.0 / 60.0)
        .image_size(2048, 1489)
        .rotation(20.0)
        .stars(60)
        .noise(0.3)
        .seed(4);
    let (stars, gt) =
        generate_test_case(&config, harness.catalog()).expect("Failed to generate test case");
    let field = DetectedField::new(stars, config.image_width, config.image_height);

    // With a position hint, and blind (no hint): both must find the field.
    let hint = PositionHint {
        ra: 180.0,
        dec: 45.0,
        radius: 1.0,
    };
    for (label, position_hint) in [("hinted", Some(hint)), ("blind", None)] {
        let qc = QueryConfig {
            max_stars_for_quads: 50,
            max_quads_to_try: 50000,
            max_hypotheses: 10000,
            hash_code_tolerance: 0.01,
            observation_epoch: None,
            scale_hint: Some(ScaleRange::from_nominal(config.pixel_scale_arcsec(), 0.1)),
            position_hint,
        };
        let result = PlateSolver::with_verification(index.clone(), qc, lenient_verification())
            .solve(&field)
            .unwrap_or_else(|e| panic!("{label} solve failed: {e}"));
        let v = validate_solution(&result.wcs, &gt);
        assert!(
            v.position_error_arcsec < 3.0,
            "{label} solve inaccurate: {:.3}\"",
            v.position_error_arcsec
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Build with the CLI's default density rule (stars per quad-sized disk).
fn default_density_index(tag: &str) -> (std::path::PathBuf, IndexSet) {
    let harness = TestHarness::new().expect("Failed to create test harness");
    let dir = std::env::temp_dir().join(format!("platers_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let config = IndexConfig {
        stars_per_disk: Some(5.0),
        ..IndexConfig::default()
    };
    let paths = AllSkyBuilder::new(harness.catalog().to_vec(), config)
        .build_all_scales(&dir, 3.0, 0.6)
        .expect("index build failed");
    assert!(!paths.is_empty(), "build should emit files");
    let index = IndexSet::load_from_directory(&dir).expect("load index");
    (dir, index)
}

#[test]
fn solves_with_no_scale_and_no_position() {
    let harness = TestHarness::new().expect("Failed to create test harness");
    let (dir, index) = default_density_index("noscale");

    let config = TestCaseConfig::new()
        .center(180.0, 45.0)
        .fov(2048.0 / 60.0, 1489.0 / 60.0)
        .image_size(2048, 1489)
        .rotation(140.0)
        .stars(60)
        .noise(0.3)
        .seed(11);
    let (stars, gt) =
        generate_test_case(&config, harness.catalog()).expect("Failed to generate test case");
    let field = DetectedField::new(stars, config.image_width, config.image_height);

    let qc = QueryConfig {
        scale_hint: None,
        position_hint: None,
        ..QueryConfig::default()
    };
    let result = PlateSolver::with_verification(index, qc, lenient_verification())
        .solve(&field)
        .expect("solve with no hints failed");
    let v = validate_solution(&result.wcs, &gt);
    assert!(
        v.position_error_arcsec < 3.0,
        "inaccurate: {:.3}\"",
        v.position_error_arcsec
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_wide_frame_solves_in_either_orientation() {
    // Three times wider than tall: tier choice must follow the short side, so
    // the same field solves whichever way the detector is turned.
    let harness = TestHarness::new().expect("Failed to create test harness");
    let (dir, index) = default_density_index("wide");

    for (width, height) in [(3000_usize, 1000_usize), (1000, 3000)] {
        let config = TestCaseConfig::new()
            .center(180.0, 45.0)
            .fov(width as f64 / 60.0, height as f64 / 60.0)
            .image_size(width, height)
            .rotation(20.0)
            .stars(60)
            .noise(0.3)
            .seed(5);
        let (stars, gt) =
            generate_test_case(&config, harness.catalog()).expect("Failed to generate test case");
        let field = DetectedField::new(stars, width, height);
        let qc = QueryConfig {
            scale_hint: Some(ScaleRange::from_nominal(config.pixel_scale_arcsec(), 0.1)),
            position_hint: None,
            ..QueryConfig::default()
        };
        let result = PlateSolver::with_verification(index.clone(), qc, lenient_verification())
            .solve(&field)
            .unwrap_or_else(|e| panic!("{width}x{height} solve failed: {e}"));
        let v = validate_solution(&result.wcs, &gt);
        assert!(
            v.position_error_arcsec < 3.0,
            "{width}x{height} inaccurate: {:.3}\"",
            v.position_error_arcsec
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
