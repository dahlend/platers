//! Index-building subcommands: `build-catalog` and `build-index`.
//!
//! The pipeline is catalog export -> star catalog (Parquet) -> one all-sky
//! `.qidx` file per scale tier.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, ValueEnum};
use platers_core::build::catalog_import::{
    import_catalog, CatalogSource, GaiaDr3, ImportFilter, Tycho2,
};
use platers_core::build::{tier_ladder, tiers_for_field, AllSkyBuilder, IndexConfig, Tier};
use platers_core::{
    load_catalog_parquet, save_catalog_parquet, types::SkyCoord, Error, PlatersResult,
};

#[derive(Copy, Clone, Debug, ValueEnum)]
enum Source {
    /// Gaia DR3 `gaia_source` export (CSV); magnitude = Gaia G.
    Gaia,
    /// Tycho-2 (`VizieR`, I/259) export (TSV); magnitude = Johnson V from VT/BT.
    Tycho2,
}

/// Arguments for `platers-cli build-catalog`.
#[derive(Args, Debug)]
pub(crate) struct BuildCatalogArgs {
    /// Source catalog format.
    #[arg(long, value_enum)]
    source: Source,

    /// Input file: a delimited export with a header row. Use `-` for stdin.
    #[arg(short, long)]
    input: PathBuf,

    /// Output Parquet path.
    #[arg(short, long)]
    output: PathBuf,

    /// Faintest magnitude to keep (in the source's band).
    #[arg(long, default_value = "12.5")]
    max_mag: f64,

    /// Brightest magnitude to keep (optional).
    #[arg(long)]
    min_mag: Option<f64>,

    /// Region cone center RA (deg). The three cone options go together.
    #[arg(long, requires = "center_dec", requires = "radius_deg")]
    center_ra: Option<f64>,
    /// Region cone center Dec (deg).
    #[arg(long, requires = "center_ra", requires = "radius_deg")]
    center_dec: Option<f64>,
    /// Region cone radius (deg).
    #[arg(long, requires = "center_ra", requires = "center_dec")]
    radius_deg: Option<f64>,

    /// Field delimiter override (default: per source -- `,` for Gaia, tab for Tycho-2).
    #[arg(long)]
    delimiter: Option<char>,
}

/// Guess the field delimiter from the first non-comment, non-empty line of a
/// file by counting candidates. Returns `None` for stdin (`-`) or on read error.
fn detect_delimiter(input: &Path) -> Option<u8> {
    use std::io::BufRead;
    if input.as_os_str() == "-" {
        return None;
    }
    let file = File::open(input).ok()?;
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let t = line.trim_start();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        return (*b",\t;|")
            .into_iter()
            .max_by_key(|&d| line.bytes().filter(|&b| b == d).count())
            .filter(|&d| line.bytes().any(|b| b == d));
    }
    None
}

/// Ingest a source catalog export and write the star catalog `build-index` reads.
pub(crate) fn build_catalog(cli: &BuildCatalogArgs) -> PlatersResult<()> {
    let source: Box<dyn CatalogSource> = match cli.source {
        Source::Gaia => Box::new(GaiaDr3),
        Source::Tycho2 => Box::new(Tycho2),
    };

    // Delimiter: explicit override, else auto-detect from the file's header
    // (VizieR returns comma-CSV via TAP but tab-TSV via asu-tsv), else the
    // source's default.
    let delimiter = match cli.delimiter {
        Some(c) => u8::try_from(c).map_err(|_| {
            Error::ValueError("--delimiter must be a single-byte (ASCII) character".to_string())
        })?,
        None => detect_delimiter(&cli.input).unwrap_or_else(|| source.default_delimiter()),
    };

    let region = match (cli.center_ra, cli.center_dec, cli.radius_deg) {
        (Some(ra), Some(dec), Some(r)) => Some((SkyCoord::new_normalized(ra, dec), r)),
        _ => None,
    };
    let filter = ImportFilter {
        max_mag: Some(cli.max_mag),
        min_mag: cli.min_mag,
        region,
    };

    println!(
        "Source: {} (magnitude band: {})",
        source.name(),
        source.magnitude_band()
    );
    println!("Magnitude limit: <= {}", cli.max_mag);
    if let Some((c, r)) = filter.region {
        println!("Region: {:.3} deg of ({:.4}, {:.4})", r, c.ra, c.dec);
    }

    let reader: Box<dyn Read> = if cli.input.as_os_str() == "-" {
        Box::new(std::io::stdin().lock())
    } else {
        Box::new(BufReader::new(File::open(&cli.input).map_err(|e| {
            Error::IOError(format!("opening input {}: {e}", cli.input.display()))
        })?))
    };

    let (stars, stats) = import_catalog(reader, delimiter, source.as_ref(), &filter)?;

    println!(
        "Read {} records -> kept {} (filtered {}, unparsed {})",
        stats.read, stats.kept, stats.filtered, stats.unparsed
    );

    if stars.is_empty() {
        return Err(Error::InsufficientData(
            "no stars kept -- check the source format, delimiter, and magnitude limit".to_string(),
        ));
    }

    save_catalog_parquet(&cli.output, &stars)
        .map_err(|e| Error::IOError(format!("writing {}: {e}", cli.output.display())))?;
    println!("Wrote {} stars to {}", stars.len(), cli.output.display());
    Ok(())
}

/// Arguments for `platers-cli build-index`.
#[derive(Args)]
pub(crate) struct BuildIndexArgs {
    /// Input catalog file (Parquet format)
    #[arg(short, long)]
    catalog: PathBuf,

    /// Output directory for the index files
    #[arg(short, long)]
    output: PathBuf,

    /// Minimum quad diameter (arcminutes)
    #[arg(long, default_value = "2.0")]
    min_scale_arcmin: f64,

    /// Maximum quad diameter (degrees)
    #[arg(long, default_value = "1.0")]
    max_scale_deg: f64,

    /// Stars kept per disk whose diameter is a tier's largest quad. Sets each
    /// tier's stellar density in units of its own quad size, so every tier holds
    /// the same number of (brightest) stars per field it serves. This is the
    /// default density rule.
    #[arg(long, default_value = "5.0")]
    stars_per_disk: f64,

    /// Use one stellar density for every tier instead, in stars per square
    /// degree. Overrides --stars-per-disk.
    #[arg(long)]
    target_density: Option<f64>,

    /// Use a flat number of stars per `HEALPix` cell instead. Overrides
    /// --stars-per-disk; ignored when --target-density is set.
    #[arg(long)]
    stars_per_cell: Option<usize>,

    /// Quads per (largest quad diameter)^2 of sky, in every tier.
    #[arg(long, default_value_t = platers_core::build::builder::DEFAULT_QUADS_PER_DIAMETER_SQ)]
    quads_per_diameter_sq: f64,

    /// Most quads one star may join before cells are filled without the cap.
    /// 0 disables the cap.
    #[arg(long, default_value_t = platers_core::build::builder::DEFAULT_MAX_STAR_REUSE)]
    max_star_reuse: usize,

    /// Build only the tiers a field of this width (arcminutes, short side) uses
    /// first: those whose largest quad spans 30% to 60% of it. May be repeated
    /// to cover several instruments. Without it, every tier is built.
    #[arg(long)]
    fov_arcmin: Vec<f64>,
}

/// Build one all-sky `.qidx` file for every requested scale tier.
pub(crate) fn build_index(cli: &BuildIndexArgs) -> PlatersResult<()> {
    tracing_subscriber::fmt::init();
    println!("Building index from {}", cli.catalog.display());
    let start = Instant::now();
    let catalog = load_catalog_parquet(&cli.catalog)
        .map_err(|e| Error::IOError(format!("Failed to load catalog: {e}")))?;
    println!(
        "Loaded {} stars in {:.2}s",
        catalog.len(),
        start.elapsed().as_secs_f64()
    );

    let base_config = IndexConfig {
        stars_per_cell: cli
            .stars_per_cell
            .unwrap_or(IndexConfig::default().stars_per_cell),
        target_density_per_deg2: cli.target_density,
        stars_per_disk: (cli.target_density.is_none() && cli.stars_per_cell.is_none())
            .then_some(cli.stars_per_disk),
        quads_per_diameter_sq: cli.quads_per_diameter_sq,
        max_star_reuse: if cli.max_star_reuse == 0 {
            usize::MAX
        } else {
            cli.max_star_reuse
        },
        ..IndexConfig::default()
    };
    if let Some(d) = cli.target_density {
        println!("Targeting uniform stellar density {d} stars/deg^2 (per-tier stars_per_cell)");
    } else if let Some(n) = cli.stars_per_cell {
        println!("Keeping a flat {n} stars per cell in every tier");
    } else {
        println!(
            "Targeting {} stars per largest-quad disk in every tier",
            cli.stars_per_disk
        );
    }

    let ladder = tier_ladder(cli.min_scale_arcmin, cli.max_scale_deg);
    let tiers: Vec<Tier> = if cli.fov_arcmin.is_empty() {
        ladder
    } else {
        let mut picked: Vec<Tier> = Vec::new();
        for &fov in &cli.fov_arcmin {
            let for_fov = tiers_for_field(&ladder, fov / 60.0);
            let names: Vec<String> = for_fov
                .iter()
                .map(|t| format!("n{:02}", t.number))
                .collect();
            println!("Field {fov}' uses tiers [{}]", names.join(", "));
            if for_fov.len() < 2 {
                println!(
                    "  warning: the ladder ({}' to {} deg quads) has fewer than two tiers for this field",
                    cli.min_scale_arcmin, cli.max_scale_deg
                );
            }
            for t in for_fov {
                if !picked.iter().any(|p| p.number == t.number) {
                    picked.push(t);
                }
            }
        }
        picked.sort_by_key(|t| t.number);
        picked
    };
    if tiers.is_empty() {
        return Err(Error::ValueError(
            "no scale tier to build for the requested field width(s) and quad-diameter range"
                .to_string(),
        ));
    }

    let builder = AllSkyBuilder::new(catalog, base_config);
    let start = Instant::now();
    let paths = builder.build_tiers(&cli.output, &tiers)?;
    if paths.is_empty() {
        return Err(Error::InsufficientData(
            "no index file was written: the catalog gave no quads in any requested tier"
                .to_string(),
        ));
    }

    println!(
        "Built {} index files in {:.2}s -> {}",
        paths.len(),
        start.elapsed().as_secs_f64(),
        cli.output.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Catalog {
        #[command(flatten)]
        args: BuildCatalogArgs,
    }

    #[derive(Parser)]
    struct Index {
        #[command(flatten)]
        args: BuildIndexArgs,
    }

    const CATALOG: [&str; 7] = [
        "x", "--source", "tycho2", "--input", "in", "--output", "out",
    ];

    #[test]
    fn a_region_cone_needs_all_three_options() {
        let with = |extra: &[&str]| Catalog::try_parse_from(CATALOG.iter().chain(extra));
        assert!(with(&[]).is_ok());
        assert!(with(&["--center-dec", "10", "--radius-deg", "5"]).is_err());
        assert!(with(&["--center-ra", "10"]).is_err());
        assert!(with(&["--radius-deg", "5"]).is_err());
        let full = with(&["--center-ra", "1", "--center-dec", "2", "--radius-deg", "3"]);
        assert!(full.is_ok());
    }

    #[test]
    fn the_default_density_rule_is_stars_per_disk() {
        let cli = Index::try_parse_from(["x", "--catalog", "c", "--output", "o"])
            .ok()
            .map(|c| c.args);
        assert!(cli.is_some_and(|a| a.stars_per_disk == 5.0
            && a.target_density.is_none()
            && a.stars_per_cell.is_none()));
    }
}
