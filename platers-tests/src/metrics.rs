//! Performance and validation metrics collection.

/// Simple metrics for a single solve attempt (for parametric testing)
#[derive(Debug, Clone)]
pub struct SolveMetrics {
    /// Whether the solve succeeded
    pub solved: bool,
    /// Total solve time in milliseconds
    pub solve_time_ms: u64,
    /// Position error in arcseconds
    pub position_error_arcsec: f64,
    /// Scale error as percentage
    pub scale_error_percent: f64,
    /// Rotation error in degrees
    pub rotation_error_deg: f64,
    /// Number of hypotheses tested
    pub num_hypotheses: usize,
    /// Number of matched stars
    pub num_matches: usize,
}

/// Aggregate statistics across multiple solves (for parametric testing)
#[derive(Debug, Clone)]
pub struct ParametricMetrics {
    /// Total number of tests run
    pub num_tests: usize,
    /// Number of successful solves
    pub num_solved: usize,
    /// Number of failed solves
    pub num_failed: usize,
    /// Solve rate as a percentage
    pub solve_rate_percent: f64,

    /// Mean solve time (ms)
    pub mean_solve_time_ms: f64,
    /// Median solve time (ms)
    pub median_solve_time_ms: f64,
    /// 95th-percentile solve time (ms)
    pub solve_time_p95: f64,

    /// Median position error (arcsec) - for solved cases only
    pub position_error_p50: f64,
    /// 95th-percentile position error (arcsec) - for solved cases only
    pub position_error_p95: f64,

    /// Median scale error (percent) - for solved cases only
    pub scale_error_p50: f64,
    /// 95th-percentile scale error (percent) - for solved cases only
    pub scale_error_p95: f64,

    /// Median rotation error (degrees) - for solved cases only
    pub rotation_error_p50: f64,
    /// 95th-percentile rotation error (degrees) - for solved cases only
    pub rotation_error_p95: f64,

    /// Mean number of hypotheses tested (solved cases only)
    pub mean_hypotheses: f64,
}

impl ParametricMetrics {
    /// Compute aggregate statistics from a collection of solve metrics
    ///
    /// # Panics
    /// Panics if any recorded metric is NaN (float comparisons are unwrapped).
    #[must_use]
    pub fn from_results(results: &[SolveMetrics]) -> Self {
        let num_tests = results.len();
        let num_solved = results.iter().filter(|r| r.solved).count();
        let num_failed = num_tests - num_solved;
        let solve_rate_percent = if num_tests > 0 {
            (num_solved as f64 / num_tests as f64) * 100.0
        } else {
            0.0
        };

        // Timing statistics (all tests)
        let mut solve_times: Vec<f64> = results.iter().map(|r| r.solve_time_ms as f64).collect();
        solve_times.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let mean_solve_time_ms = if solve_times.is_empty() {
            0.0
        } else {
            solve_times.iter().sum::<f64>() / solve_times.len() as f64
        };
        let median_solve_time_ms = percentile(&solve_times, 50.0);
        let solve_time_p95 = percentile(&solve_times, 95.0);

        // Accuracy statistics (solved cases only)
        let solved_results: Vec<_> = results.iter().filter(|r| r.solved).collect();

        let mut position_errors: Vec<f64> = solved_results
            .iter()
            .map(|r| r.position_error_arcsec)
            .collect();
        position_errors.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let mut scale_errors: Vec<f64> = solved_results
            .iter()
            .map(|r| r.scale_error_percent)
            .collect();
        scale_errors.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let mut rotation_errors: Vec<f64> = solved_results
            .iter()
            .map(|r| r.rotation_error_deg)
            .collect();
        rotation_errors.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let position_error_p50 = percentile(&position_errors, 50.0);
        let position_error_p95 = percentile(&position_errors, 95.0);
        let scale_error_p50 = percentile(&scale_errors, 50.0);
        let scale_error_p95 = percentile(&scale_errors, 95.0);
        let rotation_error_p50 = percentile(&rotation_errors, 50.0);
        let rotation_error_p95 = percentile(&rotation_errors, 95.0);

        let mean_hypotheses = if solved_results.is_empty() {
            0.0
        } else {
            solved_results
                .iter()
                .map(|r| r.num_hypotheses as f64)
                .sum::<f64>()
                / solved_results.len() as f64
        };

        Self {
            num_tests,
            num_solved,
            num_failed,
            solve_rate_percent,
            mean_solve_time_ms,
            median_solve_time_ms,
            solve_time_p95,
            position_error_p50,
            position_error_p95,
            scale_error_p50,
            scale_error_p95,
            rotation_error_p50,
            rotation_error_p95,
            mean_hypotheses,
        }
    }
}

/// Calculate percentile from sorted data.
#[allow(clippy::cast_sign_loss, reason = "percentile p is in [0, 100]")]
fn percentile(sorted_data: &[f64], p: f64) -> f64 {
    if sorted_data.is_empty() {
        return 0.0;
    }
    let idx = (p / 100.0 * (sorted_data.len() - 1) as f64).round() as usize;
    sorted_data[idx.min(sorted_data.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_percentile() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(percentile(&data, 0.0), 1.0);
        assert_eq!(percentile(&data, 50.0), 3.0);
        assert_eq!(percentile(&data, 100.0), 5.0);
    }
}
