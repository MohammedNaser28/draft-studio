//! Machine-readable performance benchmark reporting utilities.
//!
//! This module is intentionally small and has no dependency on application state.
//! It provides:
//! - deterministic statistics helpers,
//! - a stable JSON schema for benchmark results,
//! - best-effort environment metadata capture,
//! - artifact path conventions.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Schema version for benchmark JSON artifacts.
pub const PERF_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchmarkRun {
    pub schema_version: u32,
    pub benchmark_name: String,
    pub generated_at_unix_ms: u64,
    pub commit_hash: Option<String>,
    pub build_profile: String,
    pub duration_unit: String,
    pub dataset: DatasetDescriptor,
    pub iterations: u32,
    pub stats: TimingStats,
    pub buffer_sizes: Option<BufferSizeReport>,
    pub counters: serde_json::Value,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetDescriptor {
    pub id: String,
    pub stroke_count: usize,
    pub points_per_stroke: usize,
    pub brush_distribution: Vec<String>,
    pub layer_count: usize,
    pub object_distribution: serde_json::Value,
    pub eraser_overlap: String,
    pub seed: Option<u64>,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TimingStats {
    pub min_ms: f64,
    pub avg_ms: f64,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub sample_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BufferSizeReport {
    pub static_vertex_count: usize,
    pub static_index_count: usize,
    pub static_vbo_bytes: u64,
    pub static_ebo_bytes: u64,
    pub static_total_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EnvironmentMetadata {
    pub schema_version: u32,
    pub captured_at_unix_ms: u64,
    pub commit_hash: Option<String>,
    pub rustc_version: Option<String>,
    pub cargo_version: Option<String>,
    pub os: String,
    pub arch: String,
    pub kernel: Option<String>,
    pub cpu: Option<String>,
    pub ram_bytes: Option<u64>,
    pub gpu: Option<String>,
    pub gpu_driver: Option<String>,
    pub build_profile: String,
    pub benchmark_config: serde_json::Value,
    pub unavailable: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchmarkArtifactBundle {
    pub schema_version: u32,
    pub environment: EnvironmentMetadata,
    pub benchmarks: Vec<BenchmarkRun>,
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub fn percentile_ms(samples: &[f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p = p.clamp(0.0, 1.0);
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub fn compute_timing_stats(samples_ms: &[f64]) -> TimingStats {
    let mut valid: Vec<f64> = samples_ms
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if valid.is_empty() {
        return TimingStats {
            min_ms: 0.0,
            avg_ms: 0.0,
            median_ms: 0.0,
            p95_ms: 0.0,
            max_ms: 0.0,
            sample_count: 0,
        };
    }
    valid.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let sum: f64 = valid.iter().sum();
    let n = valid.len();
    let median_ms = percentile_ms(&valid, 0.5);
    let p95_ms = percentile_ms(&valid, 0.95);
    TimingStats {
        min_ms: valid[0],
        avg_ms: sum / n as f64,
        median_ms,
        p95_ms,
        max_ms: *valid.last().unwrap_or(&0.0),
        sample_count: n,
    }
}

pub fn artifact_dir_name(date_yyyy_mm_dd: &str, short_commit: &str) -> String {
    format!("{}_{}", date_yyyy_mm_dd, short_commit)
}

pub fn default_artifact_dir(
    base: impl AsRef<Path>,
    date_yyyy_mm_dd: &str,
    short_commit: &str,
) -> PathBuf {
    base.as_ref()
        .join("docs")
        .join("baselines")
        .join(artifact_dir_name(date_yyyy_mm_dd, short_commit))
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

pub fn detect_commit_hash() -> Option<String> {
    command_output("git", &["rev-parse", "--short", "HEAD"])
}

pub fn capture_environment_metadata(
    build_profile: &str,
    benchmark_config: serde_json::Value,
) -> EnvironmentMetadata {
    let mut unavailable = Vec::new();
    let commit_hash = detect_commit_hash();
    let rustc_version = command_output("rustc", &["--version"]).or_else(|| {
        unavailable.push("rustc_version".into());
        None
    });
    let cargo_version = command_output("cargo", &["--version"]).or_else(|| {
        unavailable.push("cargo_version".into());
        None
    });
    let kernel = command_output("uname", &["-srmo"]).or_else(|| {
        unavailable.push("kernel".into());
        None
    });
    let cpu = command_output("sh", &["-lc", "LC_ALL=C lscpu 2>/dev/null | grep -m1 'Model name' | sed 's/Model name:[[:space:]]*//' "])
        .or_else(|| command_output("sh", &["-lc", "cat /proc/cpuinfo | grep -m1 'model name' | cut -d: -f2- | sed 's/^ //' "]))
        .or_else(|| { unavailable.push("cpu".into()); None });
    let ram_bytes = command_output(
        "sh",
        &[
            "-lc",
            "cat /proc/meminfo | grep -m1 MemTotal | awk '{print $2*1024}' ",
        ],
    )
    .and_then(|s| s.trim().parse::<u64>().ok())
    .or_else(|| {
        unavailable.push("ram_bytes".into());
        None
    });
    let gpu = command_output("sh", &["-lc", "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n1"])
        .or_else(|| command_output("sh", &["-lc", "lspci 2>/dev/null | grep -Ei 'vga|3d|display' | head -n1 | sed 's/^.*: //' "]))
        .or_else(|| { unavailable.push("gpu".into()); None });
    let gpu_driver = command_output(
        "sh",
        &[
            "-lc",
            "nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1",
        ],
    )
    .or_else(|| {
        unavailable.push("gpu_driver".into());
        None
    });

    EnvironmentMetadata {
        schema_version: PERF_SCHEMA_VERSION,
        captured_at_unix_ms: now_unix_ms(),
        commit_hash,
        rustc_version,
        cargo_version,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        kernel,
        cpu,
        ram_bytes,
        gpu,
        gpu_driver,
        build_profile: build_profile.to_string(),
        benchmark_config,
        unavailable,
    }
}

pub fn write_json_pretty<T: Serialize>(path: impl AsRef<Path>, value: &T) -> std::io::Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(path, json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_compute_min_avg_median_p95_max() {
        let samples = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        let s = compute_timing_stats(&samples);
        assert_eq!(s.sample_count, 5);
        assert!((s.min_ms - 10.0).abs() < 1e-9);
        assert!((s.max_ms - 50.0).abs() < 1e-9);
        assert!((s.avg_ms - 30.0).abs() < 1e-9);
        assert!((s.median_ms - 30.0).abs() < 1e-9);
        assert!((s.p95_ms - 50.0).abs() < 1e-9);
    }

    #[test]
    fn percentile_handles_empty_and_unsorted() {
        assert_eq!(percentile_ms(&[], 0.95), 0.0);
        let s = compute_timing_stats(&[5.0, 1.0, 2.0]);
        assert!((s.min_ms - 1.0).abs() < 1e-9);
        assert!((s.median_ms - 2.0).abs() < 1e-9);
        assert!((s.max_ms - 5.0).abs() < 1e-9);
    }

    #[test]
    fn artifact_dir_name_is_stable() {
        assert_eq!(
            artifact_dir_name("2026-12-12", "abcd123"),
            "2026-12-12_abcd123"
        );
        let p = default_artifact_dir("/tmp/opencode/x", "2026-12-12", "abcd123");
        assert!(p.ends_with("docs/baselines/2026-12-12_abcd123"));
    }

    #[test]
    fn benchmark_run_json_round_trip() {
        let run = BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "w5.pan_zoom".to_string(),
            generated_at_unix_ms: 1,
            commit_hash: Some("abc".into()),
            build_profile: "release".into(),
            duration_unit: "ms".into(),
            dataset: DatasetDescriptor {
                id: "strokes_1000_overlap_false".into(),
                stroke_count: 1000,
                points_per_stroke: 14,
                brush_distribution: vec!["Pen".into(), "FountainPen".into()],
                layer_count: 1,
                object_distribution: serde_json::json!({"strokes":1000}),
                eraser_overlap: "none".into(),
                seed: Some(42),
                description: "deterministic".into(),
            },
            iterations: 10,
            stats: compute_timing_stats(&[1.0, 2.0, 3.0]),
            buffer_sizes: Some(BufferSizeReport {
                static_vertex_count: 10,
                static_index_count: 12,
                static_vbo_bytes: 100,
                static_ebo_bytes: 48,
                static_total_bytes: 148,
            }),
            counters: serde_json::json!({"hits":1}),
            notes: vec![],
        };
        let json = serde_json::to_string(&run).unwrap();
        let back: BenchmarkRun = serde_json::from_str(&json).unwrap();
        assert_eq!(back, run);
    }
}
