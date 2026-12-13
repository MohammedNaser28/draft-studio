//! Consolidated benchmark module (test-only): fixtures, harnesses, and emit helpers.
//! Schema/statistics/environment reporting stays in the lib (`crate::perf_report`).

pub(crate) mod fixtures;
mod harnesses;

use std::path::PathBuf;

fn perf_emit_json(harness: &str, runs: Vec<draft_studio::perf_report::BenchmarkRun>) {
    let env = draft_studio::perf_report::capture_environment_metadata(
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        serde_json::json!({"harness": harness}),
    );
    let bundle = draft_studio::perf_report::BenchmarkArtifactBundle {
        schema_version: draft_studio::perf_report::PERF_SCHEMA_VERSION,
        environment: env,
        benchmarks: runs,
    };
    let out = std::env::var("DRAFT_PERF_JSON_OUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::PathBuf::from(format!("target/perf-harness/{}.json", harness))
        });
    if let Some(parent) = out.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match serde_json::to_string_pretty(&bundle) {
        Ok(json) => {
            let _ = std::fs::write(&out, &json);
            eprintln!("[perf-json] harness={harness} path={}", out.display());
        }
        Err(e) => eprintln!("[perf-json] harness={harness} serialize_error={e}"),
    }
}

fn perf_build_profile() -> String {
    if cfg!(debug_assertions) {
        "debug".to_string()
    } else {
        "release".to_string()
    }
}

fn perf_report_line(
    name: &str,
    doc_strokes: usize,
    verts: usize,
    indices: usize,
    vbytes: u64,
    ibytes: u64,
) {
    eprintln!(
        "[perf-harness] {name}: strokes={doc_strokes} static_verts={verts} static_indices={indices} static_vbo={vbytes}B static_ebo={ibytes}B total_static={}",
        vbytes + ibytes
    );
}
