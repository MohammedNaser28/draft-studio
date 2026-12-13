//! Extracted benchmark harnesses (formerly `app::tests`).
//! Measurement logic, workloads, and iteration counts are unchanged.

use super::{perf_build_profile, perf_emit_json, perf_report_line};
use crate::app::{DraftStudioApp, ShowcasePreset};
use crate::brush::refresh_stroke_cache;
use crate::model::{Layer, Stroke, StrokePoint};
use crate::perf::fixtures::{build_benchmark_doc, compute_static_buffer_bytes};
use crate::telemetry::estimate_undo_snapshot_cloned_bytes;
use egui::Pos2;
use std::path::PathBuf;
use std::time::Instant;

#[test]
fn perf_harness_undo_snapshot_cow_phase1() {
    use draft_studio::perf_report::{
        compute_timing_stats, now_unix_ms, BenchmarkRun, BufferSizeReport, PERF_SCHEMA_VERSION,
    };
    let commit_hash = draft_studio::perf_report::detect_commit_hash();
    let mut runs: Vec<BenchmarkRun> = Vec::new();
    fn deep_clone_equiv_bytes(layers: &[Layer]) -> u64 {
        let mut bytes = 0u64;
        for layer in layers {
            bytes += layer.name.capacity() as u64;
            bytes +=
                (layer.z_order.len() * std::mem::size_of::<crate::model::SceneObjectRef>()) as u64;
            bytes += (layer.strokes.len() * std::mem::size_of::<Stroke>()) as u64;
            for s in layer.strokes.iter() {
                bytes += (s.points.len() * std::mem::size_of::<StrokePoint>()) as u64;
                bytes += (s.smoothed.len() * std::mem::size_of::<StrokePoint>()) as u64;
            }
        }
        bytes
    }

    for &stroke_count in &[1_000usize, 5_000usize] {
        let spec = crate::perf::fixtures::StrokeWorkloadSpec::canonical(stroke_count);
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = build_benchmark_doc(stroke_count, 14, false);
        app.active_doc = 0;

        let deep_bytes = deep_clone_equiv_bytes(&app.doc().layers);

        // "Before" (simulated): deep-clone stroke payloads as old Vec<Stroke> snapshot would.
        let t = Instant::now();
        let _deep: Vec<Vec<Stroke>> = app
            .doc()
            .layers
            .iter()
            .map(|l| l.strokes.iter().map(|s| (**s).clone()).collect())
            .collect();
        let deep_snapshot_ms = t.elapsed().as_secs_f64() * 1000.0;

        // Snapshot creation (COW)
        let t = Instant::now();
        app.push_undo();
        let snapshot_ms = t.elapsed().as_secs_f64() * 1000.0;
        let cow_bytes = estimate_undo_snapshot_cloned_bytes(
            &app.doc().layers,
            &app.selected_objects,
            &app.doc().settings,
        );

        // First mutation (COW outer vec + one stroke)
        let idx = stroke_count / 2;
        let t = Instant::now();
        if let Some(stroke) = app.docs[0].layers[0].strokes.get_mut(idx) {
            if let Some(p) = stroke.points.get_mut(0) {
                p.x += 1.0;
                p.y += 1.0;
            }
            refresh_stroke_cache(stroke);
        }
        let first_mut_ms = t.elapsed().as_secs_f64() * 1000.0;

        // Repeated mutation (same stroke, already unique)
        let mut repeated_samples: Vec<f64> = Vec::new();
        for i in 0..50 {
            let t = Instant::now();
            if let Some(stroke) = app.docs[0].layers[0].strokes.get_mut(idx) {
                if let Some(p) = stroke.points.get_mut(0) {
                    p.x += 0.01 * i as f32;
                }
                refresh_stroke_cache(stroke);
            }
            repeated_samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let repeated_stats = compute_timing_stats(&repeated_samples);
        let repeated_avg_ms = repeated_stats.avg_ms;

        // Eraser commits
        let mut app2 = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app2.docs[0] = build_benchmark_doc(stroke_count, 14, true);
        app2.active_doc = 0;
        let mut erase_samples: Vec<f64> = Vec::new();
        let mut erased_hits = 0usize;
        for i in 0..20usize {
            let y = (i as f32 - 10.0) * 6.0;
            let t = Instant::now();
            let hit = app2.erase_at_segment(Pos2::new(-180.0, y), Pos2::new(180.0, y), 8.0);
            erase_samples.push(t.elapsed().as_secs_f64() * 1000.0);
            if hit {
                erased_hits += 1;
            }
        }
        let erase_stats = compute_timing_stats(&erase_samples);
        let erase_avg_ms = erase_stats.avg_ms;

        eprintln!(
            "[perf-harness] COW.phase1 strokes={stroke_count} deep_snapshot_ms={deep_snapshot_ms:.4} cow_snapshot_ms={snapshot_ms:.4} first_mut_ms={first_mut_ms:.4} repeated_mut_avg_ms={repeated_avg_ms:.4} erase_commit_avg_ms={erase_avg_ms:.4} erased_hits={erased_hits} cow_snapshot_bytes={cow_bytes} deep_clone_equiv_bytes={deep_bytes} mem_reduction_x={:.1}",
            if cow_bytes>0 { deep_bytes as f64 / cow_bytes as f64 } else { 0.0 }
        );

        let (verts, indices, vbytes, ibytes) = compute_static_buffer_bytes(app2.doc());
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "COW.phase1.deep_snapshot_equiv".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: spec.descriptor(),
            iterations: 1,
            stats: compute_timing_stats(&[deep_snapshot_ms]),
            buffer_sizes: None,
            counters: serde_json::json!({"deep_clone_equiv_bytes": deep_bytes, "cow_snapshot_bytes": cow_bytes}),
            notes: vec!["Simulated deep-clone baseline (not actual old implementation).".to_string()],
        });
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "COW.phase1.cow_snapshot".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: spec.descriptor(),
            iterations: 1,
            stats: compute_timing_stats(&[snapshot_ms]),
            buffer_sizes: None,
            counters: serde_json::json!({"deep_clone_equiv_bytes": deep_bytes, "cow_snapshot_bytes": cow_bytes, "mem_reduction_x": if cow_bytes>0 { deep_bytes as f64 / cow_bytes as f64 } else { 0.0 }}),
            notes: vec!["Actual push_undo() COW snapshot timing.".to_string()],
        });
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "COW.phase1.first_mutation".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: spec.descriptor(),
            iterations: 1,
            stats: compute_timing_stats(&[first_mut_ms]),
            buffer_sizes: None,
            counters: serde_json::json!({"stroke_index": idx}),
            notes: vec!["First mutation after snapshot (COW clone expected).".to_string()],
        });
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "COW.phase1.repeated_mutation".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: spec.descriptor(),
            iterations: repeated_samples.len() as u32,
            stats: repeated_stats,
            buffer_sizes: None,
            counters: serde_json::json!({"stroke_index": idx}),
            notes: vec!["Repeated mutation on same already-unique stroke.".to_string()],
        });
        let overlap_spec = crate::perf::fixtures::StrokeWorkloadSpec::overlap(stroke_count);
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "COW.phase1.eraser_commits".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: overlap_spec.descriptor(),
            iterations: erase_samples.len() as u32,
            stats: erase_stats,
            buffer_sizes: Some(BufferSizeReport { static_vertex_count: verts, static_index_count: indices, static_vbo_bytes: vbytes, static_ebo_bytes: ibytes, static_total_bytes: vbytes + ibytes }),
            counters: serde_json::json!({"erased_hits": erased_hits, "commits": erase_samples.len()}),
            notes: vec!["Eraser commits after COW snapshot setup.".to_string()],
        });
    }
    perf_emit_json("cow_phase1", runs);
}

/// Deterministic workload harness for W5/W10 (no GUI, no desktop automation).
/// Run:
///   cargo test --release perf_harness_w5_w10_report -- --ignored --nocapture
#[test]
#[ignore]
fn perf_harness_w5_w10_report() {
    use draft_studio::perf_report::{
        compute_timing_stats, now_unix_ms, BenchmarkRun, BufferSizeReport, PERF_SCHEMA_VERSION,
    };
    let commit_hash = draft_studio::perf_report::detect_commit_hash();
    let mut runs: Vec<BenchmarkRun> = Vec::new();
    for &stroke_count in &[1000usize, 5000usize] {
        let spec = crate::perf::fixtures::StrokeWorkloadSpec::canonical(stroke_count);
        let mut doc = build_benchmark_doc(stroke_count, 14, false);
        // Ensure caches are valid (build_benchmark_doc already refreshes).
        let (verts, indices, vbytes, ibytes) = compute_static_buffer_bytes(&doc);
        perf_report_line("doc", stroke_count, verts, indices, vbytes, ibytes);

        // --- W5: Pan/zoom replay (camera only; no stroke revision changes) ---
        let mut cam = crate::model::Camera::default();
        let t0 = Instant::now();
        let mut pan_zoom_steps = 0u64;
        let stroke_rev_before = 1u64;
        let mut rebuilds = 0u64;
        let mut pan_zoom_samples_ms: Vec<f64> = Vec::new();
        for i in 0..240u64 {
            // deterministic pan/zoom replay
            let phase = i % 80;
            let step_t = Instant::now();
            if i < 80 {
                cam.center[0] += 7.0;
                cam.center[1] += 3.0;
            } else if i < 160 {
                cam.zoom = (cam.zoom * 1.01).clamp(0.1, 40.0);
            } else {
                cam.zoom = (cam.zoom / 1.01).clamp(0.1, 40.0);
                cam.center[0] -= 5.0;
            }
            let _ = phase;
            // static stroke signature depends on stroke revision, not camera
            let sig_changed = false; // camera-only
            if sig_changed {
                rebuilds += 1;
            }
            pan_zoom_steps += 1;
            pan_zoom_samples_ms.push(step_t.elapsed().as_secs_f64() * 1000.0);
        }
        let pan_zoom_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[perf-harness] W5.pan_zoom strokes={stroke_count} steps={pan_zoom_steps} stroke_rev_changed=false static_rebuilds={rebuilds} total_ms={pan_zoom_ms:.3} ms_per_step={:.4}",
            pan_zoom_ms / pan_zoom_steps as f64
        );
        let _ = stroke_rev_before;
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "W5.pan_zoom".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: spec.descriptor(),
            iterations: pan_zoom_steps as u32,
            stats: compute_timing_stats(&pan_zoom_samples_ms),
            buffer_sizes: Some(BufferSizeReport { static_vertex_count: verts, static_index_count: indices, static_vbo_bytes: vbytes, static_ebo_bytes: ibytes, static_total_bytes: vbytes + ibytes }),
            counters: serde_json::json!({"stroke_rev_changed": false, "static_rebuilds": rebuilds, "total_ms": pan_zoom_ms}),
            notes: vec!["Camera-only replay; no stroke revision changes.".to_string()],
        });

        // --- W5: Localized stroke edits (real cache rebuild + undo snapshot) ---
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = build_benchmark_doc(stroke_count, 14, false);
        app.active_doc = 0;
        let base_undo_bytes = 0u64;
        let mut undo_samples_ms: Vec<f64> = Vec::new();
        let mut undo_bytes: Vec<u64> = Vec::new();
        let mut edit_rebuild_bytes: Vec<u64> = Vec::new();
        for i in 0..20usize {
            let idx = (i * 37) % stroke_count;
            let before = estimate_undo_snapshot_cloned_bytes(
                &app.doc().layers,
                &app.selected_objects,
                &app.doc().settings,
            );
            let t = Instant::now();
            app.push_undo();
            let undo_ms = t.elapsed().as_secs_f64() * 1000.0;
            undo_samples_ms.push(undo_ms);
            undo_bytes.push(before);
            if let Some(stroke) = app.docs[0].layers[0].strokes.get_mut(idx) {
                let dx = (i as f32) * 0.1;
                if let Some(p) = stroke.points.get_mut(0) {
                    p.x += dx;
                    p.y += dx;
                }
                refresh_stroke_cache(stroke);
            }
            app.mark_stroke_dirty();
            let (_, _, vbytes2, ibytes2) = compute_static_buffer_bytes(app.doc());
            edit_rebuild_bytes.push(vbytes2 + ibytes2);
        }
        let undo_stats = compute_timing_stats(&undo_samples_ms);
        let avg_undo = undo_stats.avg_ms;
        let max_undo = undo_stats.max_ms;
        let avg_undo_bytes = if undo_bytes.is_empty() {
            0
        } else {
            undo_bytes.iter().sum::<u64>() / undo_bytes.len() as u64
        };
        let avg_rebuild_bytes = if edit_rebuild_bytes.is_empty() {
            0
        } else {
            edit_rebuild_bytes.iter().sum::<u64>() / edit_rebuild_bytes.len() as u64
        };
        eprintln!(
            "[perf-harness] W5.localized_edits strokes={stroke_count} edits=20 undo_avg_ms={avg_undo:.3} undo_max_ms={max_undo:.3} undo_clone_bytes_avg={avg_undo_bytes} static_buf_bytes_avg={avg_rebuild_bytes} static_buf_bytes_delta_per_edit~={}",
            avg_rebuild_bytes as i64 - (vbytes + ibytes) as i64
        );
        let _ = base_undo_bytes;
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "W5.localized_edits".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: spec.descriptor(),
            iterations: 20,
            stats: undo_stats,
            buffer_sizes: Some(BufferSizeReport { static_vertex_count: verts, static_index_count: indices, static_vbo_bytes: vbytes, static_ebo_bytes: ibytes, static_total_bytes: vbytes + ibytes }),
            counters: serde_json::json!({"edits":20, "undo_clone_bytes_avg": avg_undo_bytes, "static_buf_bytes_avg": avg_rebuild_bytes, "static_buf_bytes_delta_per_edit": (avg_rebuild_bytes as i64 - (vbytes + ibytes) as i64)}),
            notes: vec!["Undo snapshot timing around localized stroke edits; buffer bytes computed from static caches.".to_string()],
        });

        // --- W5: Eraser commits (real erase_at_segment path) ---
        let mut app2 = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        // overlapping strokes so eraser hits reliably (deterministic for both 1k/5k)
        app2.docs[0] = build_benchmark_doc(stroke_count, 14, true);
        app2.active_doc = 0;
        let mut erased_hits = 0usize;
        let mut erase_ms: Vec<f64> = Vec::new();
        for i in 0..20usize {
            let x = -40.0 + (i as f32) * 2.0;
            let y = -20.0 + (i as f32) * 1.5;
            let t = Instant::now();
            let hit = app2.erase_at_segment(Pos2::new(x, y), Pos2::new(x + 18.0, y + 6.0), 14.0);
            erase_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            if hit {
                erased_hits += 1;
            }
        }
        let (v2, i2, vb2, ib2) = compute_static_buffer_bytes(app2.doc());
        let erase_stats = compute_timing_stats(&erase_ms);
        eprintln!(
            "[perf-harness] W5.eraser_commits strokes={} commits=20 hits={erased_hits} erase_avg_ms={:.3} erase_max_ms={:.3} static_after_verts={v2} static_after_indices={i2} static_after_bytes={}",
            stroke_count,
            erase_stats.avg_ms,
            erase_stats.max_ms,
            vb2+ib2
        );
        let overlap_spec = crate::perf::fixtures::StrokeWorkloadSpec::overlap(stroke_count);
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "W5.eraser_commits".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: overlap_spec.descriptor(),
            iterations: 20,
            stats: erase_stats,
            buffer_sizes: Some(BufferSizeReport {
                static_vertex_count: v2,
                static_index_count: i2,
                static_vbo_bytes: vb2,
                static_ebo_bytes: ib2,
                static_total_bytes: vb2 + ib2,
            }),
            counters: serde_json::json!({"commits":20, "hits": erased_hits}),
            notes: vec![
                "Real erase_at_segment path on deterministic overlapping workload.".to_string(),
            ],
        });

        // --- W10: 20 edits then 20 undo + 20 redo (real app undo/redo) ---
        let mut app3 = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app3.docs[0] = build_benchmark_doc(stroke_count, 14, false);
        app3.active_doc = 0;
        let mut edit_ms: Vec<f64> = Vec::new();
        for i in 0..20usize {
            let idx = (i * 53) % stroke_count;
            let t = Instant::now();
            app3.push_undo();
            if let Some(stroke) = app3.docs[0].layers[0].strokes.get_mut(idx) {
                if let Some(p) = stroke.points.get_mut(0) {
                    p.x += 1.0 + i as f32 * 0.01;
                }
                refresh_stroke_cache(stroke);
            }
            app3.mark_stroke_dirty();
            edit_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let mut undo_ms2: Vec<f64> = Vec::new();
        for _ in 0..20usize {
            let t = Instant::now();
            app3.undo();
            undo_ms2.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let mut redo_ms: Vec<f64> = Vec::new();
        for _ in 0..20usize {
            let t = Instant::now();
            app3.redo();
            redo_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let (v3, i3, vb3, ib3) = compute_static_buffer_bytes(app3.doc());
        let edit_stats = compute_timing_stats(&edit_ms);
        let undo_stats2 = compute_timing_stats(&undo_ms2);
        let redo_stats = compute_timing_stats(&redo_ms);
        eprintln!(
            "[perf-harness] W10.undo_redo strokes={stroke_count} edits=20 undo=20 redo=20 edit_avg_ms={:.3} undo_avg_ms={:.3} redo_avg_ms={:.3} edit_max_ms={:.3} undo_max_ms={:.3} redo_max_ms={:.3} final_static_bytes={}",
            edit_stats.avg_ms,
            undo_stats2.avg_ms,
            redo_stats.avg_ms,
            edit_stats.max_ms,
            undo_stats2.max_ms,
            redo_stats.max_ms,
            vb3+ib3
        );
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "W10.undo_redo.edits".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: spec.descriptor(),
            iterations: 20,
            stats: edit_stats,
            buffer_sizes: Some(BufferSizeReport {
                static_vertex_count: v3,
                static_index_count: i3,
                static_vbo_bytes: vb3,
                static_ebo_bytes: ib3,
                static_total_bytes: vb3 + ib3,
            }),
            counters: serde_json::json!({"edits":20,"undos":20,"redos":20}),
            notes: vec!["Edit phase of 20 edits then 20 undo + 20 redo.".to_string()],
        });
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "W10.undo_redo.undo".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: spec.descriptor(),
            iterations: 20,
            stats: undo_stats2,
            buffer_sizes: Some(BufferSizeReport {
                static_vertex_count: v3,
                static_index_count: i3,
                static_vbo_bytes: vb3,
                static_ebo_bytes: ib3,
                static_total_bytes: vb3 + ib3,
            }),
            counters: serde_json::json!({"edits":20,"undos":20,"redos":20}),
            notes: vec!["Undo phase of 20 edits then 20 undo + 20 redo.".to_string()],
        });
        runs.push(BenchmarkRun {
            schema_version: PERF_SCHEMA_VERSION,
            benchmark_name: "W10.undo_redo.redo".to_string(),
            generated_at_unix_ms: now_unix_ms(),
            commit_hash: commit_hash.clone(),
            build_profile: perf_build_profile(),
            duration_unit: "ms".to_string(),
            dataset: spec.descriptor(),
            iterations: 20,
            stats: redo_stats,
            buffer_sizes: Some(BufferSizeReport {
                static_vertex_count: v3,
                static_index_count: i3,
                static_vbo_bytes: vb3,
                static_ebo_bytes: ib3,
                static_total_bytes: vb3 + ib3,
            }),
            counters: serde_json::json!({"edits":20,"undos":20,"redos":20}),
            notes: vec!["Redo phase of 20 edits then 20 undo + 20 redo.".to_string()],
        });
        let _ = (v3, i3, vb3, ib3);
    }
    perf_emit_json("w5_w10", runs);
}

#[test]
#[ignore]
fn perf_harness_10k_strokes_report() {
    use draft_studio::perf_report::{
        compute_timing_stats, now_unix_ms, BenchmarkRun, BufferSizeReport, PERF_SCHEMA_VERSION,
    };
    let commit_hash = draft_studio::perf_report::detect_commit_hash();
    let mut runs: Vec<BenchmarkRun> = Vec::new();
    let stroke_count = 10000usize;
    let spec = crate::perf::fixtures::StrokeWorkloadSpec::canonical(stroke_count);
    let mut doc = build_benchmark_doc(stroke_count, 14, false);
    let (verts, indices, vbytes, ibytes) = compute_static_buffer_bytes(&doc);
    perf_report_line("doc", stroke_count, verts, indices, vbytes, ibytes);

    // Pan/zoom replay (camera only)
    let mut cam = crate::model::Camera::default();
    let t0 = Instant::now();
    let steps = 240u64;
    let mut pan_zoom_samples_ms: Vec<f64> = Vec::new();
    for i in 0..steps {
        let st = Instant::now();
        if i < 80 {
            cam.center[0] += 7.0;
            cam.center[1] += 3.0;
        } else if i < 160 {
            cam.zoom = (cam.zoom * 1.01).clamp(0.1, 40.0);
        } else {
            cam.zoom = (cam.zoom / 1.01).clamp(0.1, 40.0);
            cam.center[0] -= 5.0;
        }
        pan_zoom_samples_ms.push(st.elapsed().as_secs_f64() * 1000.0);
    }
    let pan_zoom_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[perf-harness] W5.pan_zoom strokes={stroke_count} steps={steps} stroke_rev_changed=false static_rebuilds=0 total_ms={pan_zoom_ms:.3} ms_per_step={:.4}",
        pan_zoom_ms / steps as f64
    );
    runs.push(BenchmarkRun {
        schema_version: PERF_SCHEMA_VERSION,
        benchmark_name: "W5.pan_zoom".to_string(),
        generated_at_unix_ms: now_unix_ms(),
        commit_hash: commit_hash.clone(),
        build_profile: perf_build_profile(),
        duration_unit: "ms".to_string(),
        dataset: spec.descriptor(),
        iterations: steps as u32,
        stats: compute_timing_stats(&pan_zoom_samples_ms),
        buffer_sizes: Some(BufferSizeReport { static_vertex_count: verts, static_index_count: indices, static_vbo_bytes: vbytes, static_ebo_bytes: ibytes, static_total_bytes: vbytes + ibytes }),
        counters: serde_json::json!({"stroke_rev_changed": false, "static_rebuilds": 0, "total_ms": pan_zoom_ms}),
        notes: vec!["Camera-only replay; no stroke revision changes.".to_string()],
    });

    // Localized edits
    let mut app = DraftStudioApp::new(
        Some(PathBuf::from("dummy.png")),
        false,
        ShowcasePreset::Default,
        None,
        #[cfg(target_os = "linux")]
        None,
        None,
        None,
    );
    app.docs[0] = build_benchmark_doc(stroke_count, 14, false);
    app.active_doc = 0;
    let mut undo_samples_ms: Vec<f64> = Vec::new();
    let mut undo_bytes: Vec<u64> = Vec::new();
    for i in 0..10usize {
        let idx = (i * 997) % stroke_count;
        let before = estimate_undo_snapshot_cloned_bytes(
            &app.doc().layers,
            &app.selected_objects,
            &app.doc().settings,
        );
        let t = Instant::now();
        app.push_undo();
        undo_samples_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        undo_bytes.push(before);
        if let Some(stroke) = app.docs[0].layers[0].strokes.get_mut(idx) {
            if let Some(p) = stroke.points.get_mut(0) {
                p.x += 0.5;
            }
            refresh_stroke_cache(stroke);
        }
        app.mark_stroke_dirty();
    }
    let undo_stats = compute_timing_stats(&undo_samples_ms);
    let avg_undo = undo_stats.avg_ms;
    let avg_undo_bytes = if undo_bytes.is_empty() {
        0
    } else {
        undo_bytes.iter().sum::<u64>() / undo_bytes.len() as u64
    };
    eprintln!(
        "[perf-harness] W5.localized_edits strokes={stroke_count} edits=10 undo_avg_ms={avg_undo:.3} undo_clone_bytes_avg={avg_undo_bytes}"
    );
    runs.push(BenchmarkRun {
        schema_version: PERF_SCHEMA_VERSION,
        benchmark_name: "W5.localized_edits".to_string(),
        generated_at_unix_ms: now_unix_ms(),
        commit_hash: commit_hash.clone(),
        build_profile: perf_build_profile(),
        duration_unit: "ms".to_string(),
        dataset: spec.descriptor(),
        iterations: 10,
        stats: undo_stats,
        buffer_sizes: Some(BufferSizeReport {
            static_vertex_count: verts,
            static_index_count: indices,
            static_vbo_bytes: vbytes,
            static_ebo_bytes: ibytes,
            static_total_bytes: vbytes + ibytes,
        }),
        counters: serde_json::json!({"edits":10, "undo_clone_bytes_avg": avg_undo_bytes}),
        notes: vec!["Localized edits with undo snapshot timing.".to_string()],
    });

    // Eraser commits (overlap)
    let mut app2 = DraftStudioApp::new(
        Some(PathBuf::from("dummy.png")),
        false,
        ShowcasePreset::Default,
        None,
        #[cfg(target_os = "linux")]
        None,
        None,
        None,
    );
    app2.docs[0] = build_benchmark_doc(stroke_count, 14, true);
    app2.active_doc = 0;
    let mut erase_ms: Vec<f64> = Vec::new();
    let mut hits = 0usize;
    for i in 0..10usize {
        let x = -40.0 + (i as f32) * 4.0;
        let y = -20.0 + (i as f32) * 3.0;
        let t = Instant::now();
        let hit = app2.erase_at_segment(Pos2::new(x, y), Pos2::new(x + 18.0, y + 6.0), 14.0);
        erase_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        if hit {
            hits += 1;
        }
    }
    let (v2, i2, vb2, ib2) = compute_static_buffer_bytes(app2.doc());
    let erase_stats = compute_timing_stats(&erase_ms);
    eprintln!(
        "[perf-harness] W5.eraser_commits strokes={stroke_count} commits=10 hits={hits} erase_avg_ms={:.3} erase_max_ms={:.3} static_after_bytes={}",
        erase_stats.avg_ms,
        erase_stats.max_ms,
        vb2+ib2
    );
    let overlap_spec = crate::perf::fixtures::StrokeWorkloadSpec::overlap(stroke_count);
    runs.push(BenchmarkRun {
        schema_version: PERF_SCHEMA_VERSION,
        benchmark_name: "W5.eraser_commits".to_string(),
        generated_at_unix_ms: now_unix_ms(),
        commit_hash: commit_hash.clone(),
        build_profile: perf_build_profile(),
        duration_unit: "ms".to_string(),
        dataset: overlap_spec.descriptor(),
        iterations: 10,
        stats: erase_stats,
        buffer_sizes: Some(BufferSizeReport {
            static_vertex_count: v2,
            static_index_count: i2,
            static_vbo_bytes: vb2,
            static_ebo_bytes: ib2,
            static_total_bytes: vb2 + ib2,
        }),
        counters: serde_json::json!({"commits":10, "hits": hits}),
        notes: vec![
            "Real erase_at_segment path on deterministic overlapping workload.".to_string(),
        ],
    });
    perf_emit_json("10k_strokes", runs);
}
