use exvc1_speaker::{
    verify_wavlm_ecapa_model, wavlm_frame_count, WavlmEcapaOptions, WavlmEcapaOutputs,
    WavlmEcapaSession, WAVLM_FEATURES_NAME, WAVLM_HIDDEN_DIM, WAVLM_NUM_HIDDEN_STATES,
    WAVLM_SPEAKER_DIM, WAVLM_SPEAKER_EMBEDDING_NAME,
};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn parse_args() -> (String, HashMap<String, String>) {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_else(|| "help".to_owned());
    let mut flags = HashMap::new();
    while let Some(flag) = args.next() {
        if !flag.starts_with("--") {
            panic!("unexpected positional argument: {flag}");
        }
        let value = args
            .next()
            .unwrap_or_else(|| panic!("missing value for {flag}"));
        flags.insert(flag.trim_start_matches("--").to_owned(), value);
    }
    (mode, flags)
}

fn flag(flags: &HashMap<String, String>, name: &str) -> Option<String> {
    flags.get(name).cloned()
}

fn required_flag(flags: &HashMap<String, String>, name: &str) -> PathBuf {
    PathBuf::from(flag(flags, name).unwrap_or_else(|| panic!("missing --{name}")))
}

fn parse_lengths(flags: &HashMap<String, String>) -> Vec<usize> {
    let raw = flag(flags, "lengths").unwrap_or_else(|| "8000,16000,24000".to_owned());
    let lengths: Vec<usize> = raw
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| part.trim().parse().expect("length"))
        .collect();
    assert!(!lengths.is_empty(), "no lengths supplied");
    lengths
}

fn parse_threads(flags: &HashMap<String, String>) -> WavlmEcapaOptions {
    let defaults = WavlmEcapaOptions::default();
    WavlmEcapaOptions {
        intra_threads: flag(flags, "intra-threads")
            .map(|v| v.parse().expect("intra-threads"))
            .unwrap_or(defaults.intra_threads),
        inter_threads: flag(flags, "inter-threads")
            .map(|v| v.parse().expect("inter-threads"))
            .unwrap_or(defaults.inter_threads),
    }
}

fn read_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "not an NPY file: {}",
        path.display()
    );
    let (header_len, header_start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12usize,
        ),
        other => panic!("unsupported NPY version {other}"),
    };
    let header = std::str::from_utf8(&bytes[header_start..header_start + header_len])
        .expect("NPY header utf8");
    assert!(
        header.contains("'<f4'"),
        "expected little-endian float32, header was {header}"
    );
    let shape_start = header.find("'shape'").expect("shape key") + "'shape'".len();
    let shape_end = header[shape_start..].find(')').expect("shape end") + shape_start;
    let shape_text = header[shape_start..shape_end]
        .trim_start_matches(|c: char| c.is_whitespace() || c == ':')
        .trim_start_matches('(');
    let shape: Vec<usize> = shape_text
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.parse().expect("shape dimension"))
        .collect();
    let data = &bytes[header_start + header_len..];
    let elements: usize = shape.iter().product();
    assert_eq!(
        data.len(),
        elements * 4,
        "payload size for {}",
        path.display()
    );
    let values = data
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    (shape, values)
}

fn write_f32(path: &Path, values: &[f32]) {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

fn output_entries(outputs: &WavlmEcapaOutputs) -> Vec<(String, Vec<i64>, &[f32])> {
    let frames = outputs.frames;
    let mut entries: Vec<(String, Vec<i64>, &[f32])> = (0..WAVLM_NUM_HIDDEN_STATES)
        .map(|index| {
            (
                format!("hidden_state_{index:02}"),
                vec![1, frames as i64, WAVLM_HIDDEN_DIM as i64],
                outputs.hidden_states[index].as_slice(),
            )
        })
        .collect();
    entries.push((
        WAVLM_FEATURES_NAME.to_owned(),
        vec![1, WAVLM_HIDDEN_DIM as i64, frames as i64],
        outputs.wavlm_features.as_slice(),
    ));
    entries.push((
        WAVLM_SPEAKER_EMBEDDING_NAME.to_owned(),
        vec![1, WAVLM_SPEAKER_DIM as i64],
        outputs.speaker_embedding.as_slice(),
    ));
    entries
}

fn l2_norm(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt()
}

fn compare_outputs(first: &WavlmEcapaOutputs, second: &WavlmEcapaOutputs) -> Value {
    let first_entries = output_entries(first);
    let second_entries = output_entries(second);
    let mut total_differing = 0usize;
    let mut worst_max_abs = 0.0_f64;
    let mut per_output = Map::new();
    for ((name, _, a), (_, _, b)) in first_entries.iter().zip(second_entries.iter()) {
        let mut differing = 0usize;
        let mut max_abs = 0.0_f64;
        for (x, y) in a.iter().zip(b.iter()) {
            if x.to_bits() != y.to_bits() {
                differing += 1;
            }
            max_abs = max_abs.max((f64::from(*x) - f64::from(*y)).abs());
        }
        total_differing += differing;
        worst_max_abs = worst_max_abs.max(max_abs);
        per_output.insert(
            name.clone(),
            json!({
                "bitwise_equal": differing == 0,
                "differing_elements": differing,
                "max_abs": max_abs,
            }),
        );
    }
    json!({
        "bitwise_equal": total_differing == 0,
        "differing_elements": total_differing,
        "worst_max_abs": worst_max_abs,
        "outputs": per_output,
    })
}

#[derive(Debug, Clone, Copy, Default)]
struct MemSnapshot {
    working_set_bytes: u64,
    peak_working_set_bytes: u64,
    pagefile_usage_bytes: u64,
    peak_pagefile_usage_bytes: u64,
    private_usage_bytes: u64,
    peak_private_usage_bytes: u64,
}

impl MemSnapshot {
    fn to_json(self) -> Value {
        json!({
            "working_set_bytes": self.working_set_bytes,
            "working_set_mib": self.working_set_bytes as f64 / (1024.0 * 1024.0),
            "peak_working_set_bytes": self.peak_working_set_bytes,
            "peak_working_set_mib": self.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
            "pagefile_usage_bytes": self.pagefile_usage_bytes,
            "peak_pagefile_usage_bytes": self.peak_pagefile_usage_bytes,
            "private_usage_bytes": self.private_usage_bytes,
            "private_usage_mib": self.private_usage_bytes as f64 / (1024.0 * 1024.0),
            "peak_private_usage_bytes": self.peak_private_usage_bytes,
            "peak_private_usage_mib": self.peak_private_usage_bytes as f64 / (1024.0 * 1024.0),
        })
    }
}

#[cfg(windows)]
fn memory_snapshot() -> MemSnapshot {
    use std::ffi::c_void;

    #[repr(C)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
    }
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
    }

    let mut counters = ProcessMemoryCountersEx {
        cb: std::mem::size_of::<ProcessMemoryCountersEx>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
        private_usage: 0,
    };
    // SAFETY: GetCurrentProcess returns the pseudo-handle for this process and
    // counters is a valid PROCESS_MEMORY_COUNTERS_EX with its cb size set.
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    if ok == 0 {
        return MemSnapshot::default();
    }
    MemSnapshot {
        working_set_bytes: counters.working_set_size as u64,
        peak_working_set_bytes: counters.peak_working_set_size as u64,
        pagefile_usage_bytes: counters.pagefile_usage as u64,
        peak_pagefile_usage_bytes: counters.peak_pagefile_usage as u64,
        private_usage_bytes: counters.private_usage as u64,
        peak_private_usage_bytes: counters.private_usage as u64,
    }
}

#[cfg(not(windows))]
fn memory_snapshot() -> MemSnapshot {
    MemSnapshot::default()
}

fn main() {
    let (mode, flags) = parse_args();
    match mode.as_str() {
        "parity" => run_parity(&flags),
        "measure" => run_measure(&flags),
        _ => {
            eprintln!(
                "usage: wavlm_parity_probe <parity|measure> --manifest <path> --asset-dir <path> ..."
            );
            std::process::exit(2);
        }
    }
}

fn run_parity(flags: &HashMap<String, String>) {
    let manifest_path = required_flag(flags, "manifest");
    let asset_dir = required_flag(flags, "asset-dir");
    let work_dir = required_flag(flags, "work-dir");
    let out_dir = required_flag(flags, "out-dir");
    let lengths = parse_lengths(flags);
    let options = parse_threads(flags);
    fs::create_dir_all(&out_dir).expect("create out dir");

    let verify_started = Instant::now();
    let verified = verify_wavlm_ecapa_model(&manifest_path, &asset_dir).expect("verify model");
    let verify_seconds = verify_started.elapsed().as_secs_f64();

    let load_started = Instant::now();
    let mut session = WavlmEcapaSession::load_verified(&verified, options).expect("load session");
    let load_seconds = load_started.elapsed().as_secs_f64();

    let mut length_records = Map::new();
    for length in lengths {
        let input_path = work_dir.join(format!("input_{length}.npy"));
        let (input_shape, waveform) = read_npy_f32(&input_path);
        assert_eq!(input_shape, vec![1, length], "input shape for {length}");
        let expected_frames = wavlm_frame_count(length).expect("frame count");
        let first_started = Instant::now();
        let first = session
            .infer_shaped(&waveform, &[1, length])
            .expect("infer first");
        let first_seconds = first_started.elapsed().as_secs_f64();
        assert_eq!(first.frames, expected_frames);

        let second_started = Instant::now();
        let second = session
            .infer_shaped(&waveform, &[1, length])
            .expect("infer second");
        let second_seconds = second_started.elapsed().as_secs_f64();
        let repeatability = compare_outputs(&first, &second);

        let length_dir = out_dir.join(format!("length_{length}"));
        fs::create_dir_all(&length_dir).expect("create length dir");
        let mut outputs_meta = Map::new();
        for (name, shape, values) in output_entries(&first) {
            let file_name = format!("{name}.f32");
            write_f32(&length_dir.join(&file_name), values);
            outputs_meta.insert(
                name,
                json!({
                    "file": file_name,
                    "shape": shape,
                    "element_count": values.len(),
                }),
            );
        }
        length_records.insert(
            length.to_string(),
            json!({
                "length_samples": length,
                "frames": first.frames,
                "hidden_states": first.hidden_states.len(),
                "embedding_l2_norm": l2_norm(&first.speaker_embedding),
                "first_inference_seconds": first_seconds,
                "second_inference_seconds": second_seconds,
                "outputs": outputs_meta,
                "repeatability": repeatability,
            }),
        );
        println!(
            "parity length={length} frames={} first={first_seconds:.4}s second={second_seconds:.4}s exact={}",
            first.frames,
            repeatability["bitwise_equal"]
        );
    }

    let report = json!({
        "status": "ok",
        "mode": "parity",
        "manifest_path": manifest_path,
        "asset_dir": asset_dir,
        "verified_model": {
            "path": verified.path,
            "size": verified.size,
            "sha256": verified.sha256,
        },
        "options": {
            "intra_threads": options.intra_threads,
            "inter_threads": options.inter_threads,
        },
        "verify_seconds": verify_seconds,
        "session_load_seconds": load_seconds,
        "lengths": length_records,
    });
    let report_path = out_dir.join("rust_parity_metadata.json");
    fs::write(
        &report_path,
        serde_json::to_string_pretty(&report).expect("serialize parity metadata"),
    )
    .expect("write parity metadata");
    println!("wrote {}", report_path.display());
}

fn run_measure(flags: &HashMap<String, String>) {
    let manifest_path = required_flag(flags, "manifest");
    let asset_dir = required_flag(flags, "asset-dir");
    let work_dir = required_flag(flags, "work-dir");
    let out_path = required_flag(flags, "out");
    let lengths = parse_lengths(flags);
    let repeats: usize = flag(flags, "repeats")
        .map(|v| v.parse().expect("repeats"))
        .unwrap_or(5);
    let options = parse_threads(flags);
    assert!(repeats > 0, "repeats must be positive");

    let process_start = memory_snapshot();
    let verify_started = Instant::now();
    let verified = verify_wavlm_ecapa_model(&manifest_path, &asset_dir).expect("verify model");
    let verify_seconds = verify_started.elapsed().as_secs_f64();
    let after_verify = memory_snapshot();

    let load_started = Instant::now();
    let mut session = WavlmEcapaSession::load_verified(&verified, options).expect("load session");
    let load_seconds = load_started.elapsed().as_secs_f64();
    let after_load = memory_snapshot();

    let mut length_records = Map::new();
    for length in lengths {
        let input_path = work_dir.join(format!("input_{length}.npy"));
        let (input_shape, waveform) = read_npy_f32(&input_path);
        assert_eq!(input_shape, vec![1, length], "input shape for {length}");
        let mut runs = Vec::new();
        for run_index in 0..repeats {
            let before = memory_snapshot();
            let started = Instant::now();
            let outputs = session
                .infer_shaped(&waveform, &[1, length])
                .expect("infer");
            let seconds = started.elapsed().as_secs_f64();
            let after = memory_snapshot();
            let frames = outputs.frames;
            let embedding_norm = l2_norm(&outputs.speaker_embedding);
            let embedding_finite = outputs
                .speaker_embedding
                .iter()
                .all(|value| value.is_finite());
            drop(outputs);
            let after_drop = memory_snapshot();
            runs.push(json!({
                "run": run_index,
                "seconds": seconds,
                "frames": frames,
                "embedding_l2_norm": embedding_norm,
                "embedding_finite": embedding_finite,
                "before": before.to_json(),
                "after": after.to_json(),
                "after_drop": after_drop.to_json(),
            }));
        }
        length_records.insert(
            length.to_string(),
            json!({
                "length_samples": length,
                "runs": runs,
            }),
        );
        println!(
            "measure length={length} repeats={repeats} post_load_ws_mib={:.1}",
            after_load.working_set_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    let final_snapshot = memory_snapshot();
    let report = json!({
        "status": "ok",
        "mode": "measure",
        "scope": "CPUExecutionProvider only; no GPU provider tested",
        "platform": std::env::consts::OS,
        "manifest_path": manifest_path,
        "asset_dir": asset_dir,
        "verified_model": {
            "path": verified.path,
            "size": verified.size,
            "sha256": verified.sha256,
        },
        "options": {
            "intra_threads": options.intra_threads,
            "inter_threads": options.inter_threads,
        },
        "repeats": repeats,
        "memory_note": "Windows PROCESS_MEMORY_COUNTERS_EX from GetProcessMemoryInfo; peak values are process-lifetime peaks at the sampled point; working_set/private_usage are instantaneous values. Values are measured for this process only and are not a 4 GB compatibility claim.",
        "process_start": process_start.to_json(),
        "after_verify": after_verify.to_json(),
        "after_load": after_load.to_json(),
        "final": final_snapshot.to_json(),
        "verify_seconds": verify_seconds,
        "session_load_seconds": load_seconds,
        "lengths": length_records,
    });
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create measurement output dir");
    }
    fs::write(
        &out_path,
        serde_json::to_string_pretty(&report).expect("serialize measurement"),
    )
    .expect("write measurement");
    println!("wrote {}", out_path.display());
}
