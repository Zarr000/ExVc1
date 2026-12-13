//! Numerical parity of the Rust fbank against the upstream torchaudio reference.
//!
//! Fixtures are the goldens already committed for the `streaming_v1` profile:
//!
//! * input  `tests/fixtures/synthetic_source.wav`
//! * goldens `reports/streaming_v1/40ms/run_a/fbank/call_0000..0012.npy`
//!
//! The goldens are float32 `C`-order `.npy` arrays of shape `(frames, 80)`. A small
//! reader below parses that exact format; no dependency is added for it.
//!
//! Fbank is preset-independent: the 120 ms directory holds byte-identical arrays,
//! so one configuration covers both presets.

use exvc1_audio::{FbankBank, FbankStream};
use std::path::{Path, PathBuf};

/// Accept thresholds, justified by measurement rather than guessed.
///
/// The torchaudio reference is itself float32: its own f32-versus-f64 output
/// differs by up to 2.05e-3, and its f32 FFT alone contributes 1.03e-3. An f64
/// reimplementation of the same algorithm differs from it by 1.21e-3, so that is
/// the achievable floor for a float32 Rust port.
const MAX_ABS: f32 = 2e-3;
const MEAN_ABS: f32 = 1e-4;
const P99_ABS: f32 = 5e-4;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

/// Reads a little-endian float32 `C`-order `.npy` file into `(shape, values)`.
fn read_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(
        &bytes[..6],
        b"\x93NUMPY",
        "not an NPY file: {}",
        path.display()
    );
    let major = bytes[6];
    let (header_len, header_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        other => panic!("unsupported NPY version {other}"),
    };
    let header =
        std::str::from_utf8(&bytes[header_start..header_start + header_len]).expect("utf8");
    assert!(
        header.contains("'<f4'"),
        "expected little-endian float32, header was {header}"
    );
    assert!(
        header.contains("'fortran_order': False"),
        "expected C order, header was {header}"
    );

    let shape_start = header.find("'shape':").expect("shape key") + "'shape':".len();
    let shape_text = &header[shape_start..];
    let open = shape_text.find('(').expect("shape open") + 1;
    let close = shape_text.find(')').expect("shape close");
    let shape: Vec<usize> = shape_text[open..close]
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.parse().expect("shape dimension"))
        .collect();

    let data = &bytes[header_start + header_len..];
    let expected = shape.iter().product::<usize>() * 4;
    assert_eq!(data.len(), expected, "payload size for {}", path.display());
    let values = data
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    (shape, values)
}

/// Reads the 16-bit mono WAV fixture and scales it exactly as upstream does.
///
/// Upstream: `sf.read(dtype="float32") * (1 << 15)`, which for a 16-bit source is
/// `int16 / 32768 * 32768`, i.e. the raw int16 values as f32.
fn read_scaled_samples() -> Vec<f32> {
    let path = workspace_root().join("tests/fixtures/synthetic_source.wav");
    let mut reader = hound::WavReader::open(&path).expect("open fixture");
    let spec = reader.spec();
    assert_eq!(spec.channels, 1, "fixture must be mono");
    assert_eq!(spec.sample_rate, 16_000, "fixture must be 16 kHz");
    assert_eq!(spec.bits_per_sample, 16, "fixture must be 16-bit");
    reader
        .samples::<i16>()
        .map(|value| value.expect("sample") as f32)
        .collect()
}

fn golden_frames() -> Vec<f32> {
    let dir = workspace_root().join("reports/streaming_v1/40ms/run_a/fbank");
    let mut calls: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "npy"))
        .collect();
    calls.sort();

    let mut frames = Vec::new();
    for (index, path) in calls.iter().enumerate() {
        let (shape, values) = read_npy_f32(path);
        assert_eq!(shape.len(), 2, "call {index} is not 2-D");
        assert_eq!(shape[1], 80, "call {index} has wrong bin count");
        frames.extend_from_slice(&values);
    }
    frames
}

/// Absolute error distribution over every element of the comparison.
struct ErrorStats {
    max: f32,
    mean: f32,
    p50: f32,
    p90: f32,
    p99: f32,
    p999: f32,
}

impl ErrorStats {
    fn new(actual: &[f32], expected: &[f32]) -> Self {
        assert_eq!(actual.len(), expected.len(), "frame count mismatch");
        let mut errors: Vec<f32> = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, e)| (a - e).abs())
            .collect();
        let max = errors.iter().copied().fold(0.0_f32, f32::max);
        let mean = errors.iter().sum::<f32>() / errors.len() as f32;
        errors.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        // Nearest-rank percentile, 1-based rank `ceil(p * n)`.
        let rank = |p: f64| {
            let index = (p * errors.len() as f64).ceil() as usize;
            errors[index.clamp(1, errors.len()) - 1]
        };
        Self {
            max,
            mean,
            p50: rank(0.50),
            p90: rank(0.90),
            p99: rank(0.99),
            p999: rank(0.999),
        }
    }
}

fn assert_gates(label: &str, stats: &ErrorStats) {
    println!(
        "{label}: max={:.4e} mean={:.4e} p50={:.4e} p90={:.4e} p99={:.4e} p99.9={:.4e}",
        stats.max, stats.mean, stats.p50, stats.p90, stats.p99, stats.p999
    );
    assert!(
        stats.max <= MAX_ABS,
        "{label}: max {:.4e} exceeds {MAX_ABS:.1e}",
        stats.max
    );
    assert!(
        stats.mean <= MEAN_ABS,
        "{label}: mean {:.4e} exceeds {MEAN_ABS:.1e}",
        stats.mean
    );
    assert!(
        stats.p99 <= P99_ABS,
        "{label}: p99 {:.4e} exceeds {P99_ABS:.1e}",
        stats.p99
    );
}

/// Replays the upstream chunk schedule: 2560 samples repeatedly, then the remainder.
fn upstream_chunks(samples: &[f32]) -> Vec<&[f32]> {
    samples.chunks(2560).collect()
}

#[test]
fn whole_signal_matches_golden_frames() {
    let samples = read_scaled_samples();
    let golden = golden_frames();

    let bank = FbankBank::new(exvc1_audio::FbankConfig::upstream()).expect("bank");
    let mut output = Vec::new();
    let frames = bank
        .compute_scaled_samples(&samples, &mut output)
        .expect("compute");

    assert_eq!(frames, 198, "snip_edges frame count for 32000 samples");
    assert_eq!(output.len(), 198 * 80);
    assert_eq!(golden.len(), 198 * 80, "golden fixture frame count");

    let stats = ErrorStats::new(&output, &golden);
    assert_gates("whole-signal", &stats);
}

#[test]
fn streaming_reproduces_upstream_call_schedule() {
    let samples = read_scaled_samples();
    let golden = golden_frames();

    let mut stream = FbankStream::new().expect("stream");
    let mut output = Vec::new();
    let mut per_call = Vec::new();

    for chunk in upstream_chunks(&samples) {
        per_call.push(
            stream
                .push_scaled_samples(chunk, &mut output)
                .expect("push"),
        );
    }

    // 32000 = 12 full chunks of 2560 plus a 1280-sample remainder.
    assert_eq!(per_call.len(), 13, "call count");
    assert_eq!(per_call[0], 14, "first call frames");
    assert_eq!(&per_call[1..12], &[16; 11], "middle calls");
    assert_eq!(per_call[12], 8, "final call frames");
    assert_eq!(per_call.iter().sum::<usize>(), 198, "total frames");
    assert_eq!(stream.pending_samples(), 320, "steady-state remainder");

    let stats = ErrorStats::new(&output, &golden);
    assert_gates("streaming 2560", &stats);
}

#[test]
fn arbitrary_chunk_sizes_produce_identical_frames() {
    let samples = read_scaled_samples();
    let golden = golden_frames();

    for chunk_size in [320usize, 400, 1600, 2560, 5120] {
        let mut stream = FbankStream::new().expect("stream");
        let mut output = Vec::new();
        for chunk in samples.chunks(chunk_size) {
            stream
                .push_scaled_samples(chunk, &mut output)
                .expect("push");
        }
        assert_eq!(output.len(), 198 * 80, "chunk {chunk_size}: frame count");
        assert_eq!(stream.pending_samples(), 320, "chunk {chunk_size}: pending");

        let stats = ErrorStats::new(&output, &golden);
        assert_gates(&format!("chunk {chunk_size}"), &stats);
    }
}

#[test]
fn streaming_and_whole_signal_agree_exactly() {
    // Same code path, same order of operations: this must be bit-identical, not
    // merely within tolerance, because the frame grid is anchored to sample 0.
    let samples = read_scaled_samples();
    let bank = FbankBank::new(exvc1_audio::FbankConfig::upstream()).expect("bank");
    let mut whole = Vec::new();
    bank.compute_scaled_samples(&samples, &mut whole)
        .expect("compute");

    let mut stream = FbankStream::new().expect("stream");
    let mut streamed = Vec::new();
    for chunk in samples.chunks(320) {
        stream
            .push_scaled_samples(chunk, &mut streamed)
            .expect("push");
    }

    assert_eq!(whole, streamed, "streaming and whole-signal paths diverged");
}

#[test]
fn repeated_runs_are_deterministic() {
    let samples = read_scaled_samples();
    let bank = FbankBank::new(exvc1_audio::FbankConfig::upstream()).expect("bank");

    let mut first = Vec::new();
    bank.compute_scaled_samples(&samples, &mut first)
        .expect("first");
    let mut second = Vec::new();
    bank.compute_scaled_samples(&samples, &mut second)
        .expect("second");
    assert_eq!(first, second, "repeat within one bank is not deterministic");

    // A fresh bank must also reproduce the same bytes.
    let fresh = FbankBank::new(exvc1_audio::FbankConfig::upstream()).expect("fresh");
    let mut third = Vec::new();
    fresh
        .compute_scaled_samples(&samples, &mut third)
        .expect("third");
    assert_eq!(first, third, "a newly built bank produced different output");
}

#[test]
fn edge_case_frame_counts() {
    let bank = FbankBank::new(exvc1_audio::FbankConfig::upstream()).expect("bank");

    for (len, expected) in [(400usize, 1usize), (401, 1), (559, 1), (560, 2), (2560, 14)] {
        let mut output = Vec::new();
        let frames = bank
            .compute_scaled_samples(&vec![0.0_f32; len], &mut output)
            .unwrap_or_else(|e| panic!("len {len}: {e}"));
        assert_eq!(frames, expected, "len {len}");
        assert_eq!(output.len(), expected * 80, "len {len}");
    }

    for len in [0usize, 1, 399] {
        let mut output = Vec::new();
        let result = bank.compute_scaled_samples(&vec![0.0_f32; len], &mut output);
        assert!(result.is_err(), "len {len} should be rejected");
        assert!(output.is_empty(), "len {len} wrote output");
    }
}

#[test]
fn streaming_short_input_is_retained() {
    let mut stream = FbankStream::new().expect("stream");
    let mut output = Vec::new();

    for len in [0usize, 1, 399] {
        stream.reset();
        output.clear();
        let produced = stream
            .push_scaled_samples(&vec![0.0_f32; len], &mut output)
            .expect("push");
        assert_eq!(produced, 0, "len {len} produced frames");
        assert!(output.is_empty(), "len {len} wrote output");
        assert_eq!(stream.pending_samples(), len, "len {len} pending");
    }

    stream.reset();
    output.clear();
    assert_eq!(
        stream
            .push_scaled_samples(&[0.0; 400], &mut output)
            .unwrap(),
        1
    );
    assert_eq!(stream.pending_samples(), 240, "after one frame");
}

#[test]
fn unsupported_configuration_is_rejected() {
    let mut config = exvc1_audio::FbankConfig::upstream();
    config.sample_rate_hz = 8_000;
    assert!(FbankBank::new(config).is_err(), "8 kHz must be rejected");
    assert!(
        FbankStream::with_config(config).is_err(),
        "8 kHz stream must be rejected"
    );
}
