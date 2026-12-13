//! Stateful ASR parity against the upstream MeanVC2 streaming goldens.
//!
//! Fixtures are the committed `streaming_v1` goldens:
//!
//! * `reports/streaming_v1/40ms/run_a/asr/` — 24 calls, 80 ms graph
//! * `reports/streaming_v1/120ms/run_a/asr/` — 12 calls, 160 ms graph
//!
//! The goldens record, per call, the exact tensors the upstream runtime fed and
//! produced: `fb`, `offset`, `req`, `att_in`, `cnn_in`, `bn`, `att_out`, `cnn_out`.
//!
//! The measured numbers below are Rust-versus-golden. The goldens were produced by
//! the PyTorch JIT model, so this is Rust-versus-recorded-reference, not a live
//! Rust-versus-Python comparison.

use exvc1_asr::{AsrError, AsrPreset, AsrSession, AsrState};
use std::path::{Path, PathBuf};

/// Gate for BN, attention and convolution outputs. Measured values are ~1e-5, so
/// this leaves roughly an order of magnitude of headroom while still being far
/// below the O(1) difference a lost state transition produces.
const PARITY_TOL: f32 = 1e-4;

/// Gate for BN produced from Rust fbank output rather than golden fbank frames.
const FBANK_TO_BN_TOL: f32 = 2e-4;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn golden_dir(preset: AsrPreset) -> PathBuf {
    let run = match preset {
        AsrPreset::Ms80 => "reports/streaming_v1/40ms/run_a",
        AsrPreset::Ms160 => "reports/streaming_v1/120ms/run_a",
    };
    workspace_root().join(run).join("asr")
}

fn model_path(preset: AsrPreset) -> PathBuf {
    workspace_root()
        .join("assets/onnx")
        .join(preset.graph_file())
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
    let (header_len, header_start) = match bytes[6] {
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
    assert_eq!(
        data.len(),
        shape.iter().product::<usize>() * 4,
        "payload size for {}",
        path.display()
    );
    let values = data
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    (shape, values)
}

fn read_npy_i64(path: &Path) -> Vec<i64> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let (header_len, header_start) = match bytes[6] {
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
        header.contains("'<i8'"),
        "expected little-endian int64, header was {header}"
    );
    bytes[header_start + header_len..]
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn max_abs(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    actual
        .iter()
        .zip(expected.iter())
        .map(|(a, e)| (a - e).abs())
        .fold(0.0_f32, f32::max)
}

/// The per-call golden tensors for one preset.
struct Goldens {
    fb: Vec<f32>,
    offset: Vec<i64>,
    bn: Vec<f32>,
    att_in: Vec<f32>,
    att_out: Vec<f32>,
    cnn_in: Vec<f32>,
    cnn_out: Vec<f32>,
    calls: usize,
    window: usize,
}

impl Goldens {
    fn load(preset: AsrPreset) -> Self {
        let dir = golden_dir(preset);
        let (fb_shape, fb) = read_npy_f32(&dir.join("fb.npy"));
        let (_, bn) = read_npy_f32(&dir.join("bn.npy"));
        let (_, att_in) = read_npy_f32(&dir.join("att_in.npy"));
        let (_, att_out) = read_npy_f32(&dir.join("att_out.npy"));
        let (_, cnn_in) = read_npy_f32(&dir.join("cnn_in.npy"));
        let (_, cnn_out) = read_npy_f32(&dir.join("cnn_out.npy"));
        let offset = read_npy_i64(&dir.join("offset.npy"));

        let calls = fb_shape[0];
        Self {
            fb,
            offset,
            bn,
            att_in,
            att_out,
            cnn_in,
            cnn_out,
            calls,
            window: preset.window(),
        }
    }

    /// The `calls`-th call's fbank window, row-major `window * 80`.
    fn fb_window(&self, call: usize) -> &[f32] {
        let stride = self.window * 80;
        &self.fb[call * stride..(call + 1) * stride]
    }
}

fn open_session(preset: AsrPreset) -> AsrSession {
    AsrSession::load(&model_path(preset), preset).expect("load ASR session")
}

// ---------------------------------------------------------------------------
// A. Full stateful sequence
// ---------------------------------------------------------------------------

fn run_sequence(preset: AsrPreset) -> (Vec<f32>, AsrState) {
    let goldens = Goldens::load(preset);
    let mut session = open_session(preset);
    let mut state = AsrState::new(preset);
    let mut bn = Vec::new();
    for call in 0..goldens.calls {
        session
            .step(&mut state, goldens.fb_window(call), &mut bn)
            .unwrap_or_else(|e| panic!("call {call}: {e}"));
    }
    (bn, state)
}

#[test]
fn ms80_full_sequence_matches_goldens() {
    let preset = AsrPreset::Ms80;
    let goldens = Goldens::load(preset);
    assert_eq!(goldens.calls, 24, "Ms80 golden call count");

    let (bn, state) = run_sequence(preset);

    assert_eq!(bn.len(), goldens.calls * preset.bn_frames() * 256);
    let bn_err = max_abs(&bn, &goldens.bn);
    let att_len = preset.att_len();
    let cnn_len = preset.cnn_len();
    let last_att = &goldens.att_out[goldens.calls * att_len - att_len..];
    let last_cnn = &goldens.cnn_out[goldens.calls * cnn_len - cnn_len..];
    let att_err = max_abs(state.attention_cache(), last_att);
    let cnn_err = max_abs(state.convolution_cache(), last_cnn);

    println!("Ms80 bn max_abs={bn_err:.4e}");
    println!("Ms80 final att max_abs={att_err:.4e}");
    println!("Ms80 final cnn max_abs={cnn_err:.4e}");

    assert!(bn_err <= PARITY_TOL, "BN {bn_err:.4e} > {PARITY_TOL:.1e}");
    assert!(
        att_err <= PARITY_TOL,
        "att {att_err:.4e} > {PARITY_TOL:.1e}"
    );
    assert!(
        cnn_err <= PARITY_TOL,
        "cnn {cnn_err:.4e} > {PARITY_TOL:.1e}"
    );
}

#[test]
fn ms160_full_sequence_matches_goldens() {
    let preset = AsrPreset::Ms160;
    let goldens = Goldens::load(preset);
    assert_eq!(goldens.calls, 12, "Ms160 golden call count");

    let (bn, _state) = run_sequence(preset);
    assert_eq!(bn.len(), goldens.calls * preset.bn_frames() * 256);
    let bn_err = max_abs(&bn, &goldens.bn);
    println!("Ms160 bn max_abs={bn_err:.4e}");
    assert!(bn_err <= PARITY_TOL, "BN {bn_err:.4e} > {PARITY_TOL:.1e}");
}

/// Per-call comparison of BN, `att_out` and `cnn_out`, which is the strongest
/// statement this test can make: every intermediate state matches, not just the
/// final one.
#[test]
fn per_call_state_matches_goldens() {
    for preset in [AsrPreset::Ms80, AsrPreset::Ms160] {
        let goldens = Goldens::load(preset);
        let mut session = open_session(preset);
        let mut state = AsrState::new(preset);

        let att_len = preset.att_len();
        let cnn_len = preset.cnn_len();
        let bn_stride = preset.bn_frames() * 256;

        let mut worst_bn = 0.0_f32;
        let mut worst_att = 0.0_f32;
        let mut worst_cnn = 0.0_f32;

        for call in 0..goldens.calls {
            let mut bn = Vec::new();
            session
                .step(&mut state, goldens.fb_window(call), &mut bn)
                .unwrap_or_else(|e| panic!("{preset:?} call {call}: {e}"));

            let expected_bn = &goldens.bn[call * bn_stride..(call + 1) * bn_stride];
            worst_bn = worst_bn.max(max_abs(&bn, expected_bn));

            let expected_att = &goldens.att_out[call * att_len..(call + 1) * att_len];
            worst_att = worst_att.max(max_abs(state.attention_cache(), expected_att));

            let expected_cnn = &goldens.cnn_out[call * cnn_len..(call + 1) * cnn_len];
            worst_cnn = worst_cnn.max(max_abs(state.convolution_cache(), expected_cnn));
        }

        println!("{preset:?} per-call: bn={worst_bn:.4e} att={worst_att:.4e} cnn={worst_cnn:.4e}");
        assert!(worst_bn <= PARITY_TOL, "{preset:?} bn {worst_bn:.4e}");
        assert!(worst_att <= PARITY_TOL, "{preset:?} att {worst_att:.4e}");
        assert!(worst_cnn <= PARITY_TOL, "{preset:?} cnn {worst_cnn:.4e}");
    }
}

// ---------------------------------------------------------------------------
// B. State transition
// ---------------------------------------------------------------------------

#[test]
fn state_transition_is_preserved() {
    for preset in [AsrPreset::Ms80, AsrPreset::Ms160] {
        let goldens = Goldens::load(preset);
        let att_len = preset.att_len();
        let cnn_len = preset.cnn_len();

        let mut session = open_session(preset);
        let mut state = AsrState::new(preset);

        // Initial caches are zero, matching the golden first-call inputs.
        assert!(
            goldens.att_in[..att_len].iter().all(|v| *v == 0.0),
            "{preset:?} golden first att_in should be zero"
        );
        assert!(
            goldens.cnn_in[..cnn_len].iter().all(|v| *v == 0.0),
            "{preset:?} golden first cnn_in should be zero"
        );
        assert!(state.attention_cache().iter().all(|v| *v == 0.0));
        assert!(state.convolution_cache().iter().all(|v| *v == 0.0));

        for call in 0..goldens.calls {
            // Before each call, the state must equal the golden `att_in`/`cnn_in`
            // for that call, which is exactly the previous call's output.
            let expected_att_in = &goldens.att_in[call * att_len..(call + 1) * att_len];
            let expected_cnn_in = &goldens.cnn_in[call * cnn_len..(call + 1) * cnn_len];
            let att_in_err = max_abs(state.attention_cache(), expected_att_in);
            let cnn_in_err = max_abs(state.convolution_cache(), expected_cnn_in);
            assert!(
                att_in_err <= PARITY_TOL,
                "{preset:?} call {call}: att_in differs by {att_in_err:.4e}"
            );
            assert!(
                cnn_in_err <= PARITY_TOL,
                "{preset:?} call {call}: cnn_in differs by {cnn_in_err:.4e}"
            );

            let mut bn = Vec::new();
            session
                .step(&mut state, goldens.fb_window(call), &mut bn)
                .unwrap();
        }
    }
}

/// Negative control: a state reset mid-sequence must break parity. If this ever
/// passes, the parity tests are not actually exercising state.
#[test]
fn negative_control_reset_mid_sequence_breaks_parity() {
    let preset = AsrPreset::Ms80;
    let goldens = Goldens::load(preset);
    let mut session = open_session(preset);
    let mut state = AsrState::new(preset);

    let reset_at = goldens.calls / 2;
    let mut bn = Vec::new();
    for call in 0..goldens.calls {
        if call == reset_at {
            state.reset();
        }
        let mut call_bn = Vec::new();
        session
            .step(&mut state, goldens.fb_window(call), &mut call_bn)
            .unwrap();
        bn.extend_from_slice(&call_bn);
    }

    let err = max_abs(&bn, &goldens.bn);
    println!("negative control: bn max_abs after mid-sequence reset = {err:.4e}");
    assert!(
        err > 1e-2,
        "reset mid-sequence produced only {err:.4e} error; the parity tests may not be exercising state"
    );
}

// ---------------------------------------------------------------------------
// C. Fbank-to-ASR integration
// ---------------------------------------------------------------------------

/// Replays the full upstream pipeline from raw audio: Rust fbank -> chunking ->
/// stateful ASR, and compares BN against the golden BN.
///
/// This deliberately does not use `asr/fb.npy`; the fbank frames come from
/// `FbankStream`.
#[test]
fn fbank_to_asr_bn_parity() {
    use exvc1_audio::FbankStream;

    let preset = AsrPreset::Ms80;
    let goldens = Goldens::load(preset);
    let root = workspace_root();

    // 16-bit fixture, scaled exactly as upstream: int16 / 32768 * 32768.
    let mut reader =
        hound::WavReader::open(root.join("tests/fixtures/synthetic_source.wav")).expect("wav");
    let spec = reader.spec();
    assert_eq!(
        (spec.channels, spec.sample_rate, spec.bits_per_sample),
        (1, 16_000, 16)
    );
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|v| v.expect("sample") as f32)
        .collect();
    assert_eq!(samples.len(), 32_000);

    let mut fbank = FbankStream::new().expect("fbank");
    let mut session = open_session(preset);
    let mut state = AsrState::new(preset);

    let mut leftover: Vec<f32> = Vec::new();
    let mut bn = Vec::new();
    let mut chunks = 0usize;
    let mut calls = 0usize;

    for chunk in samples.chunks(2560) {
        let mut frames = Vec::new();
        fbank
            .push_scaled_samples(chunk, &mut frames)
            .expect("fbank push");
        chunks += 1;

        // Prepend frames the previous chunk could not consume.
        let mut sequence = Vec::with_capacity(leftover.len() + frames.len());
        sequence.extend_from_slice(&leftover);
        sequence.extend_from_slice(&frames);

        let result = session
            .push_chunk(&mut state, &sequence, &mut bn)
            .expect("push_chunk");
        calls += result.calls;

        let keep = result.frames_remaining * 80;
        leftover.clear();
        leftover.extend_from_slice(&sequence[sequence.len() - keep..]);
    }

    println!(
        "fbank->asr: chunks={chunks} calls={calls} bn_frames={} leftover={}",
        bn.len() / 256,
        leftover.len() / 80
    );
    assert_eq!(chunks, 13, "chunk count");
    assert_eq!(calls, goldens.calls, "ASR call count");
    assert_eq!(bn.len(), goldens.bn.len(), "BN element count");

    let err = max_abs(&bn, &goldens.bn);
    println!("fbank->asr bn max_abs={err:.4e}");
    assert!(
        err <= FBANK_TO_BN_TOL,
        "BN {err:.4e} > {FBANK_TO_BN_TOL:.1e}"
    );
}

// ---------------------------------------------------------------------------
// D. Offset arithmetic
// ---------------------------------------------------------------------------

#[test]
fn offsets_follow_upstream_progression() {
    for preset in [AsrPreset::Ms80, AsrPreset::Ms160] {
        let goldens = Goldens::load(preset);
        let mut session = open_session(preset);
        let mut state = AsrState::new(preset);

        for call in 0..goldens.calls {
            assert_eq!(
                state.offset(),
                goldens.offset[call],
                "{preset:?} call {call} offset"
            );
            let mut bn = Vec::new();
            session
                .step(&mut state, goldens.fb_window(call), &mut bn)
                .unwrap();
            assert_eq!(
                state.offset(),
                goldens.offset[call] + preset.offset_step(),
                "{preset:?} call {call} offset advance"
            );
        }
    }
}

/// Drives the offset to the threshold with empty chunks and checks the single
/// `if` semantics. There is no upstream golden for this: the 2 s fixture never
/// reaches 4000. This is a state-machine test only.
#[test]
fn offset_reset_is_single_step_per_chunk() {
    for preset in [AsrPreset::Ms80, AsrPreset::Ms160] {
        let req = preset.req_cache() as i64;
        let step = preset.offset_step();

        // Push the offset just below the threshold without running the model.
        let calls_to_threshold = ((4000 - preset.offset_init()) as f64 / step as f64).ceil() as i64;
        let below = preset.offset_init() + calls_to_threshold * step - step;
        let mut state = AsrState::with_offset(preset, below);
        assert!(state.offset() < 4000, "{preset:?} setup below threshold");

        // A chunk that produces no ASR calls still performs the reset check.
        let mut session = open_session(preset);
        let mut bn = Vec::new();
        let empty = vec![0.0_f32; preset.window() * 80 - 80]; // one frame short
        let result = session
            .push_chunk(&mut state, &empty, &mut bn)
            .expect("empty chunk");
        assert_eq!(result.calls, 0);
        assert_eq!(result.bn_frames, 0);
        assert!(bn.is_empty());
        // Still below threshold, so nothing happens.
        assert!(state.offset() < 4000);

        // Now step over the threshold and confirm exactly one 4000 subtraction.
        let mut state = AsrState::with_offset(preset, 4004);
        let result = session
            .push_chunk(&mut state, &empty, &mut bn)
            .expect("threshold chunk");
        assert_eq!(result.calls, 0);
        assert_eq!(
            state.offset(),
            (4004 - 4000).max(req),
            "{preset:?}: offset should be max(req, offset-4000) = {req}"
        );

        // A far-above-threshold offset steps down by exactly 4000, once.
        let mut state = AsrState::with_offset(preset, 9000);
        session
            .push_chunk(&mut state, &empty, &mut bn)
            .expect("far chunk");
        assert_eq!(
            state.offset(),
            5000,
            "{preset:?}: single subtraction, not a loop or modulo"
        );
    }
}

// ---------------------------------------------------------------------------
// E. Edge cases
// ---------------------------------------------------------------------------

#[test]
fn chunk_edge_cases() {
    let preset = AsrPreset::Ms80;
    let mut session = open_session(preset);
    let window = preset.window();
    let stride = preset.stride();

    let cases: [(usize, usize, usize, usize); 4] = [
        // (frames, calls, consumed, remaining)
        (0, 0, 0, 0),
        (window - 1, 0, 0, window - 1),
        (window, 1, stride, window - stride),
        (window + stride, 2, 2 * stride, window - stride),
    ];

    for (frames, calls, consumed, remaining) in cases {
        let mut state = AsrState::new(preset);
        let mut bn = Vec::new();
        let result = session
            .push_chunk(&mut state, &vec![0.0_f32; frames * 80], &mut bn)
            .unwrap_or_else(|e| panic!("{frames} frames: {e}"));
        println!("{frames} frames -> {result:?}");
        assert_eq!(result.calls, calls, "{frames} frames: calls");
        assert_eq!(
            result.frames_consumed, consumed,
            "{frames} frames: consumed"
        );
        assert_eq!(
            result.frames_remaining, remaining,
            "{frames} frames: remaining"
        );
        assert_eq!(result.bn_frames, calls * preset.bn_frames());
        assert_eq!(bn.len(), result.bn_frames * 256);
        // Consumption plus remainder always reconstructs the input.
        assert_eq!(result.frames_consumed + result.frames_remaining, frames);
    }
}

#[test]
fn malformed_input_is_rejected() {
    let preset = AsrPreset::Ms80;
    let mut session = open_session(preset);
    let mut state = AsrState::new(preset);
    let mut bn = Vec::new();

    // Wrong window length for `step`.
    let err = session
        .step(
            &mut state,
            &vec![0.0_f32; preset.window() * 80 + 1],
            &mut bn,
        )
        .expect_err("wrong length must be rejected");
    assert!(matches!(err, AsrError::InvalidInputLength { .. }), "{err}");

    // Ragged frame count for `push_chunk`.
    let err = session
        .push_chunk(&mut state, &vec![0.0_f32; 79], &mut bn)
        .expect_err("ragged input must be rejected");
    assert!(matches!(err, AsrError::RaggedInput { .. }), "{err}");

    // A state from the other preset must not be accepted.
    let mut wrong = AsrState::new(AsrPreset::Ms160);
    let err = session
        .step(&mut wrong, &vec![0.0_f32; preset.window() * 80], &mut bn)
        .expect_err("preset mismatch must be rejected");
    assert!(matches!(err, AsrError::PresetMismatch { .. }), "{err}");

    let err = session
        .push_chunk(&mut wrong, &[], &mut bn)
        .expect_err("preset mismatch must be rejected by push_chunk");
    assert!(matches!(err, AsrError::PresetMismatch { .. }), "{err}");

    // Rejected calls must not have mutated the state.
    assert_eq!(state.offset(), preset.offset_init());
    assert!(state.attention_cache().iter().all(|v| *v == 0.0));
    assert!(bn.is_empty(), "rejected calls wrote BN output");
}

#[test]
fn session_load_failure_is_reported() {
    let missing = workspace_root().join("assets/onnx/does_not_exist.onnx");
    let result = AsrSession::load(&missing, AsrPreset::Ms80);
    match result {
        Ok(_) => panic!("missing graph must fail"),
        Err(err) => assert!(matches!(err, AsrError::Ort(_)), "{err}"),
    }
}

// ---------------------------------------------------------------------------
// F. Determinism
// ---------------------------------------------------------------------------

#[test]
fn repeated_sequences_are_identical() {
    for preset in [AsrPreset::Ms80, AsrPreset::Ms160] {
        let (first, first_state) = run_sequence(preset);
        let (second, second_state) = run_sequence(preset);
        assert_eq!(first, second, "{preset:?} BN not reproducible");
        assert_eq!(
            first_state.attention_cache(),
            second_state.attention_cache(),
            "{preset:?} attention cache not reproducible"
        );
        assert_eq!(
            first_state.convolution_cache(),
            second_state.convolution_cache(),
            "{preset:?} convolution cache not reproducible"
        );
        assert_eq!(first_state.offset(), second_state.offset());
        println!(
            "{preset:?}: {} BN values identical across two full runs",
            first.len()
        );
    }
}
