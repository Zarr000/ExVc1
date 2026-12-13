//! BN interpolation parity against the committed `streaming_v1` goldens.
//!
//! Grouping is not guessed: the per-chunk ASR call counts are replayed from the
//! recorded `fbank/call_XXXX.npy` frame counts using the preset's window and
//! stride, which is the same carry rule upstream applies in `_encode_chunk`.
//! The raw frames then come from the recorded `asr/bn.npy` rows.
//!
//! The end-to-end test runs the real [`AsrSession`] over the recorded fbank
//! chunks and feeds its raw BN through [`BnInterpolator`], so the complete
//! sequential state transition is exercised, not only the arithmetic.

use exvc1_asr::{AsrPreset, AsrSession, AsrState, BnInterpolator, BN_FRAME_WIDTH, OUTPUT_FRAMES};
use std::path::{Path, PathBuf};

/// Gate for interpolation over recorded raw BN. The implementation matches the
/// PyTorch goldens bit-for-bit; this leaves headroom for platform codegen only.
const GOLDEN_TOL: f32 = 2e-6;

/// Gate for the end-to-end path. BN itself already differs from the PyTorch
/// reference by ~1e-5 (see `asr_state.rs`), so this cannot be held to the
/// interpolation-only gate.
const ASR_TO_BN_UP_TOL: f32 = 1e-4;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn run_dir(preset: AsrPreset) -> PathBuf {
    let run = match preset {
        AsrPreset::Ms80 => "reports/streaming_v1/40ms/run_a",
        AsrPreset::Ms160 => "reports/streaming_v1/120ms/run_a",
    };
    workspace_root().join(run)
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

fn max_abs(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    actual
        .iter()
        .zip(expected.iter())
        .map(|(a, e)| (a - e).abs())
        .fold(0.0_f32, f32::max)
}

/// The `fbank/call_XXXX.npy` files in recording order.
fn fbank_chunks(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir.join("fbank"))
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.join("fbank").display()))
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "npy"))
        .collect();
    files.sort();
    files
}

/// Per-chunk ASR call ranges, replayed from the recorded fbank chunk sizes.
///
/// This mirrors upstream `_encode_chunk`: leftover frames are prepended, complete
/// windows are consumed by `stride`, and the rest are carried to the next chunk.
fn call_ranges(chunk_frames: &[usize], window: usize, stride: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::with_capacity(chunk_frames.len());
    let mut leftover = 0;
    let mut call = 0;
    for &new_frames in chunk_frames {
        let available = leftover + new_frames;
        let mut cursor = 0;
        let mut calls = 0;
        while cursor + window <= available {
            cursor += stride;
            calls += 1;
        }
        leftover = available - cursor;
        ranges.push((call, call + calls));
        call += calls;
    }
    assert_eq!(
        call,
        ranges.last().map_or(0, |range| range.1),
        "call ranges must be contiguous"
    );
    ranges
}

fn bn_up_golden(dir: &Path, chunk: usize) -> PathBuf {
    dir.join("bn_up").join(format!("call_{chunk:04}.npy"))
}

/// Runs the strict interpolation-only parity check for one preset.
fn check_golden(preset: AsrPreset, expected_output_chunks: usize) {
    let dir = run_dir(preset);

    let (bn_shape, bn) = read_npy_f32(&dir.join("asr").join("bn.npy"));
    assert_eq!(bn_shape.len(), 4, "asr/bn.npy shape");
    assert_eq!(bn_shape[1], 1);
    assert_eq!(bn_shape[2], preset.bn_frames());
    assert_eq!(bn_shape[3], BN_FRAME_WIDTH);
    let calls = bn_shape[0];

    let fbank = fbank_chunks(&dir);
    let chunk_frames: Vec<usize> = fbank.iter().map(|path| read_npy_f32(path).0[0]).collect();
    assert_eq!(chunk_frames.len(), 13, "streaming_v1 chunk count");

    let ranges = call_ranges(&chunk_frames, preset.window(), preset.stride());
    assert_eq!(
        ranges.last().map(|range| range.1),
        Some(calls),
        "{preset:?}: recorded ASR rows must match the replayed call count"
    );
    println!("{preset:?} chunk call ranges: {ranges:?}");

    let mut interpolator = BnInterpolator::new();
    let mut output_chunks = 0;
    let mut worst = 0.0_f32;

    for (chunk, &(start, end)) in ranges.iter().enumerate() {
        let mut raw = Vec::new();
        let call_stride = preset.bn_frames() * BN_FRAME_WIDTH;
        for call in start..end {
            let offset = call * call_stride;
            raw.extend_from_slice(&bn[offset..offset + call_stride]);
        }

        let combined_frames =
            raw.len() / BN_FRAME_WIDTH + usize::from(interpolator.has_cached_frame());
        let mut chunk_out = Vec::new();
        let appended = interpolator
            .process_chunk(&raw, &mut chunk_out)
            .unwrap_or_else(|e| panic!("{preset:?} chunk {chunk}: {e}"));
        let golden = bn_up_golden(&dir, chunk);

        if combined_frames >= 2 {
            assert_eq!(appended, OUTPUT_FRAMES, "{preset:?} chunk {chunk}");
            assert_eq!(
                chunk_out.len(),
                OUTPUT_FRAMES * BN_FRAME_WIDTH,
                "{preset:?} chunk {chunk}"
            );
            assert!(
                golden.exists(),
                "{preset:?} chunk {chunk}: missing golden {}",
                golden.display()
            );
            let (shape, expected) = read_npy_f32(&golden);
            assert_eq!(shape, vec![1, OUTPUT_FRAMES, BN_FRAME_WIDTH]);
            let err = max_abs(&chunk_out, &expected);
            println!("{preset:?} chunk {chunk}: raw={combined_frames} frames, max_abs={err:.4e}");
            assert!(
                err <= GOLDEN_TOL,
                "{preset:?} chunk {chunk}: max_abs {err:.4e} > {GOLDEN_TOL:.1e}"
            );
            worst = worst.max(err);
            output_chunks += 1;
        } else {
            assert_eq!(appended, 0, "{preset:?} chunk {chunk}");
            assert!(
                chunk_out.is_empty(),
                "{preset:?} chunk {chunk} wrote output for one combined frame"
            );
            assert!(
                !golden.exists(),
                "{preset:?} chunk {chunk}: unexpected golden {}",
                golden.display()
            );
            println!(
                "{preset:?} chunk {chunk}: raw={combined_frames} frames, no output (matches upstream)"
            );
        }
    }

    assert_eq!(
        output_chunks, expected_output_chunks,
        "{preset:?}: output chunk count"
    );
    println!("{preset:?} golden interpolation worst max_abs={worst:.4e}");

    // The final cache must be the last raw frame of the last non-empty chunk.
    let expected_cache = &bn[bn.len() - BN_FRAME_WIDTH..];
    let cache = interpolator
        .cached_frame()
        .expect("last chunk cached a frame");
    assert_eq!(cache.as_slice(), expected_cache, "{preset:?} final cache");
}

#[test]
fn ms80_golden_interpolation_matches_per_chunk() {
    check_golden(AsrPreset::Ms80, 13);
}

#[test]
fn ms160_golden_interpolation_matches_per_chunk() {
    check_golden(AsrPreset::Ms160, 12);
}

/// Full sequential path: recorded fbank chunks -> stateful ASR -> interpolation.
///
/// Every chunk is compared, not just the concatenated result. The tolerance is
/// wider than the interpolation-only gate because the ASR BN output itself is
/// Rust-versus-PyTorch, not Rust-versus-exact-arithmetic.
#[test]
fn asr_to_bn_up_end_to_end_matches_goldens() {
    for preset in [AsrPreset::Ms80, AsrPreset::Ms160] {
        let dir = run_dir(preset);
        let mut session = AsrSession::load(&model_path(preset), preset).expect("load ASR session");
        let mut state = AsrState::new(preset);
        let mut interpolator = BnInterpolator::new();

        let mut leftover: Vec<f32> = Vec::new();
        let mut calls = 0;
        let mut output_chunks = 0;
        let mut worst = 0.0_f32;

        for (chunk, path) in fbank_chunks(&dir).iter().enumerate() {
            let (_, frames) = read_npy_f32(path);
            let mut sequence = Vec::with_capacity(leftover.len() + frames.len());
            sequence.extend_from_slice(&leftover);
            sequence.extend_from_slice(&frames);

            let mut raw = Vec::new();
            let result = session
                .push_chunk(&mut state, &sequence, &mut raw)
                .unwrap_or_else(|e| panic!("{preset:?} chunk {chunk}: {e}"));
            calls += result.calls;

            let keep = result.frames_remaining * 80;
            leftover.clear();
            leftover.extend_from_slice(&sequence[sequence.len() - keep..]);

            let combined_frames =
                raw.len() / BN_FRAME_WIDTH + usize::from(interpolator.has_cached_frame());
            let mut chunk_out = Vec::new();
            let appended = interpolator
                .process_chunk(&raw, &mut chunk_out)
                .unwrap_or_else(|e| panic!("{preset:?} chunk {chunk}: {e}"));
            let golden = bn_up_golden(&dir, chunk);

            if combined_frames >= 2 {
                assert_eq!(appended, OUTPUT_FRAMES, "{preset:?} chunk {chunk}");
                let (_, expected) = read_npy_f32(&golden);
                let err = max_abs(&chunk_out, &expected);
                println!(
                    "{preset:?} e2e chunk {chunk}: raw={combined_frames} frames, max_abs={err:.4e}"
                );
                assert!(
                    err <= ASR_TO_BN_UP_TOL,
                    "{preset:?} chunk {chunk}: max_abs {err:.4e} > {ASR_TO_BN_UP_TOL:.1e}"
                );
                worst = worst.max(err);
                output_chunks += 1;
            } else {
                assert_eq!(appended, 0, "{preset:?} chunk {chunk}");
                assert!(chunk_out.is_empty());
                assert!(!golden.exists(), "{preset:?} chunk {chunk}");
            }
        }

        println!("{preset:?} e2e: calls={calls} chunks={output_chunks} worst max_abs={worst:.4e}");
        assert_eq!(calls, if preset == AsrPreset::Ms80 { 24 } else { 12 });
        assert_eq!(
            output_chunks,
            if preset == AsrPreset::Ms80 { 13 } else { 12 }
        );
    }
}
