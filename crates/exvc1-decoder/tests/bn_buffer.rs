//! Contract and golden-parity tests for the native DiT BN buffer.
//!
//! The normal-path replay consumes the recorded `bn_up` chunks in chunk order,
//! limits each chunk to four pops, and compares every emitted window against
//! the corresponding two rows of `dit/cond.npy` (both ODE calls reuse `cond`).
//! The file-mode replay then drains the residual buffer with `pop_eof` and
//! compares the final windows against the remaining rows.
//!
//! The buffer only copies frames, so comparisons are exact (`max_abs == 0.0`).

use exvc1_decoder::{
    BnBuffer, BnBufferError, DitPreset, BN_DIM, BN_UP_FRAMES, MAX_COND_WINDOWS_PER_CHUNK,
};
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn run_dir(preset: DitPreset) -> PathBuf {
    let run = match preset {
        DitPreset::Ms40 => "reports/streaming_v1/40ms/run_a",
        DitPreset::Ms120 => "reports/streaming_v1/120ms/run_a",
    };
    workspace_root().join(run)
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

fn read_bn_up(path: &Path) -> Vec<f32> {
    let (shape, values) = read_npy_f32(path);
    assert_eq!(shape, vec![1, BN_UP_FRAMES, BN_DIM], "{}", path.display());
    assert_eq!(values.len(), BN_UP_FRAMES * BN_DIM);
    values
}

fn load_cond(dir: &Path, cond_frames: usize) -> (Vec<f32>, usize) {
    let (shape, values) = read_npy_f32(&dir.join("dit").join("cond.npy"));
    assert_eq!(shape.len(), 4, "dit/cond.npy rank");
    assert_eq!(shape[1], 1, "dit/cond.npy batch");
    assert_eq!(shape[2], cond_frames, "dit/cond.npy cond frames");
    assert_eq!(shape[3], BN_DIM, "dit/cond.npy features");
    (values, shape[0])
}

fn cond_row(golden: &[f32], row: usize, cond_frames: usize) -> &[f32] {
    let stride = cond_frames * BN_DIM;
    &golden[row * stride..(row + 1) * stride]
}

fn assert_window_eq(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    let max_abs = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(max_abs, 0.0, "{context}: max_abs {max_abs}");
    assert_eq!(actual, expected, "{context}: exact values");
}

fn numbered_frames(count: usize) -> Vec<f32> {
    let mut frames = Vec::with_capacity(count * BN_DIM);
    for index in 0..count {
        frames.extend(std::iter::repeat_n(index as f32, BN_DIM));
    }
    frames
}

fn constant_frames(count: usize, value: f32) -> Vec<f32> {
    vec![value; count * BN_DIM]
}

fn assert_frame(slice: &[f32], value: f32) {
    assert_eq!(slice.len(), BN_DIM);
    assert!(
        slice.iter().all(|&sample| sample == value),
        "expected frame value {value}, got {:?}",
        &slice[..4]
    );
}

fn assert_invariants(buffer: &BnBuffer) {
    assert_eq!(buffer.as_frames().len(), buffer.len() * BN_DIM);
    assert_eq!(buffer.as_frames().len() % BN_DIM, 0);
}

struct NormalReplay {
    preset: DitPreset,
    buffer: BnBuffer,
    output: Vec<f32>,
    windows: usize,
    golden: Vec<f32>,
    cond_frames: usize,
    golden_rows: usize,
}

/// Runs the normal streaming path over the recorded chunks.
///
/// Chunk files are named by upstream chunk index, so the 120 ms run legitimately
/// starts at `call_0001`. A missing file represents `bn_up is None`; the caller
/// pushes an empty slice and does not drain that chunk.
fn replay_normal(preset: DitPreset) -> NormalReplay {
    let dir = run_dir(preset);
    let cond_frames = preset.cond_frames();
    let (golden, golden_rows) = load_cond(&dir, cond_frames);
    let mut buffer = BnBuffer::new(preset);
    let mut output = Vec::new();
    let mut windows = 0;
    let mut pushes = 0;

    for chunk in 0..13 {
        let path = dir.join("bn_up").join(format!("call_{chunk:04}.npy"));
        if path.exists() {
            let frames = read_bn_up(&path);
            assert_eq!(
                buffer.push_bn_up(&frames).unwrap(),
                BN_UP_FRAMES,
                "{preset:?} chunk {chunk}: appended frames"
            );
            pushes += 1;

            for _ in 0..MAX_COND_WINDOWS_PER_CHUNK {
                let start = output.len();
                if !buffer.pop_cond(&mut output) {
                    break;
                }
                windows += 1;
                let actual = &output[start..];
                let row = 2 * (windows - 1);
                let context = format!("{preset:?} chunk {chunk} window {windows}");
                assert_window_eq(
                    actual,
                    cond_row(&golden, row, cond_frames),
                    &format!("{context} ODE 0"),
                );
                assert_window_eq(
                    actual,
                    cond_row(&golden, row + 1, cond_frames),
                    &format!("{context} ODE 1"),
                );
            }
        } else {
            assert_eq!(
                buffer.push_bn_up(&[]).unwrap(),
                0,
                "{preset:?} chunk {chunk}: empty push"
            );
            // Upstream returns before the drain loop when `bn_up` is None.
        }
    }

    let expected_pushes = match preset {
        DitPreset::Ms40 => 13,
        DitPreset::Ms120 => 12,
    };
    let expected_windows = match preset {
        DitPreset::Ms40 => 51,
        DitPreset::Ms120 => 15,
    };
    let expected_retained = match preset {
        DitPreset::Ms40 => 4,
        DitPreset::Ms120 => 12,
    };

    assert_eq!(pushes, expected_pushes, "{preset:?}: pushes");
    assert_eq!(windows, expected_windows, "{preset:?}: normal windows");
    assert_eq!(
        buffer.len(),
        expected_retained,
        "{preset:?}: retained frames"
    );
    assert_eq!(
        golden_rows,
        (windows + 1) * 2,
        "{preset:?}: one EOF window is expected after the normal replay"
    );
    assert_invariants(&buffer);

    println!(
        "{preset:?}: pushes={pushes}, normal_windows={windows}, retained={}, golden_rows={golden_rows}",
        buffer.len()
    );

    NormalReplay {
        preset,
        buffer,
        output,
        windows,
        golden,
        cond_frames,
        golden_rows,
    }
}

/// Emits and validates one file-mode EOF window against the next two rows.
fn pop_eof_and_compare(replay: &mut NormalReplay, expected_frames: usize) {
    let start = replay.output.len();
    let frames = replay
        .buffer
        .pop_eof(&mut replay.output)
        .unwrap_or_else(|| panic!("{:?}: expected an EOF window", replay.preset));
    assert_eq!(frames, expected_frames, "{:?}: EOF frames", replay.preset);
    assert_eq!(frames, replay.cond_frames, "recorded EOF windows are full");

    let actual = &replay.output[start..];
    assert_eq!(actual.len(), frames * BN_DIM);
    let row = 2 * replay.windows;
    assert_window_eq(
        actual,
        cond_row(&replay.golden, row, replay.cond_frames),
        &format!("{:?} EOF window {}", replay.preset, replay.windows + 1),
    );
    assert_window_eq(
        actual,
        cond_row(&replay.golden, row + 1, replay.cond_frames),
        &format!(
            "{:?} EOF window {} ODE 1",
            replay.preset,
            replay.windows + 1
        ),
    );

    replay.windows += 1;
    assert_invariants(&replay.buffer);
    assert_eq!(
        replay.buffer.pop_eof(&mut Vec::new()),
        None,
        "{:?}: buffer should be empty after the recorded EOF window",
        replay.preset
    );
    assert!(replay.buffer.is_empty());

    println!(
        "{:?}: EOF frames={frames}, total_windows={}",
        replay.preset, replay.windows
    );
}

#[test]
fn presets_match_upstream_constants() {
    assert_eq!(DitPreset::from_ms(40), Some(DitPreset::Ms40));
    assert_eq!(DitPreset::from_ms(120), Some(DitPreset::Ms120));
    assert_eq!(DitPreset::from_ms(0), None);
    assert_eq!(DitPreset::from_ms(80), None);
    assert_eq!(DitPreset::from_ms(160), None);

    assert_eq!(DitPreset::Ms40.ms(), 40);
    assert_eq!(DitPreset::Ms40.chunk_size(), 4);
    assert_eq!(DitPreset::Ms40.block_size(), 4);
    assert_eq!(DitPreset::Ms40.cond_frames(), 8);

    assert_eq!(DitPreset::Ms120.ms(), 120);
    assert_eq!(DitPreset::Ms120.chunk_size(), 12);
    assert_eq!(DitPreset::Ms120.block_size(), 4);
    assert_eq!(DitPreset::Ms120.cond_frames(), 16);

    assert_eq!(BN_DIM, 256);
    assert_eq!(BN_UP_FRAMES, 16);
    assert_eq!(MAX_COND_WINDOWS_PER_CHUNK, 4);
}

#[test]
fn new_buffer_is_empty() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let mut buffer = BnBuffer::new(preset);
        assert_eq!(buffer.preset(), preset);
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
        assert!(buffer.as_frames().is_empty());
        assert_invariants(&buffer);

        let mut output = vec![7.0_f32; 3];
        assert!(!buffer.pop_cond(&mut output));
        assert_eq!(output, vec![7.0; 3]);
        assert_eq!(buffer.pop_eof(&mut output), None);
        assert_eq!(output, vec![7.0; 3]);
        assert_invariants(&buffer);
    }
}

#[test]
fn push_accepts_exactly_one_chunk() {
    let frames = numbered_frames(BN_UP_FRAMES);
    let mut buffer = BnBuffer::new(DitPreset::Ms40);
    assert_eq!(buffer.push_bn_up(&frames).unwrap(), BN_UP_FRAMES);
    assert_eq!(buffer.len(), BN_UP_FRAMES);
    assert_eq!(buffer.as_frames(), frames.as_slice());
    assert_invariants(&buffer);
}

#[test]
fn malformed_push_preserves_state() {
    let mut buffer = BnBuffer::new(DitPreset::Ms40);
    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    let before = buffer.clone();

    for got in [
        1,
        BN_DIM,
        BN_DIM * (BN_UP_FRAMES - 1),
        BN_DIM * BN_UP_FRAMES - 1,
        BN_DIM * BN_UP_FRAMES + 1,
        BN_DIM * (BN_UP_FRAMES + 1),
    ] {
        let values = vec![0.5_f32; got];
        let error = buffer.push_bn_up(&values).unwrap_err();
        assert_eq!(
            error,
            BnBufferError::InvalidChunkLength {
                got,
                expected: BN_DIM * BN_UP_FRAMES
            }
        );
        assert_eq!(buffer, before, "state changed for length {got}");
    }

    assert_eq!(buffer.len(), BN_UP_FRAMES);
    assert_invariants(&buffer);
}

#[test]
fn empty_push_is_a_noop() {
    let mut buffer = BnBuffer::new(DitPreset::Ms40);
    assert_eq!(buffer.push_bn_up(&[]).unwrap(), 0);
    assert!(buffer.is_empty());

    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    let before = buffer.clone();
    assert_eq!(buffer.push_bn_up(&[]).unwrap(), 0);
    assert_eq!(buffer, before);
    assert_eq!(buffer.len(), BN_UP_FRAMES);
    assert_invariants(&buffer);
}

#[test]
fn empty_chunk_does_not_drain_a_ready_buffer() {
    // Constructed caller state: a ready buffer followed by an empty push.
    // Upstream returns before the drain loop, so the caller must skip
    // `pop_cond` for that chunk even though frames are available.
    let mut buffer = BnBuffer::new(DitPreset::Ms40);
    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    assert_eq!(buffer.push_bn_up(&[]).unwrap(), 0);
    assert_eq!(buffer.len(), BN_UP_FRAMES);
    assert_invariants(&buffer);
}

#[test]
fn ms40_golden_normal_replay_matches_every_window() {
    let replay = replay_normal(DitPreset::Ms40);
    assert_eq!(replay.windows, 51);
    assert_eq!(replay.buffer.len(), 4);
    assert_eq!(replay.output.len(), 51 * 8 * BN_DIM);
    assert_invariants(&replay.buffer);
}

#[test]
fn ms40_golden_eof_emits_one_eight_frame_condition() {
    let mut replay = replay_normal(DitPreset::Ms40);
    pop_eof_and_compare(&mut replay, 8);
    assert_eq!(replay.windows, 52);
    assert_eq!(replay.golden_rows, 104);
    assert_eq!(replay.output.len(), 52 * 8 * BN_DIM);
}

#[test]
fn ms120_golden_normal_replay_matches_every_window() {
    let replay = replay_normal(DitPreset::Ms120);
    assert_eq!(replay.windows, 15);
    assert_eq!(replay.buffer.len(), 12);
    assert_eq!(replay.output.len(), 15 * 16 * BN_DIM);
    assert_invariants(&replay.buffer);
}

#[test]
fn ms120_golden_eof_emits_one_sixteen_frame_condition() {
    let mut replay = replay_normal(DitPreset::Ms120);
    pop_eof_and_compare(&mut replay, 16);
    assert_eq!(replay.windows, 16);
    assert_eq!(replay.golden_rows, 32);
    assert_eq!(replay.output.len(), 16 * 16 * BN_DIM);
}

#[test]
fn ms120_short_stream_eof_pads_with_last_frame() {
    let mut buffer = BnBuffer::new(DitPreset::Ms120);
    let frames = numbered_frames(BN_UP_FRAMES);
    buffer.push_bn_up(&frames).unwrap();

    let mut output = Vec::new();
    assert!(buffer.pop_cond(&mut output));
    assert_eq!(buffer.len(), 4);
    assert_eq!(buffer.as_frames(), &frames[12 * BN_DIM..]);

    let start = output.len();
    assert_eq!(buffer.pop_eof(&mut output), Some(16));
    let eof = &output[start..];
    assert_eq!(eof.len(), 16 * BN_DIM);

    for (index, chunk) in eof.chunks_exact(BN_DIM).enumerate() {
        let expected = if index < 4 { (12 + index) as f32 } else { 15.0 };
        assert_frame(chunk, expected);
    }

    assert!(buffer.is_empty());
    assert_invariants(&buffer);
}

#[test]
fn ms120_two_chunk_short_stream_eof_pads_eight_real_frames() {
    let mut buffer = BnBuffer::new(DitPreset::Ms120);
    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    assert!(buffer.pop_cond(&mut Vec::new()));
    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    assert!(buffer.pop_cond(&mut Vec::new()));
    assert_eq!(buffer.len(), 8);

    let mut output = Vec::new();
    assert_eq!(buffer.pop_eof(&mut output), Some(16));
    for (index, chunk) in output.chunks_exact(BN_DIM).enumerate() {
        let expected = if index < 8 { (8 + index) as f32 } else { 15.0 };
        assert_frame(chunk, expected);
    }
    assert!(buffer.is_empty());
}

#[test]
fn ms40_eof_emits_eight_frames_from_four_remaining() {
    let mut buffer = BnBuffer::new(DitPreset::Ms40);
    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    for _ in 0..3 {
        assert!(buffer.pop_cond(&mut Vec::new()));
    }
    assert_eq!(buffer.len(), 4);

    let mut output = Vec::new();
    assert_eq!(buffer.pop_eof(&mut output), Some(8));
    for (index, chunk) in output.chunks_exact(BN_DIM).enumerate() {
        let expected = if index < 4 { (12 + index) as f32 } else { 15.0 };
        assert_frame(chunk, expected);
    }
    assert!(buffer.is_empty());
}

#[test]
fn repeated_eof_calls_drain_until_empty() {
    let mut buffer = BnBuffer::new(DitPreset::Ms120);
    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    assert!(buffer.pop_cond(&mut Vec::new()));
    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    assert_eq!(buffer.len(), 20);

    let mut output = Vec::new();
    let mut frames_written = Vec::new();
    while let Some(frames) = buffer.pop_eof(&mut output) {
        frames_written.push(frames);
    }

    assert_eq!(frames_written, vec![16, 16]);
    assert_eq!(output.len(), 32 * BN_DIM);
    assert!(buffer.is_empty());
    assert_eq!(buffer.pop_eof(&mut output), None);
    assert_eq!(output.len(), 32 * BN_DIM);
}

#[test]
fn first_push_window_counts_match_presets() {
    let mut ms40 = BnBuffer::new(DitPreset::Ms40);
    ms40.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    let mut windows = 0;
    for _ in 0..MAX_COND_WINDOWS_PER_CHUNK {
        if ms40.pop_cond(&mut Vec::new()) {
            windows += 1;
        } else {
            break;
        }
    }
    assert_eq!(windows, 3);
    assert_eq!(ms40.len(), 4);

    let mut ms120 = BnBuffer::new(DitPreset::Ms120);
    ms120.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    let mut windows = 0;
    for _ in 0..MAX_COND_WINDOWS_PER_CHUNK {
        if ms120.pop_cond(&mut Vec::new()) {
            windows += 1;
        } else {
            break;
        }
    }
    assert_eq!(windows, 1);
    assert_eq!(ms120.len(), 4);
}

#[test]
fn caller_caps_normal_pops_at_four_per_push() {
    // Constructed backlog: four pushes without draining, so more than four
    // windows are available. This ordering is not normal streaming; it proves
    // the caller-side cap stops after four successful pops.
    let mut buffer = BnBuffer::new(DitPreset::Ms40);
    for _ in 0..4 {
        buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    }
    assert_eq!(buffer.len(), 64);

    let mut output = Vec::new();
    let mut windows = 0;
    for _ in 0..MAX_COND_WINDOWS_PER_CHUNK {
        if buffer.pop_cond(&mut output) {
            windows += 1;
        } else {
            break;
        }
    }

    assert_eq!(windows, MAX_COND_WINDOWS_PER_CHUNK);
    assert_eq!(output.len(), 4 * 8 * BN_DIM);
    assert_eq!(buffer.len(), 64 - 4 * 4);
    assert_invariants(&buffer);
}

#[test]
fn independent_buffers_do_not_share_state() {
    let mut first = BnBuffer::new(DitPreset::Ms40);
    let mut second = BnBuffer::new(DitPreset::Ms40);
    first
        .push_bn_up(&constant_frames(BN_UP_FRAMES, 1.0))
        .unwrap();
    second
        .push_bn_up(&constant_frames(BN_UP_FRAMES, 2.0))
        .unwrap();

    let mut first_output = Vec::new();
    let mut second_output = Vec::new();
    assert!(first.pop_cond(&mut first_output));
    assert!(second.pop_cond(&mut second_output));

    assert!(first_output.iter().all(|&value| value == 1.0));
    assert!(second_output.iter().all(|&value| value == 2.0));
    assert_eq!(first.len(), 12);
    assert_eq!(second.len(), 12);

    first.reset();
    assert!(first.is_empty());
    assert_eq!(second.len(), 12);
    assert_invariants(&first);
    assert_invariants(&second);
}

#[test]
fn reset_is_isolated_to_one_buffer() {
    let mut first = BnBuffer::new(DitPreset::Ms120);
    let mut second = BnBuffer::new(DitPreset::Ms120);
    first.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    second.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();

    first.reset();
    assert!(first.is_empty());
    assert_eq!(second.len(), 16);
    assert_eq!(first.as_frames().len(), 0);
    assert_eq!(second.as_frames().len(), 16 * BN_DIM);
}

#[test]
fn repeated_runs_are_identical() {
    fn run() -> Vec<f32> {
        let mut buffer = BnBuffer::new(DitPreset::Ms120);
        let mut output = Vec::new();
        buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
        while buffer.pop_cond(&mut output) {}
        buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
        while buffer.pop_cond(&mut output) {}
        while buffer.pop_eof(&mut output).is_some() {}
        output
    }

    assert_eq!(run(), run());
}

#[test]
fn dropping_non_empty_buffer_does_not_flush() {
    let output = Vec::<f32>::new();
    {
        let mut buffer = BnBuffer::new(DitPreset::Ms40);
        buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
        // No `pop_eof` and no custom Drop: dropping must not emit a window.
    }
    assert!(output.is_empty());
}

#[test]
fn output_is_appended_never_cleared() {
    let mut buffer = BnBuffer::new(DitPreset::Ms40);
    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();

    let mut output = vec![9.0_f32; 5];
    assert!(buffer.pop_cond(&mut output));
    assert!(output[..5].iter().all(|&value| value == 9.0));
    assert_eq!(output.len(), 5 + 8 * BN_DIM);

    while buffer.pop_cond(&mut output) {}
    let prefix = output.clone();
    assert_eq!(buffer.pop_eof(&mut output), Some(8));
    assert_eq!(&output[..prefix.len()], prefix.as_slice());
    assert_eq!(output.len(), prefix.len() + 8 * BN_DIM);
    assert!(buffer.is_empty());
}

#[test]
fn pop_failure_leaves_output_and_state_unchanged() {
    let mut buffer = BnBuffer::new(DitPreset::Ms120);
    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    assert!(buffer.pop_cond(&mut Vec::new()));
    assert_eq!(buffer.len(), 4);

    let snapshot = buffer.clone();
    let mut output = vec![3.0_f32; 4];
    assert!(!buffer.pop_cond(&mut output));
    assert_eq!(output, vec![3.0; 4]);
    assert_eq!(buffer, snapshot);

    assert_eq!(buffer.pop_eof(&mut output), Some(16));
    assert!(buffer.is_empty());
}

#[test]
fn frame_count_invariants_hold_after_every_operation() {
    let mut buffer = BnBuffer::new(DitPreset::Ms120);
    assert_invariants(&buffer);

    buffer.push_bn_up(&numbered_frames(BN_UP_FRAMES)).unwrap();
    assert_invariants(&buffer);

    assert!(buffer.pop_cond(&mut Vec::new()));
    assert_invariants(&buffer);

    assert_eq!(buffer.pop_eof(&mut Vec::new()), Some(16));
    assert_invariants(&buffer);
    assert!(buffer.is_empty());
}
