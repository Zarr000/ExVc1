use exvc1::{asr_preset_for, ConditionWindow, VcError, VcSession, SAMPLE_CHUNK};
use exvc1_asr::{AsrPreset, BN_FRAME_WIDTH};
use exvc1_decoder::{
    caps, BnBuffer, DitPreset, BN_DIM, BN_UP_FRAMES, KV_DEPTH, MAX_COND_WINDOWS_PER_CHUNK,
};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());

const RAW_COND_TOL: f32 = 2e-4;

const DIT_MEL_TOL: f32 = 1e-5;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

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

fn onnx_dir() -> PathBuf {
    workspace_root().join("assets/onnx")
}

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

fn speaker_embedding(preset: DitPreset) -> Vec<f32> {
    let (shape, values) = read_npy_f32(&run_dir(preset).join("spk_embedding.npy"));
    assert_eq!(shape, vec![1, 256]);
    values
}

fn load_session(preset: DitPreset) -> VcSession {
    VcSession::load(&onnx_dir(), preset, &speaker_embedding(preset)).expect("load session")
}

fn checkpoint_path(preset: DitPreset) -> PathBuf {
    let stem = match preset {
        DitPreset::Ms40 => "40ms",
        DitPreset::Ms120 => "120ms",
    };
    workspace_root().join(format!(
        "assets/upstream-models/meanvc2_{stem}_40ms.safetensors"
    ))
}

fn load_cached_session(preset: DitPreset) -> VcSession {
    VcSession::load_cached(
        &onnx_dir(),
        &checkpoint_path(preset),
        preset,
        &speaker_embedding(preset),
    )
    .expect("load cached session")
}

fn read_scaled_fixture() -> Vec<f32> {
    let path = workspace_root().join("tests/fixtures/synthetic_source.wav");
    let mut reader = hound::WavReader::open(&path).expect("open fixture");
    let spec = reader.spec();
    assert_eq!(
        (spec.channels, spec.sample_rate, spec.bits_per_sample),
        (1, 16_000, 16)
    );
    reader
        .samples::<i16>()
        .map(|value| value.expect("sample") as f32)
        .collect()
}

fn max_abs(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0_f32, f32::max)
}

fn cond_row(golden: &[f32], row: usize, cond_frames: usize) -> &[f32] {
    let stride = cond_frames * BN_DIM;
    &golden[row * stride..(row + 1) * stride]
}

fn replay_raw_audio(session: &mut VcSession, windows: &mut Vec<ConditionWindow>) {
    let samples = read_scaled_fixture();
    for (index, chunk) in samples.chunks(SAMPLE_CHUNK).enumerate() {
        let before = windows.len();
        session
            .push_scaled_samples(chunk, windows)
            .expect("push chunk");
        assert!(
            windows.len() - before <= MAX_COND_WINDOWS_PER_CHUNK,
            "chunk {index} exceeded the four-window cap"
        );
    }
}

fn expected_mel_from_cond_frame(
    golden_mel: &[f32],
    cond_frames: usize,
    chunk_size: usize,
) -> Vec<f32> {
    assert_eq!(golden_mel.len(), 80 * chunk_size);
    let mut expected = Vec::with_capacity(80 * chunk_size);
    for frame in 0..chunk_size {
        for bin in 0..80 {
            expected.push(golden_mel[bin * chunk_size + frame]);
        }
    }
    let mut padded = expected;
    padded.resize(cond_frames * 80, 0.0);
    padded
}

fn first_dit_step(
    session: &mut VcSession,
    windows: &[ConditionWindow],
    preset: DitPreset,
) -> Vec<f32> {
    let frame = preset.cond_frames();
    let (shape, noise) = read_npy_f32(&run_dir(preset).join("noise.npy"));
    assert_eq!(shape, vec![windows.len(), frame, 80], "noise shape");
    session
        .vc_step(&windows[0], &noise[..frame * 80])
        .expect("first DiT step")
}

#[test]
fn recorded_bn_up_replays_to_exact_conditions() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let dir = run_dir(preset);
        let (shape, golden) = read_npy_f32(&dir.join("dit").join("cond.npy"));
        let cond_frames = preset.cond_frames();
        assert_eq!(shape[0] % 2, 0);
        let total_windows = shape[0] / 2;

        let mut buffer = BnBuffer::new(preset);
        let mut conditions = Vec::new();
        let first_chunk = if preset == DitPreset::Ms40 { 0 } else { 1 };
        let last_chunk = 13;

        for chunk in first_chunk..last_chunk {
            let (bn_shape, bn_up) =
                read_npy_f32(&dir.join("bn_up").join(format!("call_{chunk:04}.npy")));
            assert_eq!(bn_shape, vec![1, BN_UP_FRAMES, BN_FRAME_WIDTH]);
            assert_eq!(buffer.push_bn_up(&bn_up).unwrap(), BN_UP_FRAMES);
            for _ in 0..MAX_COND_WINDOWS_PER_CHUNK {
                let mut cond = Vec::new();
                if !buffer.pop_cond(&mut cond) {
                    break;
                }
                conditions.push(cond);
            }
        }
        let mut eof_cond = Vec::new();
        while buffer.pop_eof(&mut eof_cond).is_some() {
            conditions.push(eof_cond.clone());
            eof_cond.clear();
        }

        assert_eq!(conditions.len(), total_windows, "{preset:?}: window count");
        assert!(buffer.is_empty(), "{preset:?}: buffer should be drained");
        for (index, actual) in conditions.iter().enumerate() {
            let expected = cond_row(&golden, 2 * index, cond_frames);
            assert_eq!(actual, expected, "{preset:?}: condition {index} exact");
        }
    }
}

#[test]
fn ms40_raw_pipeline_matches_conditions_and_dit() {
    let _guard = serial();
    let preset = DitPreset::Ms40;
    let dir = run_dir(preset);
    let (cond_shape, golden_cond) = read_npy_f32(&dir.join("dit").join("cond.npy"));
    assert_eq!(cond_shape, vec![104, 1, 8, 256]);

    let mut session = load_session(preset);
    assert_eq!(session.preset(), preset);
    assert_eq!(session.asr_preset(), AsrPreset::Ms80);

    let mut windows = Vec::new();
    let samples = read_scaled_fixture();
    for (index, chunk) in samples.chunks(SAMPLE_CHUNK).enumerate() {
        let before = windows.len();
        let summary = session
            .push_scaled_samples(chunk, &mut windows)
            .expect("push chunk");
        let added = windows.len() - before;
        assert_eq!(added, summary.windows_added, "chunk {index} window count");
        assert!(
            added <= MAX_COND_WINDOWS_PER_CHUNK,
            "chunk {index} exceeded four windows"
        );
    }
    assert_eq!(windows.len(), 51, "normal windows");
    assert_eq!(session.bn_buffer().len(), 4, "retained lookahead");

    let mut worst = 0.0_f32;
    for (index, window) in windows.iter().enumerate() {
        assert_eq!(window.frames(), 8);
        let error = max_abs(window.values(), cond_row(&golden_cond, 2 * index, 8));
        worst = worst.max(error);
    }
    println!("ms40 raw pipeline normal conditions: max_abs={worst:.4e}");
    assert!(worst <= RAW_COND_TOL, "conditions {worst:.4e}");

    let before = windows.len();
    assert_eq!(session.flush_eof(&mut windows).unwrap(), 1);
    assert_eq!(windows.len(), before + 1);
    assert_eq!(windows.last().unwrap().frames(), 8);
    let eof_err = max_abs(
        windows.last().unwrap().values(),
        cond_row(&golden_cond, 102, 8),
    );
    println!("ms40 EOF condition: max_abs={eof_err:.4e}");
    assert!(eof_err <= RAW_COND_TOL);
    assert!(session.bn_buffer().is_empty());
    assert_eq!(session.flush_eof(&mut Vec::new()).unwrap(), 0);

    let x = first_dit_step(&mut session, &windows, preset);
    assert_eq!(x.len(), 8 * 80);
    assert!(x.iter().all(|value| value.is_finite()));
    let (mel_shape, mel) = read_npy_f32(&dir.join("mel").join("chunk_0000.npy"));
    assert_eq!(mel_shape, vec![1, 80, 4]);
    let expected = expected_mel_from_cond_frame(&mel, 8, 4);
    let mel_err = max_abs(&x[..4 * 80], &expected[..4 * 80]);
    println!("ms40 first mel: max_abs={mel_err:.4e}");
    assert!(mel_err <= DIT_MEL_TOL, "mel {mel_err:.4e}");
    assert_eq!(session.dit_offset(), 4);
    assert!(session.dit_has_noise_cache());
}

#[test]
fn ms120_raw_pipeline_matches_conditions_and_dit() {
    let _guard = serial();
    let preset = DitPreset::Ms120;
    let dir = run_dir(preset);
    let (cond_shape, golden_cond) = read_npy_f32(&dir.join("dit").join("cond.npy"));
    assert_eq!(cond_shape, vec![32, 1, 16, 256]);

    let mut session = load_session(preset);
    assert_eq!(session.asr_preset(), AsrPreset::Ms160);
    let mut windows = Vec::new();
    replay_raw_audio(&mut session, &mut windows);
    assert_eq!(windows.len(), 15, "normal windows");
    assert_eq!(session.bn_buffer().len(), 12, "retained lookahead");

    let mut worst = 0.0_f32;
    for (index, window) in windows.iter().enumerate() {
        assert_eq!(window.frames(), 16);
        let error = max_abs(window.values(), cond_row(&golden_cond, 2 * index, 16));
        worst = worst.max(error);
    }
    println!("ms120 raw pipeline normal conditions: max_abs={worst:.4e}");
    assert!(worst <= RAW_COND_TOL);

    assert_eq!(session.flush_eof(&mut windows).unwrap(), 1);
    assert_eq!(windows.last().unwrap().frames(), 16);
    let eof_err = max_abs(
        windows.last().unwrap().values(),
        cond_row(&golden_cond, 30, 16),
    );
    println!("ms120 EOF condition: max_abs={eof_err:.4e}");
    assert!(eof_err <= RAW_COND_TOL);
    assert!(session.bn_buffer().is_empty());

    let x = first_dit_step(&mut session, &windows, preset);
    assert_eq!(x.len(), 16 * 80);
    assert!(x.iter().all(|value| value.is_finite()));
    let (mel_shape, mel) = read_npy_f32(&dir.join("mel").join("chunk_0000.npy"));
    assert_eq!(mel_shape, vec![1, 80, 12]);
    let expected = expected_mel_from_cond_frame(&mel, 16, 12);
    let mel_err = max_abs(&x[..12 * 80], &expected[..12 * 80]);
    println!("ms120 first mel: max_abs={mel_err:.4e}");
    assert!(mel_err <= DIT_MEL_TOL, "mel {mel_err:.4e}");
    assert_eq!(session.dit_offset(), 12);

    let short = ConditionWindow::new(DitPreset::Ms120, vec![0.0; 14 * 256]).unwrap();
    let error = session
        .vc_step(&short, &vec![0.0; 14 * 80])
        .expect_err("14-frame condition must be rejected");
    assert!(matches!(
        error,
        VcError::UnsupportedCondition {
            got: 14,
            expected: 16,
            ..
        }
    ));
    assert_eq!(session.dit_offset(), 12);
}

#[test]
fn empty_chunk_does_not_drain_a_ready_buffer() {
    let _guard = serial();
    let mut session = load_session(DitPreset::Ms40);
    let samples = read_scaled_fixture();

    let mut windows = Vec::new();
    let summary = session
        .push_scaled_samples(&samples[..SAMPLE_CHUNK], &mut windows)
        .expect("first chunk");
    assert_eq!(summary.asr_calls, 1);
    assert_eq!(summary.windows_added, 3);
    assert_eq!(session.bn_buffer().len(), 4);

    let before = windows.len();
    let summary = session
        .push_scaled_samples(&samples[SAMPLE_CHUNK..SAMPLE_CHUNK + 30], &mut windows)
        .expect("short chunk");
    assert_eq!(summary.fbank_frames, 0);
    assert_eq!(summary.asr_calls, 0);
    assert_eq!(summary.windows_added, 0);
    assert_eq!(windows.len(), before);
    assert_eq!(session.bn_buffer().len(), 4);

    let summary = session
        .push_scaled_samples(
            &samples[SAMPLE_CHUNK + 30..SAMPLE_CHUNK + 130],
            &mut windows,
        )
        .expect("one-frame chunk");
    assert_eq!(summary.fbank_frames, 1);
    assert_eq!(summary.asr_calls, 0);
    assert_eq!(summary.windows_added, 0);
    assert_eq!(session.bn_buffer().len(), 4);
}

#[test]
fn reset_clears_all_state_and_replays_identically() {
    let _guard = serial();
    let mut session = load_session(DitPreset::Ms40);
    let samples = read_scaled_fixture();
    let first_chunk = &samples[..SAMPLE_CHUNK];

    let mut first_windows = Vec::new();
    session
        .push_scaled_samples(first_chunk, &mut first_windows)
        .expect("first run");
    assert_eq!(first_windows.len(), 3);
    assert!(!session
        .asr_state()
        .attention_cache()
        .iter()
        .all(|v| *v == 0.0));
    assert!(session.interpolator().has_cached_frame());

    let (_, noise) = read_npy_f32(&run_dir(DitPreset::Ms40).join("noise.npy"));
    session
        .vc_step(&first_windows[0], &noise[..8 * 80])
        .expect("DiT step before reset");
    assert_eq!(session.dit_offset(), 4);
    assert!(session.dit_has_noise_cache());

    session.reset();

    assert_eq!(session.fbank_pending_samples(), 0);
    assert_eq!(session.fbank_leftover_frames(), 0);
    assert_eq!(session.asr_state().offset(), AsrPreset::Ms80.offset_init());
    assert!(session
        .asr_state()
        .attention_cache()
        .iter()
        .all(|v| *v == 0.0));
    assert!(session
        .asr_state()
        .convolution_cache()
        .iter()
        .all(|v| *v == 0.0));
    assert!(!session.interpolator().has_cached_frame());
    assert!(session.bn_buffer().is_empty());
    assert_eq!(session.dit_offset(), 0);
    assert!(!session.dit_has_noise_cache());

    let mut second_windows = Vec::new();
    session
        .push_scaled_samples(first_chunk, &mut second_windows)
        .expect("second run");
    assert_eq!(first_windows, second_windows, "reset did not restore state");
}

#[test]
fn short_stream_below_one_frame_is_inert() {
    let _guard = serial();
    let mut session = load_session(DitPreset::Ms40);
    let samples = read_scaled_fixture();
    let mut windows = Vec::new();

    let summary = session
        .push_scaled_samples(&samples[..399], &mut windows)
        .expect("short stream");
    assert_eq!(summary, exvc1::ChunkSummary::default());
    assert_eq!(windows.len(), 0);
    assert_eq!(session.fbank_pending_samples(), 399);
    assert_eq!(session.fbank_leftover_frames(), 0);
    assert!(session.bn_buffer().is_empty());
    assert_eq!(session.asr_state().offset(), AsrPreset::Ms80.offset_init());

    let summary = session
        .push_scaled_samples(&samples[399..400], &mut windows)
        .expect("one-frame stream");
    assert_eq!(summary.fbank_frames, 1);
    assert_eq!(summary.asr_calls, 0);
    assert_eq!(summary.windows_added, 0);
    assert_eq!(windows.len(), 0);
    assert_eq!(session.fbank_pending_samples(), 240);
    assert_eq!(session.fbank_leftover_frames(), 1);
    assert!(session.bn_buffer().is_empty());

    session.reset();
    assert_eq!(session.fbank_pending_samples(), 0);
    assert_eq!(session.fbank_leftover_frames(), 0);
}

#[test]
fn four_window_cap_is_enforced_per_chunk() {
    let _guard = serial();
    let mut session = load_session(DitPreset::Ms40);
    let samples = read_scaled_fixture();
    let mut windows = Vec::new();

    let first = session
        .push_scaled_samples(&samples[..SAMPLE_CHUNK], &mut windows)
        .expect("first chunk");
    assert_eq!(first.windows_added, 3);

    let second = session
        .push_scaled_samples(&samples[SAMPLE_CHUNK..2 * SAMPLE_CHUNK], &mut windows)
        .expect("second chunk");
    assert_eq!(second.windows_added, 4, "a chunk must consume four windows");
    assert_eq!(windows.len(), 7);
    assert_eq!(session.bn_buffer().len(), 4);

    let third = session
        .push_scaled_samples(
            &samples[2 * SAMPLE_CHUNK..2 * SAMPLE_CHUNK + 30],
            &mut windows,
        )
        .expect("empty chunk");
    assert_eq!(third.fbank_frames, 0);
    assert_eq!(third.windows_added, 0);
    assert_eq!(windows.len(), 7);
    assert_eq!(session.bn_buffer().len(), 4);
}

#[test]
fn independent_sessions_do_not_share_state() {
    let _guard = serial();
    let samples = read_scaled_fixture();
    let mut first = load_session(DitPreset::Ms40);
    let mut second = load_session(DitPreset::Ms40);

    let mut first_windows = Vec::new();
    first
        .push_scaled_samples(&samples[..SAMPLE_CHUNK], &mut first_windows)
        .expect("first session");
    let mut second_windows = Vec::new();
    second
        .push_scaled_samples(&samples[..SAMPLE_CHUNK], &mut second_windows)
        .expect("second session");
    second
        .push_scaled_samples(
            &samples[SAMPLE_CHUNK..2 * SAMPLE_CHUNK],
            &mut second_windows,
        )
        .expect("second session second chunk");

    assert_eq!(first_windows.len(), 3);
    assert_eq!(second_windows.len(), 7);
    assert_eq!(first.bn_buffer().len(), 4);
    assert_eq!(second.bn_buffer().len(), 4);

    first.reset();
    assert!(first.bn_buffer().is_empty());
    assert_eq!(first.asr_state().offset(), AsrPreset::Ms80.offset_init());
    assert_eq!(second.bn_buffer().len(), 4);
    assert_ne!(second.asr_state().offset(), AsrPreset::Ms80.offset_init());
    assert_eq!(second_windows.len(), 7);
}

#[test]
fn failure_after_consumption_does_not_roll_back_the_buffer() {
    let _guard = serial();
    let mut session = load_session(DitPreset::Ms40);
    let samples = read_scaled_fixture();
    let mut windows = Vec::new();
    session
        .push_scaled_samples(&samples[..SAMPLE_CHUNK], &mut windows)
        .expect("first chunk");
    assert_eq!(windows.len(), 3);
    assert_eq!(session.bn_buffer().len(), 4);

    let short = ConditionWindow::new(DitPreset::Ms40, vec![0.0; 6 * 256]).unwrap();
    assert_eq!(short.frames(), 6);
    let error = session
        .vc_step(&short, &vec![0.0; 6 * 80])
        .expect_err("short condition must be rejected");
    assert!(matches!(
        error,
        VcError::UnsupportedCondition {
            got: 6,
            expected: 8,
            ..
        }
    ));
    assert_eq!(session.bn_buffer().len(), 4);
    assert_eq!(session.dit_offset(), 0);

    let wrong_preset = ConditionWindow::new(DitPreset::Ms120, vec![0.0; 16 * 256]).unwrap();
    let error = session
        .vc_step(&wrong_preset, &vec![0.0; 16 * 80])
        .expect_err("preset mismatch must fail");
    assert!(matches!(
        error,
        VcError::PresetMismatch {
            session: DitPreset::Ms40,
            window: DitPreset::Ms120,
        }
    ));
    assert_eq!(session.dit_offset(), 0);

    let error = session
        .vc_step(&windows[0], &[0.0; 3])
        .expect_err("wrong noise length must fail");
    assert!(matches!(error, VcError::Decoder(_)));
    assert_eq!(session.bn_buffer().len(), 4);
    assert_eq!(session.dit_offset(), 0);

    // A valid call still works and advances the offset exactly once.
    let (shape, noise) = read_npy_f32(&run_dir(DitPreset::Ms40).join("noise.npy"));
    assert_eq!(shape[1..], [8, 80]);
    let x = session
        .vc_step(&windows[0], &noise[..8 * 80])
        .expect("valid step");
    assert_eq!(x.len(), 8 * 80);
    assert_eq!(session.dit_offset(), 4);
}

#[test]
fn eof_is_explicit_and_realtime_drop_does_not_flush() {
    let _guard = serial();
    let samples = read_scaled_fixture();
    let mut session = load_session(DitPreset::Ms40);
    let mut windows = Vec::new();
    session
        .push_scaled_samples(&samples[..SAMPLE_CHUNK], &mut windows)
        .expect("chunk");

    let before_drop = windows.len();
    drop(session);
    assert_eq!(windows.len(), before_drop);

    let mut session = load_session(DitPreset::Ms40);
    let mut windows = Vec::new();
    session
        .push_scaled_samples(&samples[..SAMPLE_CHUNK], &mut windows)
        .expect("chunk");
    let before = windows.len();
    assert_eq!(session.flush_eof(&mut windows).unwrap(), 1);
    assert_eq!(windows.len(), before + 1);
    assert_eq!(windows.last().unwrap().frames(), 8);
    assert!(session.bn_buffer().is_empty());
    assert_eq!(session.flush_eof(&mut windows).unwrap(), 0);
    assert_eq!(windows.len(), before + 1);
}

#[test]
fn preset_mapping_is_not_derived_from_asr_names() {
    assert_eq!(asr_preset_for(DitPreset::Ms40), AsrPreset::Ms80);
    assert_eq!(asr_preset_for(DitPreset::Ms120), AsrPreset::Ms160);
}

#[test]
fn invalid_speaker_length_is_rejected_before_model_loading() {
    let error = VcSession::load(&onnx_dir(), DitPreset::Ms40, &[0.0; 255])
        .err()
        .expect("255-float speaker embedding must be rejected");
    assert!(matches!(error, VcError::InvalidSpeakerLength { got: 255 }));

    let error = VcSession::load_cached(
        &onnx_dir(),
        &checkpoint_path(DitPreset::Ms40),
        DitPreset::Ms40,
        &[0.0; 255],
    )
    .err()
    .expect("cached loader must reject a 255-float speaker embedding too");
    assert!(matches!(error, VcError::InvalidSpeakerLength { got: 255 }));
}

#[test]
fn cached_streaming_replay_matches_recorded_mel_and_advances_cache() {
    let _guard = serial();
    const WINDOWS: usize = 6;

    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let dir = run_dir(preset);
        let (cond_shape, golden_cond) = read_npy_f32(&dir.join("dit").join("cond.npy"));
        let frames = preset.cond_frames();
        let chunk = preset.chunk_size();
        assert_eq!(cond_shape[1..], [1, frames, 256]);

        let (noise_shape, noise) = read_npy_f32(&dir.join("noise.npy"));
        assert_eq!(noise_shape[1..], [frames, 80]);
        assert!(noise_shape[0] >= WINDOWS);

        let mut session = load_cached_session(preset);
        assert!(session.dit_uses_kv_cache());
        assert_eq!(session.preset(), preset);
        assert_eq!(session.dit_offset(), 0);
        assert!(!session.dit_has_noise_cache());
        assert_eq!(session.dit_kv_cache().offset(), 0);
        for layer in 0..KV_DEPTH {
            assert_eq!(session.dit_kv_cache().layer(layer).frames(), 0);
        }

        let mut worst = 0.0_f32;
        for window in 0..WINDOWS {
            let cond =
                ConditionWindow::new(preset, cond_row(&golden_cond, 2 * window, frames).to_vec())
                    .expect("condition window");
            let start = window * frames * 80;
            let x = session
                .vc_step(&cond, &noise[start..start + frames * 80])
                .expect("cached vc step");

            let (mel_shape, golden_mel) =
                read_npy_f32(&dir.join("mel").join(format!("chunk_{window:04}.npy")));
            assert_eq!(mel_shape, vec![1, 80, chunk]);
            let expected = expected_mel_from_cond_frame(&golden_mel, frames, chunk);
            let emitted = chunk * 80;
            let error = max_abs(&x[..emitted], &expected[..emitted]);
            println!("{preset:?} cached VcSession window {window}: mel max_abs={error:.4e}");
            worst = worst.max(error);
            assert!(
                error <= DIT_MEL_TOL,
                "{preset:?} window {window}: {error:.4e} > {DIT_MEL_TOL:.1e}"
            );

            assert_eq!(session.dit_offset(), (window + 1) as i64 * chunk as i64);
            assert!(session.dit_has_noise_cache());
            assert_eq!(session.dit_kv_cache().offset(), session.dit_offset());
            let expected_frames = ((window + 1) * chunk).min(caps(preset)[0]);
            for layer in 0..KV_DEPTH {
                assert_eq!(
                    session.dit_kv_cache().layer(layer).frames(),
                    ((window + 1) * chunk).min(caps(preset)[layer]),
                    "{preset:?} layer {layer}"
                );
            }
            assert_eq!(session.dit_kv_cache().layer(0).frames(), expected_frames);
        }
        println!("{preset:?} cached VcSession worst mel max_abs={worst:.4e}");
    }
}

#[test]
fn cached_session_reset_and_sessions_are_isolated() {
    let _guard = serial();
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let dir = run_dir(preset);
        let frames = preset.cond_frames();
        let chunk = preset.chunk_size();
        let (cond_shape, golden_cond) = read_npy_f32(&dir.join("dit").join("cond.npy"));
        assert_eq!(cond_shape[1..], [1, frames, 256]);
        let (noise_shape, noise) = read_npy_f32(&dir.join("noise.npy"));
        assert_eq!(noise_shape[1..], [frames, 80]);
        assert!(noise_shape[0] >= 2);

        let window0 =
            ConditionWindow::new(preset, cond_row(&golden_cond, 0, frames).to_vec()).unwrap();
        let window1 =
            ConditionWindow::new(preset, cond_row(&golden_cond, 2, frames).to_vec()).unwrap();
        let noise0 = &noise[..frames * 80];
        let noise1 = &noise[frames * 80..2 * frames * 80];

        let mut first = load_cached_session(preset);
        let mut second = load_cached_session(preset);
        let first_out = first.vc_step(&window0, noise0).unwrap();
        assert_eq!(first.dit_offset(), chunk as i64);
        assert_eq!(first.dit_kv_cache().layer(0).frames(), chunk);

        // The second session is cold: no offset, K/V, or noise state leaked.
        assert_eq!(second.dit_offset(), 0);
        assert_eq!(second.dit_kv_cache().offset(), 0);
        assert!(!second.dit_has_noise_cache());
        for layer in 0..KV_DEPTH {
            assert_eq!(second.dit_kv_cache().layer(layer).frames(), 0);
        }

        let second_out = second.vc_step(&window0, noise0).unwrap();
        assert_eq!(first_out, second_out);

        // Advancing the second session does not advance the first.
        let _ = second.vc_step(&window1, noise1).unwrap();
        assert_eq!(second.dit_offset(), 2 * chunk as i64);
        assert_eq!(first.dit_offset(), chunk as i64);
        assert_eq!(first.dit_kv_cache().layer(0).frames(), chunk);

        // Reset clears K/V, offset, and noise state together; replaying the
        // first window from cold reproduces the original output.
        let first_revision = first.dit_kv_cache().revision();
        first.reset();
        assert!(first.dit_uses_kv_cache());
        assert_eq!(first.dit_offset(), 0);
        assert_eq!(first.dit_kv_cache().offset(), 0);
        assert!(first.dit_kv_cache().revision() > first_revision);
        assert!(!first.dit_has_noise_cache());
        for layer in 0..KV_DEPTH {
            assert_eq!(first.dit_kv_cache().layer(layer).frames(), 0);
        }
        let replayed = first.vc_step(&window0, noise0).unwrap();
        assert_eq!(replayed, first_out);
        assert_eq!(first.dit_offset(), chunk as i64);
    }
}
