use exvc1_decoder::{
    caps, DecoderError, DitOde, DitPreset, DitSession, GtmWeights, KvCache, PostStepKv,
    GTM_ELEMENTS, KV_DEPTH,
};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const REPLAY_WINDOWS: usize = 8;
const MEL_TOL: f32 = 1e-5;

fn environment() -> &'static ort::environment::Environment {
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("exvc1-dit-cache-integration")
            .build()
            .expect("ORT environment")
    })
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn read_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(&bytes[..6], b"\x93NUMPY", "not NPY: {}", path.display());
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
    assert!(header.contains("'<f4'"), "expected float32: {header}");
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
    assert_eq!(data.len(), shape.iter().product::<usize>() * 4);
    let values = data
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    (shape, values)
}

fn max_abs(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "length");
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0_f32, f32::max)
}

fn fixture_set(preset: DitPreset) -> (&'static str, &'static str) {
    match preset {
        DitPreset::Ms40 => ("40ms", "dit_40ms_cache_v2.onnx"),
        DitPreset::Ms120 => ("120ms", "dit_120ms_cache_v2.onnx"),
    }
}

fn replay_cached(preset: DitPreset, windows: usize) {
    let root = workspace_root();
    let (stem, graph) = fixture_set(preset);
    let run = root.join(format!("reports/streaming_v1/{stem}/run_a"));
    let checkpoint = root.join(format!(
        "assets/upstream-models/meanvc2_{stem}_40ms.safetensors"
    ));
    let (spk_shape, spks) = read_npy_f32(&run.join("spk_embedding.npy"));
    assert_eq!(spk_shape, vec![1, 256]);

    let (x_shape, golden_x) = read_npy_f32(&run.join("dit/x.npy"));
    let (cond_shape, golden_cond) = read_npy_f32(&run.join("dit/cond.npy"));
    let (velocity_shape, golden_velocity) = read_npy_f32(&run.join("dit/velocity.npy"));
    let (noise_shape, noise) = read_npy_f32(&run.join("noise.npy"));
    let frames = preset.cond_frames();
    let chunk = preset.chunk_size();
    assert_eq!(x_shape[0], cond_shape[0]);
    assert_eq!(x_shape[0], 2 * noise_shape[0]);
    assert_eq!(&x_shape[1..], [1, frames, 80]);
    assert_eq!(velocity_shape, x_shape);
    assert_eq!(&cond_shape[1..], [1, frames, 256]);
    assert_eq!(&noise_shape[1..], [frames, 80]);
    assert!(noise_shape[0] >= windows);

    let environment = environment();
    let gtm = GtmWeights::load(&checkpoint)
        .expect("load GTM weights")
        .infer(&spks)
        .expect("project GTM");
    let mut ode = DitOde::load_cached_with_environment(
        &root.join("assets/onnx").join(graph),
        preset,
        &gtm.k,
        &gtm.v,
        environment,
    )
    .expect("load cache graph");
    assert!(ode.uses_kv_cache());
    assert_eq!(ode.offset(), 0);
    assert_eq!(ode.kv_cache().revision(), 0);
    for layer in 0..KV_DEPTH {
        assert_eq!(ode.kv_cache().layer(layer).frames(), 0);
        assert!(ode.kv_cache().layer(layer).k().is_empty());
    }

    let x_stride = frames * 80;
    let cond_stride = frames * 256;
    let mut worst = 0.0_f32;
    for window in 0..windows {
        let cond = &golden_cond[(2 * window) * cond_stride..(2 * window + 1) * cond_stride];
        let noise = &noise[window * x_stride..(window + 1) * x_stride];
        let result = ode.step(cond, noise, &spks).expect("cached ODE step");
        assert_eq!(result.len(), x_stride);

        // Golden final x after the second ODE evaluation:
        // x_out = eval2_input - 0.5 * eval2_velocity.
        let eval2_input = &golden_x[(2 * window + 1) * x_stride..(2 * window + 2) * x_stride];
        let eval2_velocity =
            &golden_velocity[(2 * window + 1) * x_stride..(2 * window + 2) * x_stride];
        let expected: Vec<f32> = eval2_input
            .iter()
            .zip(eval2_velocity)
            .map(|(x, v)| x - 0.5 * v)
            .collect();
        let error = max_abs(&result, &expected);
        println!(
            "{preset:?} cached window {window}: final-x max_abs={error:.4e}, offset={}",
            ode.offset()
        );
        worst = worst.max(error);
        assert!(error <= MEL_TOL, "{preset:?} window {window}: {error:.4e}");

        // Cache and offset advance were committed synchronously.
        assert_eq!(ode.offset(), (window + 1) as i64 * chunk as i64);
        for (layer, cap) in caps(preset).iter().enumerate() {
            let expected_frames = ((window + 1) * chunk).min(*cap);
            assert_eq!(
                ode.kv_cache().layer(layer).frames(),
                expected_frames,
                "{preset:?} window {window} layer {layer}"
            );
            assert_eq!(
                ode.kv_cache().layer(layer).k().len(),
                expected_frames * exvc1_decoder::KV_HEADS * exvc1_decoder::KV_DIM_HEAD
            );
        }
    }
    println!("{preset:?} cached replay worst final-x max_abs={worst:.4e}");

    // A failing step must leave the committed cache and offset untouched.
    let offset_before = ode.offset();
    let revision_before = ode.kv_cache().revision();
    let frames_before = [0, 1, 2, 3].map(|l| ode.kv_cache().layer(l).frames());
    let noise_before = ode.has_noise_cache();
    let zero_noise = vec![0.0; x_stride];
    let err = ode
        .step(&[0.0; 3], &zero_noise, &spks)
        .expect_err("malformed cond must fail");
    assert!(matches!(err, DecoderError::Shape(_)));
    assert_eq!(ode.offset(), offset_before);
    assert_eq!(ode.kv_cache().revision(), revision_before);
    assert_eq!(ode.has_noise_cache(), noise_before);
    assert_eq!(
        [0, 1, 2, 3].map(|l| ode.kv_cache().layer(l).frames()),
        frames_before
    );
}

#[test]
fn graph_error_after_step_latch_does_not_commit_cache_or_noise() {
    let root = workspace_root();
    let assets = root.join("assets/onnx");
    let environment = environment();
    let spks = vec![0.0_f32; 256];

    for (preset, stem, mismatched_graph) in [
        (DitPreset::Ms40, "40ms", "dit_120ms_cache_v2.onnx"),
        (DitPreset::Ms120, "120ms", "dit_40ms_cache_v2.onnx"),
    ] {
        let checkpoint = root.join(format!(
            "assets/upstream-models/meanvc2_{stem}_40ms.safetensors"
        ));
        let gtm = GtmWeights::load(&checkpoint)
            .expect("load GTM weights")
            .infer(&spks)
            .expect("project zero speaker");
        // Both v2 graphs expose the same 16/9 names, so the loader accepts this
        // deliberately mismatched preset. The step passes all Rust-side shape
        // validation and then fails inside ONNX Runtime on the fixed x/cond
        // frames, i.e. after a step would normally latch noise and bump revision.
        let mut ode = DitOde::load_cached_with_environment(
            &assets.join(mismatched_graph),
            preset,
            &gtm.k,
            &gtm.v,
            environment,
        )
        .expect("loader validates names, not fixed preset shapes");
        assert_eq!(ode.offset(), 0);
        assert_eq!(ode.kv_cache().revision(), 0);
        assert!(!ode.has_noise_cache());

        let cond = vec![0.0_f32; preset.cond_frames() * 256];
        let noise = vec![0.0_f32; preset.cond_frames() * 80];
        let error = ode
            .step(&cond, &noise, &spks)
            .expect_err("mismatched preset graph must fail at inference");
        assert!(!matches!(error, DecoderError::Shape(_)), "{error:?}");

        assert_eq!(ode.offset(), 0);
        assert_eq!(ode.kv_cache().revision(), 0);
        assert!(!ode.has_noise_cache());
        for layer in 0..KV_DEPTH {
            let cache = ode.kv_cache().layer(layer);
            assert_eq!(cache.frames(), 0);
            assert!(cache.k().is_empty());
            assert!(cache.v().is_empty());
        }
    }
}

#[test]
fn cached_replay_matches_recorded_upstream_both_presets() {
    replay_cached(DitPreset::Ms40, REPLAY_WINDOWS);
    replay_cached(DitPreset::Ms120, REPLAY_WINDOWS);
}

#[test]
fn cached_infer_reuses_one_snapshot_for_both_evals_against_golden_velocities() {
    let root = workspace_root();
    let environment = environment();
    const VELOCITY_TOL: f32 = 1e-5;

    for (preset, stem, graph) in [
        (DitPreset::Ms40, "40ms", "dit_40ms_cache_v2.onnx"),
        (DitPreset::Ms120, "120ms", "dit_120ms_cache_v2.onnx"),
    ] {
        let run = root.join(format!("reports/streaming_v1/{stem}/run_a"));
        let checkpoint = root.join(format!(
            "assets/upstream-models/meanvc2_{stem}_40ms.safetensors"
        ));
        let (_, spks) = read_npy_f32(&run.join("spk_embedding.npy"));
        let (_, x) = read_npy_f32(&run.join("dit/x.npy"));
        let (_, cond) = read_npy_f32(&run.join("dit/cond.npy"));
        let (_, golden_velocity) = read_npy_f32(&run.join("dit/velocity.npy"));
        let frames = preset.cond_frames();
        let x_stride = frames * 80;
        let cond_stride = frames * 256;

        let gtm = GtmWeights::load(&checkpoint)
            .expect("load GTM weights")
            .infer(&spks)
            .expect("project GTM");
        let mut session = DitSession::load_cached_with_environment(
            &root.join("assets/onnx").join(graph),
            environment,
        )
        .expect("load cache graph");

        let mut cache = KvCache::new(preset);
        let step = cache.begin_step();
        let snapshot = step.snapshot().clone();
        let cond0 = &cond[..cond_stride];

        // First ODE stage at (t=1, r=0.5).
        let eval1 = session
            .infer_cached(
                preset.ms(),
                &x[..x_stride],
                1.0,
                0.5,
                cond0,
                &spks,
                &gtm.k,
                &gtm.v,
                &snapshot,
            )
            .expect("first cached eval");

        // The snapshot is immutable and unchanged by the first graph run.
        assert_eq!(snapshot, *step.snapshot());

        // Second ODE stage at (t=0.5, r=0) with the same pre-step snapshot.
        let eval2 = session
            .infer_cached(
                preset.ms(),
                &x[x_stride..2 * x_stride],
                0.5,
                0.0,
                cond0,
                &spks,
                &gtm.k,
                &gtm.v,
                &snapshot,
            )
            .expect("second cached eval");
        assert_eq!(snapshot, *step.snapshot());

        let first_error = max_abs(&eval1.velocity, &golden_velocity[..x_stride]);
        let second_error = max_abs(&eval2.velocity, &golden_velocity[x_stride..2 * x_stride]);
        println!(
            "{preset:?} cached eval velocities: eval1 max_abs={first_error:.4e}, eval2 max_abs={second_error:.4e}"
        );
        assert!(
            first_error <= VELOCITY_TOL,
            "{preset:?} eval1: {first_error:.4e}"
        );
        assert!(
            second_error <= VELOCITY_TOL,
            "{preset:?} eval2: {second_error:.4e}"
        );

        // The two stages returned distinct caches; only the second is committed.
        assert_ne!(eval1.cache, eval2.cache);
        cache
            .commit_ode_step(step, &[eval1.cache, eval2.cache])
            .expect("commit final eval");
        assert_eq!(cache.offset(), 0);
        assert_eq!(cache.layer(0).frames(), preset.chunk_size());
    }
}

#[test]
fn cached_loaders_reject_no_cache_and_legacy_static_graphs() {
    let root = workspace_root();
    let assets = root.join("assets/onnx");
    let environment = environment();

    for file in ["dit_40ms_no_cache.onnx", "dit_40ms_cache.onnx"] {
        let err = DitSession::load_cached_with_environment(&assets.join(file), environment)
            .err()
            .unwrap_or_else(|| panic!("{file} must not satisfy the v2 contract"));
        assert!(
            matches!(err, DecoderError::InvalidGraph(_)),
            "{file}: unexpected error {err:?}"
        );
    }

    // The old static cache graph also lacks gtm_k/gtm_v, so the v2 ODE loader
    // must fail at load rather than silently selecting it.
    let gtm = vec![0.0_f32; GTM_ELEMENTS];
    let err = DitOde::load_cached_with_environment(
        &assets.join("dit_40ms_cache.onnx"),
        DitPreset::Ms40,
        &gtm,
        &gtm,
        environment,
    )
    .err()
    .expect("legacy static cache graph must be rejected");
    assert!(matches!(err, DecoderError::InvalidGraph(_)));
}

#[test]
fn cached_loader_validates_gtm_and_snapshot_contracts() {
    let root = workspace_root();
    let assets = root.join("assets/onnx");
    let environment = environment();
    let graph = assets.join("dit_40ms_cache_v2.onnx");
    let bad = vec![0.0_f32; 8];
    let err =
        DitOde::load_cached_with_environment(&graph, DitPreset::Ms40, &bad, &bad, environment)
            .err()
            .expect("short GTM must fail");
    assert!(matches!(err, DecoderError::Gtm(_)));

    let gtm = vec![0.0_f32; GTM_ELEMENTS];
    let mut ode =
        DitOde::load_cached_with_environment(&graph, DitPreset::Ms40, &gtm, &gtm, environment)
            .expect("load v2 graph");
    assert!(ode.uses_kv_cache());
    let err = ode
        .step(&[0.0; 8 * 256], &[0.0; 8 * 80], &[0.0; 255])
        .expect_err("short speaker must fail");
    assert!(matches!(err, DecoderError::Shape(_)));
    assert_eq!(ode.offset(), 0);

    // Post-step layer count validation remains available on the public type.
    let three = vec![vec![0.0_f32; 2 * 64]; 3];
    assert!(PostStepKv::from_layers(three.clone(), three).is_err());
}
