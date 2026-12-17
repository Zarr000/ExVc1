use exvc1_decoder::{GtmKv, GtmWeights, GTM_ELEMENTS};
use std::path::{Path, PathBuf};

const GTM_TOL: f32 = 1e-5;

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

#[test]
fn gtm_projection_matches_both_upstream_goldens() {
    let root = workspace_root();
    for stem in ["40ms", "120ms"] {
        let run = root.join(format!("reports/streaming_v1/{stem}/run_a"));
        let checkpoint = root.join(format!(
            "assets/upstream-models/meanvc2_{stem}_40ms.safetensors"
        ));
        let (spk_shape, spks) = read_npy_f32(&run.join("spk_embedding.npy"));
        assert_eq!(spk_shape, vec![1, 256]);

        let gtm = GtmWeights::load(&checkpoint)
            .expect("load GTM weights")
            .infer(&spks)
            .expect("project GTM");
        assert_eq!(gtm.k.len(), GTM_ELEMENTS);
        assert_eq!(gtm.v.len(), GTM_ELEMENTS);

        for (name, actual, idx) in [("k", &gtm.k, 0), ("v", &gtm.v, 1)] {
            let (shape, expected) = read_npy_f32(&run.join(format!("gtm/gtm_{idx}.npy")));
            assert_eq!(shape, vec![1, 32, 256]);
            let error = max_abs(actual, &expected);
            println!("{stem} gtm_{name}: max_abs={error:.4e}");
            assert!(error <= GTM_TOL, "{stem} gtm_{name}: {error:.4e}");
        }
    }
}

#[test]
fn gtm_input_validation_rejects_bad_inputs() {
    let err = GtmWeights::load(Path::new("definitely-missing-checkpoint.safetensors"))
        .err()
        .expect("missing checkpoint must fail");
    assert!(matches!(err, exvc1_decoder::DecoderError::Io(_)));

    assert!(GtmKv::new(vec![0.0; 4], vec![0.0; GTM_ELEMENTS]).is_err());
    let mut bad = vec![0.0; GTM_ELEMENTS];
    bad[7] = f32::NAN;
    assert!(GtmKv::new(bad, vec![0.0; GTM_ELEMENTS]).is_err());

    let root = workspace_root();
    let weights =
        GtmWeights::load(&root.join("assets/upstream-models/meanvc2_40ms_40ms.safetensors"))
            .expect("load GTM weights");
    assert!(weights.infer(&[0.0; 255]).is_err());
    let mut bad_spks = vec![0.0; 256];
    bad_spks[0] = f32::INFINITY;
    assert!(weights.infer(&bad_spks).is_err());
}
