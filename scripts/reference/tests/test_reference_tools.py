"""Unit tests for the R0 reference tooling.

Scope: these tests exercise the *tooling* (hashing, comparison, config diffing,
ONNX-signature analysis, harness bookkeeping) with synthetic data and fakes. They do
NOT run the neural pipeline and prove nothing about numerical parity of any model.

Run:  python -m unittest discover -s scripts/reference/tests -v
(ONNX tests are skipped if the ``onnx`` package is not installed.)
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import _common  # noqa: E402
import check_reproducibility  # noqa: E402
import check_upstream_contract  # noqa: E402
import compare_float32  # noqa: E402
import inspect_wavlm_config as wcfg  # noqa: E402
import run_streaming_reference as harness  # noqa: E402

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import inspect_onnx
    HAVE_ONNX = True
except ImportError:  # pragma: no cover
    HAVE_ONNX = False


class CommonTests(unittest.TestCase):
    def test_tree_digest_detects_change_add_remove(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.txt").write_text("one")
            base = _common.tree_digest(root)
            (root / "a.txt").write_text("two")
            self.assertNotEqual(base["digest"], _common.tree_digest(root)["digest"])
            (root / "a.txt").write_text("one")
            self.assertEqual(base, _common.tree_digest(root))
            (root / "b.txt").write_text("x")
            self.assertEqual(_common.tree_digest(root)["file_count"], 2)

    def test_tree_digest_ignores_pycache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.txt").write_text("one")
            base = _common.tree_digest(root)
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "x.pyc").write_bytes(b"\0")
            self.assertEqual(base, _common.tree_digest(root))

    def test_tree_digest_ignores_git_dir(self):
        """A real ``.git`` directory must not enter the digest."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.txt").write_text("one")
            base = _common.tree_digest(root)
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("[core]\n")
            self.assertEqual(base, _common.tree_digest(root))

    def test_tree_digest_ignores_gitdir_pointer_file(self):
        """A submodule's ``.git`` is a gitdir-pointer file, not a directory.

        Excluding only directories let this file into the digest and changed the
        upstream tree digest from 42 files to 43.
        """
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "src").mkdir()
            (root / "src" / "a.py").write_text("print(1)\n")
            base = _common.tree_digest(root)
            self.assertEqual(base["file_count"], 1)

            (root / ".git").write_text("gitdir: ../../.git/modules/upstream/MeanVC2\n")
            after = _common.tree_digest(root)

            self.assertEqual(base, after)
            self.assertEqual(after["file_count"], 1)

    def test_write_json_is_lf_sorted_and_stable(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.json"
            _common.write_json_lf(path, {"b": 1, "a": [1, 2]})
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw)
            self.assertTrue(raw.endswith(b"\n"))
            self.assertLess(raw.index(b'"a"'), raw.index(b'"b"'))

    def test_manifest_entry_statuses(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "good.bin").write_bytes(b"hello")
            (base / "bad.bin").write_bytes(b"hellx")
            manifest = {"assets": {
                "good": {"filename": "good.bin", "size": 5, "sha256": _common.sha256_bytes(b"hello").upper()},
                "bad": {"filename": "bad.bin", "size": 5, "sha256": _common.sha256_bytes(b"hello").upper()},
                "gone": {"filename": "gone.bin", "size": 1, "sha256": "00"},
                "short": {"filename": "short.bin", "size": 99, "sha256": "00"}}}
            (base / "short.bin").write_bytes(b"x")
            mpath = base / "m.json"
            mpath.write_text(json.dumps(manifest))
            res = {r["key"]: r["status"] for r in _common.verify_manifest_entries(
                mpath, base, ["good.bin", "bad.bin", "gone.bin", "short.bin", "unlisted.bin"])}
            self.assertEqual(res["good"], "ok")
            self.assertEqual(res["bad"], "hash_mismatch")
            self.assertEqual(res["gone"], "missing")
            self.assertEqual(res["short"], "size_mismatch")
            self.assertIsNone([r for r in _common.verify_manifest_entries(mpath, base, ["unlisted.bin"])][0]["key"])


class CompareFloat32Tests(unittest.TestCase):
    def test_identical_and_known_error(self):
        a = np.linspace(-1, 1, 1000, dtype=np.float32)
        self.assertTrue(compare_float32.compare(a, a.copy())["identical_bits"])
        b = a.copy()
        b[10] += np.float32(1e-3)
        rep = compare_float32.compare(a, b)
        self.assertAlmostEqual(rep["max_abs_error"], 1e-3, places=6)
        self.assertEqual(rep["index_of_max_abs_error"], 10)

    def test_length_mismatch_and_nonfinite(self):
        a = np.zeros(4, np.float32)
        self.assertEqual(compare_float32.compare(a, np.zeros(5, np.float32))["status"], "length_mismatch")
        b = a.copy()
        b[0] = np.nan
        self.assertEqual(compare_float32.compare(a, b)["status"], "nonfinite")

    def test_sixteen_bit_quantisation_hides_sub_lsb_error(self):
        """Why 16-bit WAV comparisons cannot support float-parity claims."""
        t = np.arange(8000, dtype=np.float64)
        ref = (0.01 * np.sin(2 * np.pi * 440 * t / 16000)).astype(np.float32)
        cand = (ref.astype(np.float64) + 1e-7 * np.cos(t)).astype(np.float32)   # ~1e-7 true error
        float_err = compare_float32.compare(ref, cand)["max_abs_error"]
        q = lambda x: np.round(x.astype(np.float64) * 32768).astype(np.int16)  # noqa: E731
        quant_err = np.abs(q(ref).astype(np.int32) - q(cand).astype(np.int32)).max() / 32768
        self.assertLess(float_err, 2e-7)
        self.assertGreaterEqual(1 / 32768, 100 * float_err)       # one LSB >> true error
        self.assertTrue(quant_err in (0.0, 1 / 32768))            # quantised comparison can only say 0 or >= 1 LSB

    def test_load_bin_and_npy(self):
        with tempfile.TemporaryDirectory() as d:
            arr = np.arange(6, dtype=np.float32)
            (Path(d) / "a.bin").write_bytes(arr.astype("<f4").tobytes())
            np.save(Path(d) / "a.npy", arr.reshape(2, 3))
            np.testing.assert_array_equal(compare_float32.load_f32(Path(d) / "a.bin"), arr)
            np.testing.assert_array_equal(compare_float32.load_f32(Path(d) / "a.npy"), arr)
            (Path(d) / "odd.bin").write_bytes(b"123")
            with self.assertRaises(ValueError):
                compare_float32.load_f32(Path(d) / "odd.bin")


class WavlmConfigTests(unittest.TestCase):
    def test_diff_equal_and_different(self):
        self.assertTrue(wcfg.diff_cfg({"a": 1}, {"a": 1})["equal"])
        d = wcfg.diff_cfg({"extractor_mode": "default", "normalize": False, "x": 1},
                          {"extractor_mode": "layer_norm", "normalize": True, "y": 2})
        self.assertFalse(d["equal"])
        self.assertTrue(d["fields_with_different_values"]["extractor_mode"]["structural"])
        self.assertFalse(d["fields_with_different_values"]["normalize"]["structural"])
        self.assertEqual(d["fields_only_in_reconstructed"], ["x"])
        self.assertEqual(d["fields_only_in_original"], ["y"])

    def _shapes(self, norm_layers):
        shapes = {}
        for i in range(7):
            shapes[f"feature_extract.model.feature_extractor.conv_layers.{i}.0.weight"] = (512, 512, 3)
            if i in norm_layers:
                shapes[f"feature_extract.model.feature_extractor.conv_layers.{i}.2.weight"] = (512,)
                shapes[f"feature_extract.model.feature_extractor.conv_layers.{i}.2.bias"] = (512,)
        return shapes

    def test_conv_norm_classification_from_shapes(self):
        self.assertEqual(wcfg.classify_conv_norms(self._shapes({0}))["pattern"], "norm_parameters_on_first_conv_layer_only")
        self.assertEqual(wcfg.classify_conv_norms(self._shapes(set(range(7))))["pattern"], "norm_parameters_on_every_conv_layer")
        self.assertEqual(wcfg.classify_conv_norms(self._shapes({2, 5}))["pattern"], "unrecognised_pattern")
        self.assertEqual(wcfg.classify_conv_norms({"x.weight": (1,)})["pattern"], "no_conv_feature_extractor_keys_found")

    def test_verdict_stays_unverified_without_original(self):
        arch = wcfg.classify_conv_norms(self._shapes({0}))
        v = wcfg.verdict(False, None, arch, {})
        self.assertEqual(v["status"], "UNVERIFIED")
        diff = wcfg.diff_cfg({"normalize": False}, {"normalize": True})
        self.assertEqual(wcfg.verdict(True, diff, arch, {})["status"], "CONFIG_DIFFERS_FROM_ORIGINAL")
        self.assertEqual(wcfg.verdict(True, wcfg.diff_cfg({"a": 1}, {"a": 1}), arch, {})["status"], "CONFIG_MATCHES_ORIGINAL")

    def test_shipped_reconstructed_cfg_hash_matches_manifest(self):
        manifest = _common.read_json(_common.ASSETS / "manifest.json")["assets"]["wavlm_config"]
        self.assertEqual(_common.sha256_file(_common.MODEL_DIR / "wavlm_large_cfg.pt").upper(), manifest["sha256"].upper())
        self.assertEqual((_common.MODEL_DIR / "wavlm_large_cfg.pt").stat().st_size, manifest["size"])


class UpstreamContractTests(unittest.TestCase):
    def test_real_upstream_satisfies_contract(self):
        report = check_upstream_contract.check()
        self.assertTrue(report["ok"], [r for r in report["results"] if not r["ok"]])
        self.assertEqual(report["constants"]["ode_steps"], 2)
        self.assertEqual(report["constants"]["vc_offset_reset_threshold"], [4000])

    def test_mutated_upstream_is_detected(self):
        src = check_upstream_contract.RUN_RT.read_text(encoding="utf-8")
        for needle, repl in (("def _vc_step", "def _vc_step_renamed"), ("torch.randn(", "torch.rand(")):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "run_rt.py"
                path.write_text(src.replace(needle, repl, 1), encoding="utf-8")
                self.assertFalse(check_upstream_contract.check(path)["ok"], needle)


class FixtureRegistryTests(unittest.TestCase):
    def test_registry_matches_disk(self):
        import build_fixture_manifest as b
        recorded = _common.read_json(b.OUT)
        current = b.build()
        self.assertEqual({k: v["sha256"] for k, v in recorded["fixtures"].items()},
                         {k: v["sha256"] for k, v in current["fixtures"].items()})
        self.assertEqual(recorded["upstream"]["tree_digest_as_received"], current["upstream"]["tree_digest_as_received"])


class _FakeT:
    """Minimal stand-in for a torch tensor (detach/cpu/numpy/reshape)."""
    def __init__(self, a): self.a = np.asarray(a)
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.a
    def reshape(self, *s): return self.a.reshape(*s)
    def to(self, device=None, dtype=None): return self
    @property
    def shape(self): return self.a.shape


class _FakeTorch:
    def __init__(self): self.real_calls = []
    def randn(self, *size, **kw): self.real_calls.append(size); return _FakeT(np.zeros(size, np.float32))
    def from_numpy(self, a): return _FakeT(a)


class HarnessBookkeepingTests(unittest.TestCase):
    def test_noise_source_deterministic_replay_and_passthrough(self):
        s1, s2 = harness.Store(), harness.Store()
        n1 = harness.NoiseSource(_FakeTorch(), 7, None, s1)
        n2 = harness.NoiseSource(_FakeTorch(), 7, None, s2)
        a, b = n1(1, 8, 80, device=None, dtype=None).a, n2(1, 8, 80, device=None, dtype=None).a
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (1, 8, 80))
        c = harness.NoiseSource(_FakeTorch(), 8, None, harness.Store())(1, 8, 80).a
        self.assertFalse(np.array_equal(a, c))
        # replay of what was saved reproduces it exactly
        saved = np.stack(s1.noise_drawn)
        s3 = harness.Store()
        r = harness.NoiseSource(_FakeTorch(), None, saved, s3)(1, 8, 80).a
        np.testing.assert_array_equal(r, a)
        # exhaustion and wrong shape fail loudly
        rep = harness.NoiseSource(_FakeTorch(), None, saved, harness.Store())
        rep(1, 8, 80)
        with self.assertRaises(RuntimeError):
            rep(1, 8, 80)
        with self.assertRaises(RuntimeError):
            harness.NoiseSource(_FakeTorch(), None, saved, harness.Store())(1, 16, 80)
        # non-DiT randn calls are delegated untouched
        ft = _FakeTorch()
        harness.NoiseSource(ft, 1, None, harness.Store())(2, 3)
        self.assertEqual(ft.real_calls, [(2, 3)])

    def test_recorders_record_inputs_and_pass_outputs_through(self):
        store = harness.Store()
        asr = harness.AsrRecorder(lambda fb, off, req, att, cnn: (_FakeT([1.0]), _FakeT([2.0]), _FakeT([3.0])), store)
        out = asr(_FakeT(np.zeros((1, 11, 80))), 4, 4, _FakeT(np.zeros(2)), _FakeT(np.zeros(2)))
        self.assertEqual(len(out), 3)
        self.assertEqual(int(store.asr[0]["offset"][0]), 4)
        self.assertEqual(store.asr[0]["bn"].tolist(), [1.0])

        kv = [(_FakeT(np.zeros((1, 2, 4, 64))), _FakeT(np.zeros((1, 2, 4, 64))))]
        dit = harness.DitRecorder(lambda x, t, r, **kw: (_FakeT(np.ones((1, 8, 80))), kv), store, dump_kv=True)
        dit(_FakeT(np.zeros((1, 8, 80))), _FakeT(np.array([1.0])), _FakeT(np.array([0.0])),
            cond=_FakeT(np.zeros((1, 8, 256))), offset=12, kv_cache=kv)
        rec = store.dit[0]
        self.assertEqual((rec["t"], rec["r"], rec["offset"]), (1.0, 0.0, 12))
        self.assertEqual(rec["kv_in_shapes"], [[[1, 2, 4, 64], [1, 2, 4, 64]]])
        self.assertEqual(len(rec["kv_out"]), 1)

        class Voc:
            def decode(self, mel): return _FakeT(np.zeros(320))
        harness.VocoderRecorder(Voc(), store).decode(_FakeT(np.zeros((1, 80, 4))))
        self.assertEqual(store.vocoder[0]["wav_out"].shape, (320,))

        class Kaldi:
            def fbank(self, *a, **k): return _FakeT(np.zeros((3, 80)))
        harness.FbankShim(Kaldi(), store).fbank(1)
        self.assertEqual(store.fbank[0].shape, (3, 80))

    def test_flatten_tensors_handles_nesting(self):
        got = dict(harness.flatten_tensors([( _FakeT([1]), _FakeT([2]) ), {"a": _FakeT([3])}], "g"))
        self.assertEqual(sorted(got), ["g_0_0", "g_0_1", "g_1_a"])


class ReproducibilityTests(unittest.TestCase):
    def _make_run(self, root: Path, values, env_python="3.11"):
        root.mkdir(parents=True)
        np.save(root / "mel.npy", np.asarray(values, dtype=np.float32))
        man = {"profile": "streaming_v1", "preset": "40ms", "settings": {"noise": {"seed": 1}},
               "environment": {"python": env_python, "packages": {}},
               "files": {"mel.npy": {"sha256": _common.sha256_file(root / "mel.npy")}}}
        _common.write_json_lf(root / "fixture_manifest.json", man)

    def test_identical_different_and_stale(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._make_run(d / "a", [1, 2, 3])
            self._make_run(d / "b", [1, 2, 3])
            self.assertTrue(check_reproducibility.compare_runs(d / "a", d / "b")["byte_identical"])
            self._make_run(d / "c", [1, 2, 3.5])
            rep = check_reproducibility.compare_runs(d / "a", d / "c")
            self.assertFalse(rep["byte_identical"])
            self.assertAlmostEqual(rep["differing_files"][0]["max_abs_diff"], 0.5)
            np.save(d / "b" / "mel.npy", np.asarray([9, 9, 9], np.float32))   # edit file, leave manifest stale
            rep = check_reproducibility.compare_runs(d / "a", d / "b")
            self.assertTrue(rep["manifest_hash_does_not_match_disk"])
            self.assertFalse(rep["byte_identical"])


@unittest.skipUnless(HAVE_ONNX, "onnx not installed")
class OnnxInspectTests(unittest.TestCase):
    @staticmethod
    def _graph(path: Path, in_names, out_names, weight_value=1.0):
        w = numpy_helper.from_array(np.full((4,), weight_value, np.float32), "w")
        nodes, prev, outs = [], in_names[0], []
        nodes.append(helper.make_node("Add", [in_names[0], "w"], [out_names[0]]))
        inputs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [4]) for n in in_names]
        outputs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [4]) for n in out_names]
        extra = []
        for n in out_names[1:]:
            extra.append(helper.make_node("Identity", [in_names[0]], [n]))
        g = helper.make_graph(nodes + extra, "g", inputs, outputs, initializer=[w])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        onnx.save(m, str(path))

    def test_pair_and_signature_analysis(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._graph(d / "a.onnx", ["x"], ["y"])
            self._graph(d / "b.onnx", ["x"], ["y"])
            self._graph(d / "c.onnx", ["x"], ["y"], weight_value=2.0)
            ga, gb, gc = (inspect_onnx.analyse_graph(d / n) for n in ("a.onnx", "b.onnx", "c.onnx"))
            self.assertTrue(inspect_onnx.compare_pair(ga, gb)["identical_file_bytes"])
            pc = inspect_onnx.compare_pair(ga, gc)
            self.assertFalse(pc["identical_weights"])
            self.assertTrue(pc["identical_structure"])
            self.assertFalse(pc["identical_file_bytes"])
            self.assertEqual([i["name"] for i in ga["inputs"]], ["x"])      # initializers are not inputs
            self.assertEqual(ga["onnxruntime"]["inputs"][0]["name"], "x")   # real ORT session was created

    def test_rust_contract_mismatch_and_match(self):
        """Reproduces the audit's concern: export-script names vs names the Rust ASR wrapper feeds.

        The stateful ASR wrapper reads all three graph outputs, so a matching graph
        must declare ``bn``, ``att_out`` and ``cnn_out``.
        """
        asr_outputs = ["bn", "att_out", "cnn_out"]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            # Negative: export-script input names do not match what Rust feeds.
            self._graph(d / "fastu2pp_80ms.onnx",
                        ["fbanks", "offset", "req_cache", "att_cache", "cnn_cache"], ["bn", "att_cache_out", "cnn_cache_out"])
            # Positive: correct names for both inputs and the three outputs.
            self._graph(d / "fastu2pp_160ms.onnx", ["fb", "offset", "req", "att", "cnn"], asr_outputs)
            graphs = {p.name: inspect_onnx.analyse_graph(p) for p in d.glob("*.onnx")}
            findings = {f["graph"]: f for f in inspect_onnx.rust_contract(graphs, _common.ROOT) if f.get("crate") == "exvc1-asr"}
            self.assertEqual(findings["fastu2pp_80ms.onnx"]["status"], "MISMATCH")
            self.assertIn("fb", findings["fastu2pp_80ms.onnx"]["inputs_rust_expects_but_graph_lacks"])
            self.assertEqual(findings["fastu2pp_160ms.onnx"]["status"], "ok")

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            # Negative: correct inputs, but the recurrent cache outputs are absent.
            self._graph(d / "fastu2pp_160ms.onnx", ["fb", "offset", "req", "att", "cnn"], ["bn"])
            graphs = {p.name: inspect_onnx.analyse_graph(p) for p in d.glob("*.onnx")}
            findings = {f["graph"]: f for f in inspect_onnx.rust_contract(graphs, _common.ROOT) if f.get("crate") == "exvc1-asr"}
            missing = findings["fastu2pp_160ms.onnx"]
            self.assertEqual(missing["status"], "MISMATCH")
            self.assertEqual(missing["outputs_rust_reads_but_graph_lacks"], ["att_out", "cnn_out"])
            self.assertEqual(missing["inputs_rust_expects_but_graph_lacks"], [])

    def test_rust_name_parser_on_real_sources(self):
        # The decoder source now holds two explicit contracts: the original
        # no-cache graph and the B2-B Option B cached v2 graph (GTM plus four
        # KV pairs). The text parser reports the union of literal input names.
        expect = {"exvc1-asr": (["fb", "offset", "req", "att", "cnn"], ["bn", "att_out", "cnn_out"]),
                  "exvc1-decoder": (["x", "t", "r", "cond", "spks", "offset", "gtm_k", "gtm_v",
                                     "k1", "v1", "k2", "v2", "k3", "v3", "k4", "v4"], ["velocity"]),
                  "exvc1-speaker": (["wavlm_features"], ["speaker_embedding"])}
        for crate, spec in inspect_onnx.RUST_CONSUMERS.items():
            parsed = inspect_onnx.parse_rust_io((_common.ROOT / spec["source"]).read_text(encoding="utf-8"))
            self.assertEqual((parsed["inputs"], parsed["outputs"]), expect[crate], crate)


if __name__ == "__main__":
    unittest.main()
