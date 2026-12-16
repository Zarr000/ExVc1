from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "reference" / "instrument_streaming_speaker_a1.py"
SPEC = importlib.util.spec_from_file_location("speaker_a1_instrumentation", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_aggregation_preserves_upstream_layout_and_epsilon() -> None:
    hidden_states = [
        torch.full((1, 5, 1024), float(index), dtype=torch.float32)
        for index in range(25)
    ]
    logits = torch.zeros(25, dtype=torch.float32)

    got_logits, weights, weighted_btc, weighted_bct_eps = MODULE.aggregate_hidden_states(
        hidden_states, logits
    )

    expected_mean = torch.full((1, 5, 1024), 12.0, dtype=torch.float32)
    assert torch.equal(got_logits, logits)
    assert weights.shape == (25,)
    assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-7, rtol=0.0)
    assert weighted_btc.shape == (1, 5, 1024)
    assert torch.equal(weighted_btc, expected_mean)
    assert weighted_bct_eps.shape == (1, 1024, 5)
    assert torch.equal(weighted_bct_eps, expected_mean.transpose(1, 2) + 1e-6)


def test_aggregation_repeats_bitwise_with_fixed_inputs() -> None:
    generator = torch.Generator(device="cpu").manual_seed(4417)
    hidden_states = [torch.randn((1, 7, 1024), generator=generator) for _ in range(25)]
    logits = torch.randn((25,), generator=generator)

    first = MODULE.aggregate_hidden_states(hidden_states, logits)
    second = MODULE.aggregate_hidden_states(hidden_states, logits)

    for left, right in zip(first, second):
        assert torch.equal(left, right)


def test_expected_output_contract_is_raw_256_dimensional_vector() -> None:
    # The instrumentation deliberately does not normalize this tensor.
    raw_embedding = torch.arange(256, dtype=torch.float32).reshape(1, 256)
    captured = MODULE.tensor_to_numpy(raw_embedding)

    assert captured.shape == (1, 256)
    assert captured.dtype == np.float32
    assert not np.isclose(np.linalg.norm(captured), 1.0)
    assert np.array_equal(captured, np.arange(256, dtype=np.float32).reshape(1, 256))


class _FakeEncoder(torch.nn.Module):
    """Stand-in for WavLM's encoder: run every layer, then return the last output."""

    def __init__(self, num_layers: int, length: int) -> None:
        super().__init__()
        self.length = length
        self.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(num_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _FakeFeatureExtract(torch.nn.Module):
    def __init__(self, num_layers: int = 24, length: int = 7) -> None:
        super().__init__()
        self.length = length
        self._hook_hiddens: list[tuple[str, torch.Tensor]] = []
        self._batch = 1
        self.model = torch.nn.Module()
        self.model.encoder = _FakeEncoder(num_layers, length)

        def make_layer_handler(layer_id: int):
            def handler(_module: torch.nn.Module, _inputs, _output) -> None:
                self._hook_hiddens.append((
                    f"self.model.encoder.layers[{layer_id}]",
                    torch.full(
                        (self._batch, self.length, 1024),
                        layer_id / 10.0,
                        dtype=torch.float32,
                    ),
                ))
            return handler

        for layer_id in range(num_layers):
            self.model.encoder.layers[layer_id].register_forward_hook(
                make_layer_handler(layer_id)
            )

        def encoder_handler(_module: torch.nn.Module, _inputs, _output) -> None:
            self._hook_hiddens.append((
                "self.model.encoder",
                torch.full(
                    (self._batch, self.length, 1024),
                    num_layers / 10.0,
                    dtype=torch.float32,
                ),
            ))

        self.model.encoder.register_forward_hook(encoder_handler)

    def forward(self, samples):
        self._batch = len(samples)
        self._hook_hiddens.clear()
        self.model.encoder(
            torch.zeros((self._batch, self.length, 1024), dtype=torch.float32)
        )

    def __call__(self, samples):
        result = super().__call__(samples) or {}
        result["_hidden_states_info"], result["hidden_states"] = zip(
            *list(self._hook_hiddens)
        )
        result["last_hidden_state"] = result["hidden_states"][-1]
        return result


class _FakePooling(torch.nn.Module):
    def forward(self, x):
        mean = x.mean(dim=2)
        std = x.var(dim=2, unbiased=False).sqrt()
        return torch.cat([mean, std], dim=1)


class _FakeSpeakerModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.feat_num = 25
        self.feature_selection = "hidden_states"
        self.feature_weight = torch.nn.Parameter(torch.linspace(-0.5, 0.5, 25))
        self.feature_extract = _FakeFeatureExtract()
        self.instance_norm = torch.nn.InstanceNorm1d(1024)
        self.layer1 = torch.nn.Conv1d(1024, 512, kernel_size=1)
        self.layer2 = torch.nn.Conv1d(512, 512, kernel_size=1)
        self.layer3 = torch.nn.Conv1d(512, 512, kernel_size=1)
        self.layer4 = torch.nn.Conv1d(512, 512, kernel_size=1)
        self.conv = torch.nn.Conv1d(1536, 1536, kernel_size=1)
        self.pooling = _FakePooling()
        self.bn = torch.nn.Identity()
        self.linear = torch.nn.Linear(3072, 256)

    def forward(self, x):
        features = self.feature_extract([sample for sample in x])[self.feature_selection]
        stacked = torch.stack(features, dim=0)
        weights = torch.nn.functional.softmax(self.feature_weight, dim=-1)
        x = (weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * stacked).sum(dim=0)
        x = x.transpose(1, 2) + 1e-6
        x = self.instance_norm(x)
        out1 = self.layer1(x)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)
        out = torch.cat([out2, out3, out4], dim=1)
        out = torch.relu(self.conv(out))
        out = self.bn(self.pooling(out))
        return self.linear(out)


def test_passive_trace_hooks_capture_upstream_contract_with_fake_modules(tmp_path: Path) -> None:
    model = _FakeSpeakerModel().eval()
    trace = MODULE.SpeakerTrace(model)
    trace.attach()
    try:
        waveform = torch.zeros((1, 32000), dtype=torch.float32)
        with torch.no_grad():
            output = model(waveform)
        result = trace.finalize()
    finally:
        trace.detach()

    values = result["values"]
    assert result["hidden_state_count"] == 25
    assert result["hidden_state_shapes"] == [[1, 7, 1024]] * 25
    assert result["aggregation_matches_instance_norm_input_exactly"]
    assert torch.equal(values["model_forward_output"], output)
    assert values["waveform_post_downmix_resample"].shape == (1, 32000)
    assert values["instance_norm_output_bct"].shape == (1, 1024, 7)
    assert values["ecapa_conv_input_bct"].shape == (1, 1536, 7)
    assert values["ecapa_linear_output"].shape == (1, 256)

    values["public_extract_embedding_return"] = output.detach().clone()
    saved = MODULE.save_trace(tmp_path, values, {"profile": "synthetic_unit_test"})
    assert saved["file_count"] == 44
    assert (tmp_path / "fixture_manifest.json").is_file()
    assert (tmp_path / "wavlm" / "hidden_state_00_encoder_layer_00_input.npy").is_file()
    assert (tmp_path / "wavlm" / "hidden_state_24_encoder_output.npy").is_file()
    assert (tmp_path / "ecapa" / "conv_input_concat_layer2_3_4.npy").is_file()
    assert (tmp_path / "ecapa" / "raw_embedding.npy").is_file()
