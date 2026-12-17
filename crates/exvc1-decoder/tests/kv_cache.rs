//! Contract tests for the M5-B Rust KV cache state machine.
//!
//! Every tensor value is a deterministic function of `(tag, layer, head, frame,
//! dim)`, so a wrong slice, a swapped head/frame index, or an update applied in
//! the wrong order changes the observed values, not just the shape.
//!
//! The expected sequence is built by a small independent simulator that applies
//! the upstream rule literally: concatenate, drop the future block, then keep
//! the newest `cap` frames.

use exvc1_decoder::{
    caps, CacheError, DitPreset, FreshKv, KvCache, PostStepKv, KV_DEPTH, KV_DIM_HEAD, KV_HEADS,
    RESET_THRESHOLD, T_P,
};

const UNIT: usize = KV_HEADS * KV_DIM_HEAD;

fn value(tag: u32, layer: usize, head: usize, frame: usize, dim: usize) -> f32 {
    tag as f32 * 1_000_000.0
        + layer as f32 * 100_000.0
        + head as f32 * 10_000.0
        + frame as f32 * 100.0
        + dim as f32
}

fn v_value(tag: u32, layer: usize, head: usize, frame: usize, dim: usize) -> f32 {
    -value(tag, layer, head, frame, dim) - 1.0
}

fn fresh_values(preset: DitPreset, tag: u32) -> FreshKv {
    let frames = preset.cond_frames();
    let mut k = Vec::with_capacity(KV_DEPTH);
    let mut v = Vec::with_capacity(KV_DEPTH);
    for layer in 0..KV_DEPTH {
        let mut kl = Vec::with_capacity(frames * UNIT);
        let mut vl = Vec::with_capacity(frames * UNIT);
        for head in 0..KV_HEADS {
            for frame in 0..frames {
                for dim in 0..KV_DIM_HEAD {
                    kl.push(value(tag, layer, head, frame, dim));
                    vl.push(v_value(tag, layer, head, frame, dim));
                }
            }
        }
        k.push(kl);
        v.push(vl);
    }
    FreshKv {
        k: k.try_into().expect("four layers"),
        v: v.try_into().expect("four layers"),
        frames,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrameId {
    tag: u32,
    frame: usize,
}

fn fresh_ids(preset: DitPreset, tag: u32) -> Vec<FrameId> {
    (0..preset.cond_frames())
        .map(|frame| FrameId { tag, frame })
        .collect()
}

/// Upstream transition, written independently of the implementation:
/// concatenate, drop the future block, then keep the newest `cap` frames.
fn reference_next(cached: &[FrameId], fresh: &[FrameId], block: usize, cap: usize) -> Vec<FrameId> {
    let mut out = Vec::with_capacity(cached.len() + fresh.len());
    out.extend_from_slice(cached);
    out.extend_from_slice(fresh);
    out.truncate(out.len() - block);
    if out.len() > cap {
        out.drain(..out.len() - cap);
    }
    out
}

fn assert_layer_matches(cache: &KvCache, layer_index: usize, expected: &[FrameId]) {
    let layer = cache.layer(layer_index);
    assert_eq!(
        layer.frames(),
        expected.len(),
        "layer {layer_index} frame count"
    );
    for head in 0..KV_HEADS {
        for (frame, &id) in expected.iter().enumerate() {
            for dim in 0..KV_DIM_HEAD {
                let expected_k = value(id.tag, layer_index, head, id.frame, dim);
                let expected_v = v_value(id.tag, layer_index, head, id.frame, dim);
                assert_eq!(
                    layer.k_frame(head, frame)[dim].to_bits(),
                    expected_k.to_bits(),
                    "K layer {layer_index} head {head} frame {frame} dim {dim}"
                );
                assert_eq!(
                    layer.v_frame(head, frame)[dim].to_bits(),
                    expected_v.to_bits(),
                    "V layer {layer_index} head {head} frame {frame} dim {dim}"
                );
            }
        }
    }
}

fn assert_cache_matches(cache: &KvCache, expected: &[Vec<FrameId>; KV_DEPTH]) {
    for (layer, layer_expected) in expected.iter().enumerate() {
        assert_layer_matches(cache, layer, layer_expected);
    }
}

fn run_windows(preset: DitPreset, windows: u32) -> KvCache {
    let mut cache = KvCache::new(preset);
    let mut expected: [Vec<FrameId>; KV_DEPTH] = std::array::from_fn(|_| Vec::new());
    let caps = caps(preset);
    for tag in 0..windows {
        let fresh = fresh_values(preset, tag);
        let ids = fresh_ids(preset, tag);
        for layer in 0..KV_DEPTH {
            expected[layer] =
                reference_next(&expected[layer], &ids, preset.block_size(), caps[layer]);
        }
        let step = cache.begin_step();
        cache
            .commit_final_eval(step, &fresh)
            .expect("valid fresh K/V");
        assert_cache_matches(&cache, &expected);
        cache.advance_offset();
    }
    cache
}

#[test]
fn caps_match_upstream_per_layer_formula() {
    assert_eq!(T_P, [2, 2, 1, 1]);
    assert_eq!(caps(DitPreset::Ms40), [12, 12, 8, 8]);
    assert_eq!(caps(DitPreset::Ms120), [36, 36, 24, 24]);
    assert_eq!(caps(DitPreset::Ms40).len(), KV_DEPTH);
    assert_eq!(RESET_THRESHOLD, 4000);
}

#[test]
fn cold_cache_starts_empty_at_offset_zero() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let mut cache = KvCache::new(preset);
        assert_eq!(cache.preset(), preset);
        assert_eq!(cache.offset(), 0);
        for layer in 0..KV_DEPTH {
            assert_eq!(cache.layer(layer).frames(), 0);
            assert!(cache.layer(layer).k().is_empty());
            assert!(cache.layer(layer).v().is_empty());
        }
        let step = cache.begin_step();
        assert_eq!(step.snapshot().offset(), 0);
        for layer in 0..KV_DEPTH {
            assert_eq!(step.snapshot().frames(layer), 0);
        }
    }
}

#[test]
fn first_window_drops_the_future_block() {
    let preset = DitPreset::Ms40;
    let mut cache = KvCache::new(preset);
    let fresh = fresh_values(preset, 9);
    let step = cache.begin_step();
    cache.commit_final_eval(step, &fresh).unwrap();

    for layer in 0..KV_DEPTH {
        let expected: Vec<FrameId> = (0..4).map(|frame| FrameId { tag: 9, frame }).collect();
        assert_layer_matches(&cache, layer, &expected);
    }
}

#[test]
fn trim_happens_before_the_history_cap() {
    let preset = DitPreset::Ms40;
    let cache = run_windows(preset, 4);

    // Layer 0 (cap 12): concat 12 cached + 8 fresh = 20; trim 4 -> 16;
    // slide to 12. Sliding first would have left 8.
    assert_eq!(cache.layer(0).frames(), 12);
    // Layer 2 (cap 8): concat 8 + 8 = 16; trim 4 -> 12; slide to 8.
    // Sliding first would have left 4.
    assert_eq!(cache.layer(2).frames(), 8);
}

#[test]
fn per_layer_caps_hold_in_steady_state() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let cache = run_windows(preset, 10);
        let expected_caps = caps(preset);
        for (layer, expected_frames) in expected_caps.iter().enumerate() {
            assert_eq!(
                cache.layer(layer).frames(),
                *expected_frames,
                "{preset:?} layer {layer}"
            );
        }
    }
}

#[test]
fn cached_values_are_preserved_bitwise_and_not_aliased() {
    let preset = DitPreset::Ms40;
    let mut cache = KvCache::new(preset);
    let mut fresh = fresh_values(preset, 5);
    let original_k = fresh.k[0][0];
    let original_v = fresh.v[3][7];

    let step = cache.begin_step();
    cache.commit_final_eval(step, &fresh).unwrap();

    assert_eq!(
        cache.layer(0).k_frame(0, 0)[0].to_bits(),
        original_k.to_bits()
    );
    assert_eq!(
        cache.layer(3).v_frame(0, 0)[7].to_bits(),
        original_v.to_bits()
    );

    fresh.k[0][0] = -12345.0;
    fresh.v[3][7] = 54321.0;
    assert_eq!(
        cache.layer(0).k_frame(0, 0)[0].to_bits(),
        original_k.to_bits()
    );
    assert_eq!(
        cache.layer(3).v_frame(0, 0)[7].to_bits(),
        original_v.to_bits()
    );
}

#[test]
fn pre_step_snapshot_is_immutable_and_shared() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let mut cache = KvCache::new(preset);
        let step = cache.begin_step();
        let first_read = step.snapshot().clone();
        let second_read = step.snapshot().clone();
        assert_eq!(first_read, second_read);

        let before_commit = first_read.clone();
        cache
            .commit_final_eval(step, &fresh_values(preset, 1))
            .unwrap();
        assert_eq!(first_read, before_commit);
        assert_eq!(first_read.offset(), 0);
        assert_eq!(first_read.frames(0), 0);

        // The cache moved on; the old snapshot did not.
        assert_ne!(first_read, cache.begin_step().snapshot().clone());
    }
}

#[test]
fn commit_updates_cache_but_not_offset() {
    let preset = DitPreset::Ms40;
    let mut cache = KvCache::new(preset);
    let step = cache.begin_step();
    let offset_before = cache.offset();

    cache
        .commit_final_eval(step, &fresh_values(preset, 1))
        .unwrap();
    assert_eq!(cache.offset(), offset_before);
    assert_eq!(cache.layer(0).frames(), 4);

    cache.advance_offset();
    assert_eq!(cache.offset(), 4);
}

#[test]
fn stale_or_double_commit_is_rejected() {
    let preset = DitPreset::Ms40;
    let mut cache = KvCache::new(preset);
    let first = cache.begin_step();
    let second = cache.begin_step();
    // The second begin_step is a new logical step, so the first is already stale.
    assert_eq!(
        cache.commit_final_eval(first, &fresh_values(preset, 1)),
        Err(CacheError::StaleSnapshot)
    );
    cache
        .commit_final_eval(second, &fresh_values(preset, 1))
        .unwrap();

    let mut cache = run_windows(preset, 2);
    let step = cache.begin_step();
    cache.reset();
    assert_eq!(
        cache.commit_final_eval(step, &fresh_values(preset, 3)),
        Err(CacheError::StaleSnapshot)
    );
}

#[test]
fn no_op_reset_still_invalidates_the_snapshot() {
    let preset = DitPreset::Ms40;
    let mut cache = KvCache::new(preset);
    let step = cache.begin_step();
    let revision_before = cache.revision();

    // The cache is already empty at offset zero, so this reset changes nothing.
    for layer in 0..KV_DEPTH {
        assert_eq!(cache.layer(layer).frames(), 0);
    }
    assert_eq!(cache.offset(), 0);
    cache.reset();
    for layer in 0..KV_DEPTH {
        assert_eq!(cache.layer(layer).frames(), 0);
    }
    assert_eq!(cache.offset(), 0);

    assert!(
        cache.revision() > revision_before,
        "a no-op reset must still advance the revision"
    );
    let after_reset = cache.revision();
    assert_eq!(
        cache.commit_final_eval(step, &fresh_values(preset, 1)),
        Err(CacheError::StaleSnapshot)
    );
    assert_eq!(
        cache.revision(),
        after_reset,
        "a rejected commit must not advance the revision"
    );
    assert_eq!(
        cache.layer(0).frames(),
        0,
        "a rejected commit must not mutate the cache"
    );
}

#[test]
fn advancing_offset_invalidates_the_snapshot() {
    let preset = DitPreset::Ms40;
    let mut cache = run_windows(preset, 1);
    let step = cache.begin_step();
    let offset = cache.offset();
    let frames = cache.layer(0).frames();

    cache.advance_offset();
    assert_eq!(cache.offset(), offset + 4);

    assert_eq!(
        cache.commit_final_eval(step, &fresh_values(preset, 9)),
        Err(CacheError::StaleSnapshot)
    );
    assert_eq!(cache.layer(0).frames(), frames);
}

#[test]
fn second_begin_step_is_the_only_valid_snapshot() {
    let preset = DitPreset::Ms40;
    let mut cache = KvCache::new(preset);
    let first = cache.begin_step();
    let first_revision = first.snapshot().revision();
    let second = cache.begin_step();
    let second_revision = second.snapshot().revision();

    assert!(second_revision > first_revision);
    assert_eq!(
        cache.commit_final_eval(first, &fresh_values(preset, 1)),
        Err(CacheError::StaleSnapshot)
    );
    cache
        .commit_final_eval(second, &fresh_values(preset, 2))
        .unwrap();
    assert_eq!(cache.layer(0).frames(), 4);
}

#[test]
fn successful_commit_and_begin_step_advance_the_revision() {
    let preset = DitPreset::Ms40;
    let mut cache = KvCache::new(preset);
    let start = cache.revision();

    let step = cache.begin_step();
    let after_begin = cache.revision();
    assert!(after_begin > start);
    assert_eq!(step.snapshot().revision(), after_begin);

    cache
        .commit_final_eval(step, &fresh_values(preset, 1))
        .unwrap();
    assert!(
        cache.revision() > after_begin,
        "a successful commit must advance the revision"
    );
}

#[test]
fn revision_progression_holds_for_both_presets() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let mut cache = KvCache::new(preset);
        let mut last = cache.revision();
        for tag in 0..5u32 {
            let step = cache.begin_step();
            assert!(
                cache.revision() > last,
                "{preset:?} begin_step must advance the revision"
            );
            assert_eq!(step.snapshot().revision(), cache.revision());
            last = cache.revision();

            cache
                .commit_final_eval(step, &fresh_values(preset, tag))
                .unwrap();
            assert!(
                cache.revision() > last,
                "{preset:?} commit must advance the revision"
            );
            last = cache.revision();

            cache.advance_offset();
            assert!(
                cache.revision() > last,
                "{preset:?} advance_offset must advance the revision"
            );
            last = cache.revision();
        }
    }
}

#[test]
fn snapshot_offset_and_key_positions_are_consistent() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let mut cache = KvCache::new(preset);
        for tag in 0..8u32 {
            let step = cache.begin_step();
            {
                let snapshot = step.snapshot();
                assert_eq!(snapshot.offset(), cache.offset());
                assert_eq!(snapshot.revision(), cache.revision());
                for layer in 0..KV_DEPTH {
                    let frames = snapshot.frames(layer);
                    assert_eq!(frames, cache.layer(layer).frames());
                    assert!(
                        snapshot.offset() >= frames as i64,
                        "{preset:?} layer {layer}: offset must cover cached frames"
                    );
                    assert_eq!(
                        snapshot.first_key_position(layer),
                        snapshot.offset() - frames as i64
                    );
                    for i in 0..snapshot.key_len(layer) {
                        let position = snapshot
                            .checked_key_position(layer, i)
                            .expect("every key must have a valid position");
                        assert_eq!(position, snapshot.offset() - frames as i64 + i as i64);
                        assert!(position >= 0, "{preset:?} layer {layer} key {i}");
                    }
                    assert_eq!(
                        snapshot.checked_key_position(layer, snapshot.key_len(layer)),
                        None
                    );
                }
            }
            cache
                .commit_final_eval(step, &fresh_values(preset, tag))
                .unwrap();
            cache.advance_offset();
        }
    }
}

#[test]
fn commit_ode_step_persists_only_the_second_eval() {
    let preset = DitPreset::Ms40;
    let mut cache = KvCache::new(preset);
    let step = cache.begin_step();
    let evals = [fresh_values(preset, 2), fresh_values(preset, 3)];
    cache.commit_ode_step(step, &evals).unwrap();

    // First window keeps fresh frames 0..3, so the newest frame is frame 3.
    assert_eq!(cache.layer(0).frames(), 4);
    assert_eq!(
        cache.layer(0).k_frame(0, 3)[0].to_bits(),
        value(3, 0, 0, 3, 0).to_bits()
    );
    assert_ne!(
        cache.layer(0).k_frame(0, 3)[0].to_bits(),
        value(2, 0, 0, 3, 0).to_bits()
    );
}

/// `R = min(L, max(0, O - N))`, with `N = C - B`.
fn retained_prefix(len: usize, cond: usize, block: usize, out: usize) -> usize {
    let new_frames = cond.saturating_sub(block);
    len.min(out.saturating_sub(new_frames))
}

#[test]
fn transport_prefix_arithmetic_covers_warm_and_saturated_cases() {
    // Warm: the whole snapshot fits, so R == L.
    assert_eq!(retained_prefix(4, 8, 4, 8), 4);
    assert_eq!(retained_prefix(8, 16, 4, 20), 8);
    // Saturated: only a suffix survives, so R < L.
    assert_eq!(retained_prefix(12, 8, 4, 12), 8);
    assert_eq!(retained_prefix(36, 16, 4, 36), 24);
    // O < N must clamp to zero instead of underflowing.
    assert_eq!(retained_prefix(0, 8, 4, 3), 0);
    // L smaller than the retained-new count clamps to L.
    assert_eq!(retained_prefix(2, 8, 4, 8), 2);
}

#[test]
fn transport_prefix_matches_the_snapshot_suffix() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let cond = preset.cond_frames();
        let block = preset.block_size();
        let mut cache = KvCache::new(preset);
        let mut saw_whole_snapshot = false;
        let mut saw_saturated_suffix = false;

        for tag in 0..12u32 {
            let step = cache.begin_step();
            let snapshot = step.snapshot().clone();
            cache
                .commit_final_eval(step, &fresh_values(preset, tag))
                .unwrap();

            for layer in 0..KV_DEPTH {
                let len = snapshot.frames(layer);
                let out = cache.layer(layer).frames();
                let r = retained_prefix(len, cond, block, out);
                if r == len && len > 0 {
                    saw_whole_snapshot = true;
                }
                if r < len {
                    saw_saturated_suffix = true;
                }

                for head in 0..KV_HEADS {
                    for j in 0..r {
                        let old = len - r + j;
                        for dim in 0..KV_DIM_HEAD {
                            assert_eq!(
                                cache.layer(layer).k_frame(head, j)[dim].to_bits(),
                                snapshot.layer(layer).k_frame(head, old)[dim].to_bits(),
                                "K {preset:?} layer {layer} head {head}: out {j} != snap {old}"
                            );
                            assert_eq!(
                                cache.layer(layer).v_frame(head, j)[dim].to_bits(),
                                snapshot.layer(layer).v_frame(head, old)[dim].to_bits(),
                                "V {preset:?} layer {layer} head {head}: out {j} != snap {old}"
                            );
                        }
                    }
                }
            }
            cache.advance_offset();
        }

        assert!(
            saw_whole_snapshot,
            "{preset:?} must exercise the warm whole-snapshot case"
        );
        assert!(
            saw_saturated_suffix,
            "{preset:?} must exercise the saturated suffix case"
        );
    }
}

#[test]
fn key_positions_match_the_oracle_tail_alignment() {
    // 40 ms oracle, last window: offset 204, caps [12,12,8,8],
    // key_len [20,20,16,16], first [192,192,196,196], last 211.
    let mut cache = run_windows(DitPreset::Ms40, 4);
    assert_eq!(cache.offset(), 16);
    for _ in 0..47 {
        cache.advance_offset();
    }
    assert_eq!(cache.offset(), 204);
    let step = cache.begin_step();
    let snapshot = step.snapshot();
    assert_eq!(snapshot.offset(), 204);
    assert_eq!(
        [
            snapshot.frames(0),
            snapshot.frames(1),
            snapshot.frames(2),
            snapshot.frames(3)
        ],
        [12, 12, 8, 8]
    );
    assert_eq!(
        [
            snapshot.key_len(0),
            snapshot.key_len(1),
            snapshot.key_len(2),
            snapshot.key_len(3)
        ],
        [20, 20, 16, 16]
    );
    assert_eq!(
        [
            snapshot.first_key_position(0),
            snapshot.first_key_position(1),
            snapshot.first_key_position(2),
            snapshot.first_key_position(3)
        ],
        [192, 192, 196, 196]
    );
    assert_eq!(
        [
            snapshot.last_key_position(0),
            snapshot.last_key_position(1),
            snapshot.last_key_position(2),
            snapshot.last_key_position(3)
        ],
        [211, 211, 211, 211]
    );

    // 120 ms oracle, last window: offset 180, caps [36,36,24,24],
    // key_len [52,52,40,40], first [144,144,156,156], last 195.
    let mut cache = run_windows(DitPreset::Ms120, 4);
    assert_eq!(cache.offset(), 48);
    for _ in 0..11 {
        cache.advance_offset();
    }
    assert_eq!(cache.offset(), 180);
    let step = cache.begin_step();
    let snapshot = step.snapshot();
    assert_eq!(snapshot.offset(), 180);
    assert_eq!(
        [
            snapshot.frames(0),
            snapshot.frames(1),
            snapshot.frames(2),
            snapshot.frames(3)
        ],
        [36, 36, 24, 24]
    );
    assert_eq!(
        [
            snapshot.key_len(0),
            snapshot.key_len(1),
            snapshot.key_len(2),
            snapshot.key_len(3)
        ],
        [52, 52, 40, 40]
    );
    assert_eq!(
        [
            snapshot.first_key_position(0),
            snapshot.first_key_position(1),
            snapshot.first_key_position(2),
            snapshot.first_key_position(3)
        ],
        [144, 144, 156, 156]
    );
    assert_eq!(
        [
            snapshot.last_key_position(0),
            snapshot.last_key_position(1),
            snapshot.last_key_position(2),
            snapshot.last_key_position(3)
        ],
        [195, 195, 195, 195]
    );
}

fn check_reset_boundary(preset: DitPreset) {
    let chunk = preset.chunk_size() as i64;
    let mut cache = KvCache::new(preset);

    // One committed window, then jump to the last offset below 4000.
    let step = cache.begin_step();
    cache
        .commit_final_eval(step, &fresh_values(preset, 1))
        .unwrap();
    cache.advance_offset();
    assert_eq!(cache.offset(), chunk);
    while cache.offset() < 3996 {
        cache.advance_offset();
    }
    assert_eq!(cache.offset(), 3996);

    let frames_before = cache.layer(0).frames();
    assert_eq!(frames_before, preset.chunk_size());

    // The 3996 window must run against the old cache, not reset.
    let step = cache.begin_step();
    assert_eq!(step.snapshot().offset(), 3996);
    assert_eq!(step.snapshot().frames(0), frames_before);
    cache
        .commit_final_eval(step, &fresh_values(preset, 2))
        .unwrap();
    cache.advance_offset();
    assert_eq!(cache.offset(), 3996 + chunk);

    // advance_offset did not reset; the cache is still live at 4000/4008.
    assert_eq!(cache.layer(0).frames(), preset.chunk_size() * 2);

    // The next window resets before it reads anything.
    let step = cache.begin_step();
    assert_eq!(step.snapshot().offset(), 0);
    for layer in 0..KV_DEPTH {
        assert_eq!(step.snapshot().frames(layer), 0);
    }
    cache
        .commit_final_eval(step, &fresh_values(preset, 3))
        .unwrap();
    assert_eq!(cache.layer(0).frames(), preset.chunk_size());
    assert_eq!(cache.offset(), 0);
}

#[test]
fn reset_happens_at_the_next_step_start() {
    check_reset_boundary(DitPreset::Ms40);
    check_reset_boundary(DitPreset::Ms120);
}

#[test]
fn fresh_layer_count_is_validated() {
    let three_k = vec![vec![0.0f32; UNIT]; 3];
    let three_v = three_k.clone();
    assert_eq!(
        FreshKv::from_layers(three_k, three_v),
        Err(CacheError::LayerCount)
    );

    let four_k = vec![vec![0.0f32; UNIT]; 4];
    let five_v = vec![vec![0.0f32; UNIT]; 5];
    assert_eq!(
        FreshKv::from_layers(four_k, five_v),
        Err(CacheError::LayerCount)
    );
}

#[test]
fn fresh_tensor_shape_is_validated() {
    let preset = DitPreset::Ms40;
    let frames = preset.cond_frames();
    let count = UNIT * frames;
    let k = vec![vec![0.0f32; count]; 4];
    let v = k.clone();
    let good = FreshKv::from_layers(k.clone(), v.clone()).unwrap();
    assert_eq!(good.frames, frames);

    let mut ragged = k.clone();
    ragged[2].push(0.0);
    assert_eq!(
        FreshKv::from_layers(ragged, v.clone()),
        Err(CacheError::FreshSize)
    );

    let misaligned = UNIT + 1;
    let bad = vec![vec![0.0f32; misaligned]; 4];
    assert_eq!(
        FreshKv::from_layers(bad.clone(), bad),
        Err(CacheError::FreshSize)
    );

    let mut cache = KvCache::new(preset);
    let mut wrong_frames = fresh_values(preset, 1);
    wrong_frames.frames = frames - 1;
    let step = cache.begin_step();
    assert_eq!(
        cache.commit_final_eval(step, &wrong_frames),
        Err(CacheError::FreshLength)
    );

    let mut wrong_size = fresh_values(preset, 1);
    wrong_size.k[1].pop();
    let step = cache.begin_step();
    assert_eq!(
        cache.commit_final_eval(step, &wrong_size),
        Err(CacheError::FreshSize)
    );

    let mut non_finite = fresh_values(preset, 1);
    non_finite.k[0][0] = f32::NAN;
    let step = cache.begin_step();
    assert_eq!(
        cache.commit_final_eval(step, &non_finite),
        Err(CacheError::NonFinite)
    );
}

#[test]
fn repeated_execution_is_deterministic() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let left = run_windows(preset, 6);
        let right = run_windows(preset, 6);
        assert_eq!(left, right);
        for layer in 0..KV_DEPTH {
            assert_eq!(left.layer(layer).k(), right.layer(layer).k());
            assert_eq!(left.layer(layer).v(), right.layer(layer).v());
        }
    }
}

/// Build the Option B graph output for one evaluation from the independent
/// downstream rule and the previous simulated frame ids.
fn post_step_values(
    preset: DitPreset,
    expected: &[Vec<FrameId>; KV_DEPTH],
    tag: u32,
) -> PostStepKv {
    let fresh = fresh_ids(preset, tag);
    let caps = caps(preset);
    let block = preset.block_size();
    let mut k_layers = Vec::with_capacity(KV_DEPTH);
    let mut v_layers = Vec::with_capacity(KV_DEPTH);
    for layer in 0..KV_DEPTH {
        let next = reference_next(&expected[layer], &fresh, block, caps[layer]);
        let mut kl = Vec::with_capacity(next.len() * UNIT);
        let mut vl = Vec::with_capacity(next.len() * UNIT);
        for head in 0..KV_HEADS {
            for id in &next {
                for dim in 0..KV_DIM_HEAD {
                    kl.push(value(id.tag, layer, head, id.frame, dim));
                    vl.push(v_value(id.tag, layer, head, id.frame, dim));
                }
            }
        }
        k_layers.push(kl);
        v_layers.push(vl);
    }
    PostStepKv::from_layers(k_layers, v_layers).expect("valid post-step cache")
}

fn post_step_ids(
    preset: DitPreset,
    expected: &[Vec<FrameId>; KV_DEPTH],
    tag: u32,
) -> [Vec<FrameId>; KV_DEPTH] {
    let fresh = fresh_ids(preset, tag);
    let caps = caps(preset);
    let block = preset.block_size();
    std::array::from_fn(|layer| reference_next(&expected[layer], &fresh, block, caps[layer]))
}

fn assert_post_cache_matches(cache: &KvCache, expected: &[Vec<FrameId>; KV_DEPTH]) {
    assert_cache_matches(cache, expected);
}

#[test]
fn post_step_commit_stores_graph_output_without_retrimming() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let mut cache = KvCache::new(preset);
        let mut expected: [Vec<FrameId>; KV_DEPTH] = std::array::from_fn(|_| Vec::new());
        let layer_caps = caps(preset);

        for window in 0..8u32 {
            let step = cache.begin_step();
            assert_eq!(step.snapshot().frames(0), expected[0].len());
            let post1 = post_step_values(preset, &expected, window * 2 + 1);
            let next_expected = post_step_ids(preset, &expected, window * 2 + 2);
            let post2 = post_step_values(preset, &expected, window * 2 + 2);
            let evals = [post1, post2];

            cache.commit_ode_step(step, &evals).unwrap();
            expected = next_expected;
            assert_post_cache_matches(&cache, &expected);
            assert_eq!(cache.offset(), window as i64 * preset.chunk_size() as i64);
            for layer in 0..KV_DEPTH {
                assert_eq!(cache.layer(layer).frames(), expected[layer].len());
                assert!(cache.layer(layer).frames() <= layer_caps[layer]);
            }
            cache.advance_offset();
        }

        assert_eq!(
            [0, 1, 2, 3].map(|layer| cache.layer(layer).frames()),
            layer_caps
        );
    }
}

#[test]
fn post_step_rejects_malformed_or_reordered_outputs_without_mutation() {
    let preset = DitPreset::Ms40;
    let mut cache = KvCache::new(preset);
    let step = cache.begin_step();
    let mut expected: [Vec<FrameId>; KV_DEPTH] = std::array::from_fn(|_| Vec::new());
    let first = post_step_values(preset, &expected, 1);
    let second = post_step_values(preset, &expected, 2);
    cache.commit_ode_step(step, &[first, second]).unwrap();
    expected = post_step_ids(preset, &expected, 2);
    cache.advance_offset();

    let snapshot_cache = cache.clone();
    let step = cache.begin_step();
    let revision_before = cache.revision();
    let baseline = post_step_values(preset, &expected, 3);

    let mut wrong_length = baseline.clone();
    wrong_length.frames[0] += 1;
    wrong_length.k[0].extend(std::iter::repeat_n(0.0, UNIT));
    wrong_length.v[0].extend(std::iter::repeat_n(0.0, UNIT));
    assert_eq!(
        cache.commit_final_post_step(step, &wrong_length),
        Err(CacheError::FreshLength)
    );
    assert_eq!(cache.offset(), snapshot_cache.offset());
    assert_eq!(cache.revision(), revision_before);
    for layer in 0..KV_DEPTH {
        assert_eq!(
            cache.layer(layer).frames(),
            snapshot_cache.layer(layer).frames()
        );
        assert_eq!(cache.layer(layer).k(), snapshot_cache.layer(layer).k());
    }

    let step = cache.begin_step();
    let mut mismatch = baseline.clone();
    mismatch.k[0][0] = 123456.0;
    assert_eq!(
        cache.commit_final_post_step(step, &mismatch),
        Err(CacheError::TransportMismatch)
    );
    assert_eq!(cache.offset(), snapshot_cache.offset());
    for layer in 0..KV_DEPTH {
        assert_eq!(
            cache.layer(layer).frames(),
            snapshot_cache.layer(layer).frames()
        );
        assert_eq!(cache.layer(layer).k(), snapshot_cache.layer(layer).k());
    }

    let step = cache.begin_step();
    let mut non_finite = baseline.clone();
    non_finite.v[1][0] = f32::NAN;
    assert_eq!(
        cache.commit_final_post_step(step, &non_finite),
        Err(CacheError::NonFinite)
    );
    assert_eq!(cache.offset(), snapshot_cache.offset());
    assert_eq!(cache.layer(0).k(), snapshot_cache.layer(0).k());

    // The untouched snapshot stack can still be committed through the fresh path.
    let mut fresh_cache = KvCache::new(preset);
    let step = fresh_cache.begin_step();
    fresh_cache
        .commit_final_eval(step, &fresh_values(preset, 7))
        .unwrap();
    assert_eq!(fresh_cache.layer(0).frames(), 4);

    // A post-step tensor larger than the preset cap is rejected.
    let mut oversized = baseline.clone();
    for layer in 0..KV_DEPTH {
        let frames = caps(preset)[layer] + 1;
        oversized.frames[layer] = frames;
        oversized.k[layer] = vec![0.0; UNIT * frames];
        oversized.v[layer] = vec![0.0; UNIT * frames];
    }
    let step = cache.begin_step();
    assert_eq!(
        cache.commit_final_post_step(step, &oversized),
        Err(CacheError::FreshLength)
    );
    assert_eq!(cache.offset(), snapshot_cache.offset());
    for layer in 0..KV_DEPTH {
        assert_eq!(
            cache.layer(layer).frames(),
            snapshot_cache.layer(layer).frames()
        );
        assert_eq!(cache.layer(layer).k(), snapshot_cache.layer(layer).k());
    }
}

#[test]
fn post_step_layer_count_and_divisibility_are_validated() {
    let three = vec![vec![0.0f32; UNIT]; 3];
    assert_eq!(
        PostStepKv::from_layers(three.clone(), three),
        Err(CacheError::LayerCount)
    );
    let four = vec![vec![0.0f32; UNIT]; 4];
    assert_eq!(
        PostStepKv::from_layers(four.clone(), vec![vec![0.0f32; UNIT]; 5]),
        Err(CacheError::LayerCount)
    );
    let mut ragged = four.clone();
    ragged[2].push(0.0);
    assert_eq!(
        PostStepKv::from_layers(ragged, four.clone()),
        Err(CacheError::FreshSize)
    );
    let mut wrong_v = four.clone();
    wrong_v[3].pop();
    assert_eq!(
        PostStepKv::from_layers(four, wrong_v),
        Err(CacheError::FreshSize)
    );
}

#[test]
fn post_step_reset_boundary_keeps_cache_and_offset_synchronized() {
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let mut cache = KvCache::new(preset);
        let mut expected: [Vec<FrameId>; KV_DEPTH] = std::array::from_fn(|_| Vec::new());
        let chunk = preset.chunk_size() as i64;

        // One committed window, then walk the offset to 3996 like the
        // state-machine reset test.
        let step = cache.begin_step();
        let post = post_step_values(preset, &expected, 1);
        expected = post_step_ids(preset, &expected, 1);
        cache.commit_ode_step(step, &[post.clone(), post]).unwrap();
        cache.advance_offset();
        while cache.offset() < 3996 {
            cache.advance_offset();
        }
        assert_eq!(cache.offset(), 3996);

        let pre_reset_frames = [0, 1, 2, 3].map(|l| cache.layer(l).frames());
        let step = cache.begin_step();
        assert_eq!(step.snapshot().offset(), 3996);
        let post = post_step_values(preset, &expected, 2);
        expected = post_step_ids(preset, &expected, 2);
        cache.commit_ode_step(step, &[post.clone(), post]).unwrap();
        cache.advance_offset();
        assert_eq!(cache.offset(), 3996 + chunk);
        assert_eq!(
            cache.layer(0).frames(),
            pre_reset_frames[0] + preset.chunk_size()
        );
        assert_eq!(cache.layer(2).frames(), caps(preset)[2]);

        // Next begin_step resets K/V and offset together before snapshotting.
        let step = cache.begin_step();
        assert_eq!(step.snapshot().offset(), 0);
        for layer in 0..KV_DEPTH {
            assert_eq!(step.snapshot().frames(layer), 0);
            assert!(step.snapshot().layer(layer).k().is_empty());
        }
        let cold_expected: [Vec<FrameId>; KV_DEPTH] = std::array::from_fn(|_| Vec::new());
        let post = post_step_values(preset, &cold_expected, 3);
        let next = post_step_ids(preset, &cold_expected, 3);
        cache.commit_ode_step(step, &[post.clone(), post]).unwrap();
        assert_post_cache_matches(&cache, &next);
        assert_eq!(cache.offset(), 0);
    }
}

#[test]
fn both_evals_read_the_same_immutable_snapshot() {
    let preset = DitPreset::Ms40;
    let mut cache = run_windows(preset, 1);
    let step = cache.begin_step();
    let first_eval_view = step.snapshot().clone();
    let second_eval_view = step.snapshot().clone();

    assert_eq!(first_eval_view, second_eval_view);
    assert_eq!(first_eval_view.frames(0), 4);
    assert_eq!(first_eval_view.offset(), 4);

    let before_commit = first_eval_view.clone();
    cache
        .commit_final_eval(step, &fresh_values(preset, 2))
        .unwrap();
    assert_eq!(first_eval_view, before_commit);
    assert_eq!(second_eval_view, before_commit);
}

#[test]
fn only_the_final_eval_is_committed() {
    let preset = DitPreset::Ms40;
    let mut cache = run_windows(preset, 1);
    let offset = cache.offset();
    let pre = cache.begin_step();
    let pre_snapshot = pre.snapshot().clone();

    // A second cache commits the first evaluation's output.
    let mut first_only = cache.clone();
    let first_step = first_only.begin_step();
    first_only
        .commit_final_eval(first_step, &fresh_values(preset, 2))
        .unwrap();

    // The real cache commits only the second evaluation's output.
    cache
        .commit_final_eval(pre, &fresh_values(preset, 3))
        .unwrap();

    assert_eq!(pre_snapshot.frames(0), 4);
    assert_eq!(pre_snapshot.offset(), offset);
    assert_eq!(cache.offset(), offset);
    assert_eq!(cache.layer(0).frames(), 8);
    assert_eq!(first_only.layer(0).frames(), 8);

    // Newest frame is fresh frame 3 of the committed evaluation.
    assert_eq!(
        cache.layer(0).k_frame(0, 7)[0].to_bits(),
        value(3, 0, 0, 3, 0).to_bits()
    );
    assert_eq!(
        first_only.layer(0).k_frame(0, 7)[0].to_bits(),
        value(2, 0, 0, 3, 0).to_bits()
    );
    assert_ne!(cache.layer(0).k(), first_only.layer(0).k());
}
