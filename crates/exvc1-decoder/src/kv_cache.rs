//! DiT per-layer KV cache state machine (M5 gate B3).
//!
//! The contract implemented here is measured, not assumed:
//! `scripts/reference/instrument_streaming_dit_kv_b.py` hooks the pinned upstream
//! streaming runtime and records every cache transition for both presets. The
//! oracle reports `cache_max_abs = 0.0` over 52 windows (104 evals) at 40 ms and
//! 16 windows (32 evals) at 120 ms. The `416` and `128` figures in the manifests
//! are `mask_call_count` values (windows x 2 evals x 4 layers), not cache
//! transitions.
//!
//! The committed `reports/streaming_v1/` fixtures contain no per-layer cache
//! tensor, so the oracle's cache evidence is the in-forward trajectory plus the
//! recorded manifests, not a stored reference cache. `tests/kv_cache.rs` checks
//! the state machine against that contract with synthetic, distinguishable K/V.
//!
//! Three properties the oracle established and this module preserves:
//!
//! 1. Caps are per-layer. With `t_p = [2, 2, 1, 1]`, `cap[L] = (t_p[L] + 1) *
//!    chunk_size`, giving `[12, 12, 8, 8]` at 40 ms and `[36, 36, 24, 24]` at
//!    120 ms. Layers 2/3 saturate before layers 0/1, so the same tensor index
//!    carries a different absolute position depending on the layer.
//! 2. The cache holds *unrotated* K/V. Upstream applies RoPE after concatenation
//!    (`runtime/src/modules.py:308-318`), so a cached frame transports
//!    byte-for-byte with no re-rotation.
//! 3. Trim and slide are separate steps, in that order:
//!    `concat(cached, fresh)[:, :, :-block_size, :][:, :, -cap:, :]`.
//!    Collapsing them into one index expression is wrong.
//!
//! Reset timing has one owner: [`KvCache::begin_step`] checks
//! [`RESET_THRESHOLD`] and clears K/V plus the RoPE offset *before* the step can
//! read the cache. [`KvCache::advance_offset`] only advances after a completed
//! window and never resets. This mirrors `runtime/run_rt.py:259-283`: check,
//! reset, snapshot, run, commit the final eval, advance.
//!
//! B3-A ordering: `begin_step() -> StepState`, both ODE evals read
//! `StepState::snapshot()`, and `commit_ode_step(step, &[eval1, eval2])` consumes
//! the step and stores the **second** result (`commit_final_eval` is the
//! single-result primitive beneath it).
//!
//! Freshness is carried by a monotonic revision, not by comparing buffers.
//! `begin_step`, `reset`, `advance_offset`, and a successful commit all advance
//! it, so a snapshot taken before any of them is rejected even when the layer
//! contents are byte-identical -- which is exactly the case a no-op reset
//! produces. Every accepted step also has its offset checked against the live
//! offset.

use crate::DitPreset;

pub const KV_DEPTH: usize = 4;
pub const KV_HEADS: usize = 2;
pub const KV_DIM_HEAD: usize = 64;

/// Per-layer past-frame counts, identical across both presets.
pub const T_P: [usize; KV_DEPTH] = [2, 2, 1, 1];

/// Upstream stream-length boundary at which K/V state and the RoPE offset reset
/// together (`runtime/run_rt.py`).
pub const RESET_THRESHOLD: i64 = 4000;

/// One layer's cached K/V, laid out `[heads, frames, dim_head]` in C order.
///
/// `frames` is the live length; `k` and `v` always hold exactly
/// `KV_HEADS * frames * KV_DIM_HEAD` floats. The length changes every window
/// during warm-up, so the buffers are reallocated rather than carrying a
/// static capacity -- the upstream cache is a plain tensor concatenation, and
/// matching that exactly is the point.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
    frames: usize,
}

impl LayerCache {
    // const: Vec::new() is itself a const fn, so cold state is constructible in
    // a const context, which the four-element array in KvCache::new/reset needs.
    const fn empty() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            frames: 0,
        }
    }

    /// Cached frame count for this layer.
    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn k(&self) -> &[f32] {
        &self.k
    }

    pub fn v(&self) -> &[f32] {
        &self.v
    }

    /// K of frame `i` on head `h`, as `dim_head` floats. Panics past `frames`.
    pub fn k_frame(&self, h: usize, i: usize) -> &[f32] {
        let start = (h * self.frames + i) * KV_DIM_HEAD;
        &self.k[start..start + KV_DIM_HEAD]
    }

    /// V of frame `i` on head `h`, as `dim_head` floats. Panics past `frames`.
    pub fn v_frame(&self, h: usize, i: usize) -> &[f32] {
        let start = (h * self.frames + i) * KV_DIM_HEAD;
        &self.v[start..start + KV_DIM_HEAD]
    }
}

/// Fresh K/V produced by one ODE evaluation, all four layers.
///
/// A caller obtains these from a cache-aware graph (gate B2). `DitSession` runs
/// the no-cache export and returns only `velocity`, so it cannot fill this in.
#[derive(Debug, Clone, PartialEq)]
pub struct FreshKv {
    pub k: [Vec<f32>; KV_DEPTH],
    pub v: [Vec<f32>; KV_DEPTH],
    /// Frame count per tensor; upstream is uniform, so one value for all layers.
    pub frames: usize,
}

impl FreshKv {
    /// Placeholder with empty tensors. `commit_final_eval` validates shape, so
    /// callers normally use [`FreshKv::from_layers`] with the graph outputs.
    pub fn new(frames: usize) -> Self {
        Self {
            k: Default::default(),
            v: Default::default(),
            frames,
        }
    }

    /// Build from four K tensors and four V tensors, validating layer count,
    /// uniform length, and `[heads, frames, dim_head]` divisibility.
    ///
    /// This is the checked constructor for graph output: an invalid layer count
    /// cannot be represented by the fixed array fields, so it must be rejected
    /// here rather than silently truncated.
    pub fn from_layers(k: Vec<Vec<f32>>, v: Vec<Vec<f32>>) -> Result<Self, CacheError> {
        if k.len() != KV_DEPTH || v.len() != KV_DEPTH {
            return Err(CacheError::LayerCount);
        }
        let unit = KV_HEADS * KV_DIM_HEAD;
        let first = k[0].len();
        if first % unit != 0 {
            return Err(CacheError::FreshSize);
        }
        if k.iter().chain(v.iter()).any(|tensor| tensor.len() != first) {
            return Err(CacheError::FreshSize);
        }
        let frames = first / unit;
        let k: [Vec<f32>; KV_DEPTH] = k.try_into().map_err(|_| CacheError::LayerCount)?;
        let v: [Vec<f32>; KV_DEPTH] = v.try_into().map_err(|_| CacheError::LayerCount)?;
        Ok(Self { k, v, frames })
    }
}

/// Complete post-step K/V cache returned by a cache-aware graph (Option B).
///
/// Unlike [`FreshKv`], these tensors already contain the concatenated,
/// future-trimmed, and per-layer capped history produced by the ONNX graph.
/// Layers can have different lengths once the per-layer caps saturate, so the
/// frame count is per layer. Rust stores these tensors without trimming,
/// capping, or rotating them again.
#[derive(Debug, Clone, PartialEq)]
pub struct PostStepKv {
    pub k: [Vec<f32>; KV_DEPTH],
    pub v: [Vec<f32>; KV_DEPTH],
    pub frames: [usize; KV_DEPTH],
}

impl PostStepKv {
    /// Build from the graph's four K and four V outputs, validating layer
    /// count and `[heads, frames, dim_head]` divisibility per layer.
    pub fn from_layers(k: Vec<Vec<f32>>, v: Vec<Vec<f32>>) -> Result<Self, CacheError> {
        if k.len() != KV_DEPTH || v.len() != KV_DEPTH {
            return Err(CacheError::LayerCount);
        }
        let unit = KV_HEADS * KV_DIM_HEAD;
        let mut frames = [0usize; KV_DEPTH];
        for layer in 0..KV_DEPTH {
            if k[layer].len() % unit != 0 || v[layer].len() != k[layer].len() {
                return Err(CacheError::FreshSize);
            }
            frames[layer] = k[layer].len() / unit;
        }
        let k: [Vec<f32>; KV_DEPTH] = k.try_into().map_err(|_| CacheError::LayerCount)?;
        let v: [Vec<f32>; KV_DEPTH] = v.try_into().map_err(|_| CacheError::LayerCount)?;
        Ok(Self { k, v, frames })
    }
}

/// An immutable pre-step view of the cache, including the offset and the
/// revision that were current when the step began.
///
/// Both ODE stages read the *same* snapshot. Holding the offset here rather than
/// reading `KvCache::offset()` later means an evaluation cannot accidentally see
/// a position that belongs to the next window. There are no mutators and the
/// fields are private, so a snapshot cannot be changed between evaluations.
///
/// `revision` is what makes staleness decidable. Content equality alone cannot
/// distinguish a snapshot taken before a no-op `reset` from the current state,
/// because resetting an already-empty cache leaves the layer buffers identical.
#[derive(Debug, Clone, PartialEq)]
pub struct KvSnapshot {
    preset: DitPreset,
    layers: [LayerCache; KV_DEPTH],
    offset: i64,
    revision: u64,
}

impl KvSnapshot {
    pub const fn preset(&self) -> DitPreset {
        self.preset
    }

    /// RoPE offset the step began at.
    pub const fn offset(&self) -> i64 {
        self.offset
    }

    /// Cache revision this snapshot was taken at. A commit whose snapshot does
    /// not carry the cache's current revision is stale.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    pub const fn layers(&self) -> &[LayerCache; KV_DEPTH] {
        &self.layers
    }

    pub const fn layer(&self, l: usize) -> &LayerCache {
        &self.layers[l]
    }

    pub fn frames(&self, l: usize) -> usize {
        self.layers[l].frames()
    }

    /// Number of keys the attention sees this step for layer `l`:
    /// cached frames plus the fresh condition frames.
    pub fn key_len(&self, l: usize) -> usize {
        self.frames(l) + self.preset.cond_frames()
    }

    /// Absolute RoPE position of concatenated key `i` in layer `l`, or `None`
    /// when the index is out of range or the position would be negative.
    ///
    /// Upstream builds a frequency table of length `offset + cond_frames` and
    /// applies its **tail** to the concatenated key
    /// (`runtime/src/dit.py:327`, `runtime/src/modules.py:317-318`), so a cached
    /// key at concat index `i` sits at `offset - cached_frames + i`.
    ///
    /// A negative position means the snapshot is self-inconsistent: the offset is
    /// smaller than the cached frame count, which would place a cached key before
    /// the sequence start. `begin_step` cannot produce such a snapshot, so this
    /// only fires on a corrupted or hand-built state.
    pub fn checked_key_position(&self, l: usize, i: usize) -> Option<i64> {
        if l >= KV_DEPTH || i >= self.key_len(l) {
            return None;
        }
        let position = self.offset - self.frames(l) as i64 + i as i64;
        if position < 0 {
            None
        } else {
            Some(position)
        }
    }

    /// Absolute RoPE position of concatenated key `i` in layer `l`.
    ///
    /// Panics when [`KvSnapshot::checked_key_position`] is `None`; a negative
    /// position is a state-machine bug, not a value to hand to RoPE.
    pub fn key_position(&self, l: usize, i: usize) -> i64 {
        self.checked_key_position(l, i).unwrap_or_else(|| {
            panic!(
                "key index {i} in layer {l} has no valid absolute position \
                 (key_len {}, cached frames {}, offset {})",
                self.key_len(l),
                self.frames(l),
                self.offset
            )
        })
    }

    /// Oldest absolute key position for layer `l`.
    pub fn first_key_position(&self, l: usize) -> i64 {
        self.key_position(l, 0)
    }

    /// Newest absolute key position for layer `l`.
    pub fn last_key_position(&self, l: usize) -> i64 {
        self.key_position(l, self.key_len(l) - 1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheError {
    /// Fresh K/V was not supplied as exactly [`KV_DEPTH`] layers.
    LayerCount,
    /// Fresh K/V length does not match the preset's `cond_frames`.
    FreshLength,
    /// A fresh tensor has the wrong element count for `[heads, frames, dim_head]`.
    FreshSize,
    /// A fresh tensor contains NaN or infinity.
    NonFinite,
    /// The step snapshot belongs to a different preset.
    PresetMismatch,
    /// The snapshot is not the cache's current pre-step state (a reset or a
    /// commit happened after it was taken).
    StaleSnapshot,
    /// A post-step graph cache did not preserve the retained suffix of the
    /// pre-step snapshot bitwise.
    TransportMismatch,
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LayerCount => write!(f, "fresh K/V must contain exactly {KV_DEPTH} layers"),
            Self::FreshLength => write!(f, "fresh K/V frame count != preset cond_frames"),
            Self::FreshSize => write!(f, "fresh K/V element count != heads * frames * dim_head"),
            Self::NonFinite => write!(f, "fresh K/V contains NaN or infinity"),
            Self::PresetMismatch => write!(f, "step snapshot preset != cache preset"),
            Self::StaleSnapshot => write!(f, "step snapshot is not the current pre-step state"),
            Self::TransportMismatch => {
                write!(
                    f,
                    "post-step cache did not preserve the snapshot suffix bitwise"
                )
            }
        }
    }
}

impl std::error::Error for CacheError {}

/// Per-layer maximum cached frames, `cap[L] = (t_p[L] + 1) * chunk_size`.
pub const fn caps(preset: DitPreset) -> [usize; KV_DEPTH] {
    let chunk = preset.chunk_size();
    [
        (T_P[0] + 1) * chunk,
        (T_P[1] + 1) * chunk,
        (T_P[2] + 1) * chunk,
        (T_P[3] + 1) * chunk,
    ]
}

/// Streaming DiT KV state: four independent layer caches plus the RoPE offset.
///
/// The offset lives here because upstream resets K/V state and the offset
/// together at [`RESET_THRESHOLD`]; keeping them in one struct makes that
/// coupling explicit and prevents a cache reset from silently leaving a stale
/// position behind (or vice versa).
///
/// `revision` is a monotonic generation counter. Every mutation that can change
/// what a step sees -- starting a step, resetting, advancing the offset, or
/// committing -- advances it, so a [`StepState`] taken earlier is rejected as
/// stale even when the buffer contents happen to be identical.
#[derive(Debug, Clone, PartialEq)]
pub struct KvCache {
    preset: DitPreset,
    layers: [LayerCache; KV_DEPTH],
    offset: i64,
    revision: u64,
}

/// One step's immutable pre-step snapshot.
///
/// Only [`KvCache::begin_step`] constructs this, and
/// [`KvCache::commit_final_eval`] consumes it. A snapshot is valid only for the
/// revision it was taken at: a later `begin_step`, `reset`, `advance_offset`, or
/// successful commit invalidates it, and the stale step is rejected instead of
/// silently mixing two windows.
#[must_use = "a step must be committed or dropped deliberately; an unused step means the window was skipped"]
#[derive(Debug)]
pub struct StepState {
    snapshot: KvSnapshot,
}

impl StepState {
    /// The snapshot both ODE evaluations must read.
    pub fn snapshot(&self) -> &KvSnapshot {
        &self.snapshot
    }
}

impl KvCache {
    /// Cold state: every layer empty, offset zero. The oracle records this as
    /// `first_window_empty_cache`.
    pub const fn new(preset: DitPreset) -> Self {
        Self {
            preset,
            layers: [
                LayerCache::empty(),
                LayerCache::empty(),
                LayerCache::empty(),
                LayerCache::empty(),
            ],
            offset: 0,
            revision: 0,
        }
    }

    pub const fn preset(&self) -> DitPreset {
        self.preset
    }

    pub const fn offset(&self) -> i64 {
        self.offset
    }

    /// Current generation counter. Advances on every state change that can
    /// invalidate an outstanding [`StepState`].
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Advance the generation counter.
    ///
    /// `u64` overflow needs 2^64 state transitions. At 25 windows/s (40 ms) that
    /// is about 23 billion years, so it is unreachable; panicking via
    /// `checked_add` is deliberately chosen over wrapping or saturating, because
    /// either alternative could reuse a revision and let a stale snapshot through.
    fn bump_revision(&mut self) {
        self.revision = self
            .revision
            .checked_add(1)
            .expect("KV cache revision counter overflowed; a session cannot run for 2^64 steps");
    }

    pub const fn layers(&self) -> &[LayerCache; KV_DEPTH] {
        &self.layers
    }

    pub const fn layer(&self, l: usize) -> &LayerCache {
        &self.layers[l]
    }

    /// Begin a streaming step and take its pre-step snapshot.
    ///
    /// This is the **only** place the reset threshold is checked. It runs before
    /// anything can read the cache, matching upstream `run_rt.py:259-263`:
    ///
    /// 1. if `offset >= 4000`, clear K/V and zero the offset;
    /// 2. freeze the resulting state for both ODE evaluations.
    ///
    /// A window that ends at 4000 therefore runs normally; the *next* window
    /// resets before it reads the old cache.
    ///
    /// Every call advances the revision, so an earlier step can never be
    /// committed against this one.
    pub fn begin_step(&mut self) -> StepState {
        if self.offset >= RESET_THRESHOLD {
            self.reset();
        }
        self.bump_revision();
        StepState {
            snapshot: KvSnapshot {
                preset: self.preset,
                layers: self.layers.clone(),
                offset: self.offset,
                revision: self.revision,
            },
        }
    }

    /// Advance the RoPE offset after a completed window.
    ///
    /// This never resets the cache. Reset timing belongs to
    /// [`KvCache::begin_step`], so a window that ends at 4000 keeps its cache
    /// until the next step begins. The revision advances because the offset a
    /// step saw is no longer current.
    pub fn advance_offset(&mut self) {
        self.offset += self.preset.chunk_size() as i64;
        self.bump_revision();
    }

    /// Hard reset: drop all K/V state and zero the offset together.
    ///
    /// Streaming callers should normally use [`KvCache::begin_step`], which
    /// applies this at the correct moment. This method remains public for an
    /// explicit session reset.
    ///
    /// The revision advances even when the cache is already empty at offset
    /// zero. Content equality is not a freshness signal: a no-op reset must
    /// still invalidate every outstanding [`StepState`].
    pub fn reset(&mut self) {
        self.layers = [
            LayerCache::empty(),
            LayerCache::empty(),
            LayerCache::empty(),
            LayerCache::empty(),
        ];
        self.offset = 0;
        self.bump_revision();
    }

    /// Commit the **final** ODE evaluation's fresh K/V.
    ///
    /// `step` is the state returned by [`KvCache::begin_step`]. The commit is
    /// applied against `step`'s snapshot, not against `self.layers`, so a stale
    /// snapshot cannot mix two windows. The step is consumed, which prevents a
    /// second commit from the same evaluation.
    ///
    /// A step is accepted only when its revision, offset, and layer contents all
    /// match the cache's current pre-step state. The revision check is what
    /// rejects a step taken before a reset that happened to leave identical
    /// contents, or before an `advance_offset`.
    ///
    /// [`KvCache::commit_ode_step`] is the intended entry point for the two-eval
    /// ODE loop; this primitive exists for single-evaluation callers and tests.
    ///
    /// Implements the measured transition as two separate steps:
    /// `concat(cached, fresh)[:, :, :-block_size, :][:, :, -cap:, :]`.
    fn validate_step(&self, step: &StepState) -> Result<(), CacheError> {
        if step.snapshot.preset != self.preset {
            return Err(CacheError::PresetMismatch);
        }
        if step.snapshot.revision != self.revision || step.snapshot.offset != self.offset {
            return Err(CacheError::StaleSnapshot);
        }
        if step.snapshot.layers != self.layers {
            return Err(CacheError::StaleSnapshot);
        }
        Ok(())
    }

    pub fn commit_final_eval(
        &mut self,
        step: StepState,
        fresh: &FreshKv,
    ) -> Result<(), CacheError> {
        self.validate_step(&step)?;
        if fresh.frames != self.preset.cond_frames() {
            return Err(CacheError::FreshLength);
        }
        let want = KV_HEADS * fresh.frames * KV_DIM_HEAD;
        if fresh
            .k
            .iter()
            .chain(&fresh.v)
            .any(|tensor| tensor.len() != want)
        {
            return Err(CacheError::FreshSize);
        }
        if fresh
            .k
            .iter()
            .chain(&fresh.v)
            .any(|tensor| tensor.iter().any(|value| !value.is_finite()))
        {
            return Err(CacheError::NonFinite);
        }
        let block = self.preset.block_size();
        debug_assert!(fresh.frames >= block);
        let caps = caps(self.preset);
        self.layers = std::array::from_fn(|l| {
            next_layer(
                &step.snapshot.layers[l],
                &fresh.k[l],
                &fresh.v[l],
                fresh.frames,
                block,
                caps[l],
            )
        });
        // The stored state changed, so every outstanding snapshot is now stale.
        self.bump_revision();
        Ok(())
    }

    /// Commit the **final** ODE evaluation's complete post-step graph cache.
    ///
    /// This is the Option B path: the graph already performed cache
    /// concatenation, future trimming, per-layer capping, masking, and RoPE.
    /// Rust validates the returned tensors and stores them directly -- it does
    /// **not** call [`next_layer`] or otherwise trim/re-cap them a second time.
    ///
    /// Validation rejects a stale snapshot, a preset mismatch, a per-layer
    /// length that differs from the graph's expected post-step length or
    /// exceeds the preset cap, malformed/non-finite tensors, and any post-step
    /// cache whose retained snapshot suffix does not match bitwise.
    pub fn commit_final_post_step(
        &mut self,
        step: StepState,
        post: &PostStepKv,
    ) -> Result<(), CacheError> {
        self.validate_step(&step)?;
        let cond = self.preset.cond_frames();
        let block = self.preset.block_size();
        let caps = caps(self.preset);
        let unit = KV_HEADS * KV_DIM_HEAD;

        let mut layers = Vec::with_capacity(KV_DEPTH);
        for (layer, &cap) in caps.iter().enumerate() {
            let cached_frames = step.snapshot.layers[layer].frames();
            let trimmed = cached_frames + cond - block;
            let expected_frames = trimmed.min(cap);
            let frames = post.frames[layer];
            if frames != expected_frames || frames > cap {
                return Err(CacheError::FreshLength);
            }
            let want = unit * frames;
            if post.k[layer].len() != want || post.v[layer].len() != want {
                return Err(CacheError::FreshSize);
            }
            if post.k[layer]
                .iter()
                .chain(&post.v[layer])
                .any(|value| !value.is_finite())
            {
                return Err(CacheError::NonFinite);
            }

            // Retained prefix invariant: R = min(L, max(0, O - (cond - block))).
            let retained = cached_frames.min(frames.saturating_sub(cond - block));
            let snapshot = &step.snapshot.layers[layer];
            for head in 0..KV_HEADS {
                let out_start = head * frames * KV_DIM_HEAD;
                let out_end = out_start + retained * KV_DIM_HEAD;
                let snap_start = (head * cached_frames + cached_frames - retained) * KV_DIM_HEAD;
                let snap_end = (head * cached_frames + cached_frames) * KV_DIM_HEAD;
                if post.k[layer][out_start..out_end] != snapshot.k()[snap_start..snap_end]
                    || post.v[layer][out_start..out_end] != snapshot.v()[snap_start..snap_end]
                {
                    return Err(CacheError::TransportMismatch);
                }
            }

            layers.push(LayerCache {
                k: post.k[layer].clone(),
                v: post.v[layer].clone(),
                frames,
            });
        }

        self.layers = layers.try_into().map_err(|_| CacheError::LayerCount)?;
        self.bump_revision();
        Ok(())
    }

    /// Commit a completed two-evaluation ODE window.
    ///
    /// Upstream runs exactly two evaluations per window (`run_rt.py:249`) and
    /// persists only the second one's K/V (`run_rt.py:280-281`). Taking the pair
    /// makes that selection structural: the caller supplies both results and
    /// cannot choose which one is stored.
    ///
    /// The intended B3-B call sequence is:
    ///
    /// ```text
    /// let step = cache.begin_step();          // one snapshot for both evals
    /// let eval1 = graph(step.snapshot(), x0);  // ignored for persistence
    /// let eval2 = graph(step.snapshot(), x1);  // same snapshot
    /// cache.commit_ode_step(step, &[eval1, eval2])?;
    /// cache.advance_offset();
    /// ```
    ///
    /// The graph owns trimming, capping, masking, and RoPE (B2 Option B) and
    /// returns [`PostStepKv`]; fresh-K/V callers use [`FreshKv`]. This cache owns
    /// snapshotting, evaluation selection, reset/offset progression, and
    /// validated storage.
    pub fn commit_ode_step<E: OdeKvEvaluation>(
        &mut self,
        step: StepState,
        evals: &[E; 2],
    ) -> Result<(), CacheError> {
        evals[1].commit_to(self, step)
    }
}

/// One ODE evaluation's K/V output that can be committed to [`KvCache`].
///
/// Implemented for raw fresh K/V ([`FreshKv`], which the state machine trims
/// and caps) and for complete graph post-step caches ([`PostStepKv`], which the
/// graph already trimmed and capped).
pub trait OdeKvEvaluation {
    fn commit_to(&self, cache: &mut KvCache, step: StepState) -> Result<(), CacheError>;
}

impl OdeKvEvaluation for FreshKv {
    fn commit_to(&self, cache: &mut KvCache, step: StepState) -> Result<(), CacheError> {
        cache.commit_final_eval(step, self)
    }
}

impl OdeKvEvaluation for PostStepKv {
    fn commit_to(&self, cache: &mut KvCache, step: StepState) -> Result<(), CacheError> {
        cache.commit_final_post_step(step, self)
    }
}

/// Apply future trim then the history cap for one layer.
///
/// `trimmed = cached + fresh - block` drops the future block. If that still
/// exceeds `cap`, the oldest `trimmed - cap` frames are dropped. Doing these in
/// the other order is not equivalent: sliding first can discard the wrong
/// frames and produce the wrong length.
fn next_layer(
    cached: &LayerCache,
    fresh_k: &[f32],
    fresh_v: &[f32],
    fresh_frames: usize,
    block: usize,
    cap: usize,
) -> LayerCache {
    let cached_frames = cached.frames;
    let trimmed = cached_frames + fresh_frames - block;
    let out_frames = trimmed.min(cap);
    let drop = trimmed - out_frames;

    let mut k = Vec::with_capacity(KV_HEADS * out_frames * KV_DIM_HEAD);
    let mut v = Vec::with_capacity(KV_HEADS * out_frames * KV_DIM_HEAD);
    for h in 0..KV_HEADS {
        for j in 0..out_frames {
            // `j` indexes the concatenated, trimmed sequence. Frames below
            // `cached_frames` come from the snapshot; the rest are fresh.
            let si = j + drop;
            let (kf, vf) = if si < cached_frames {
                let at = (h * cached_frames + si) * KV_DIM_HEAD;
                (
                    &cached.k[at..at + KV_DIM_HEAD],
                    &cached.v[at..at + KV_DIM_HEAD],
                )
            } else {
                let at = (h * fresh_frames + (si - cached_frames)) * KV_DIM_HEAD;
                (
                    &fresh_k[at..at + KV_DIM_HEAD],
                    &fresh_v[at..at + KV_DIM_HEAD],
                )
            };
            k.extend_from_slice(kf);
            v.extend_from_slice(vf);
        }
    }

    LayerCache {
        k,
        v,
        frames: out_frames,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a snapshot with an explicit offset and cached-frame count.
    ///
    /// Only `frames` is materialised: position arithmetic reads frame counts, and
    /// these snapshots are never used to fetch `key_frame` values.
    fn snapshot_with(offset: i64, frames: usize) -> KvSnapshot {
        let layers: [LayerCache; KV_DEPTH] = std::array::from_fn(|_| LayerCache {
            k: Vec::new(),
            v: Vec::new(),
            frames,
        });
        KvSnapshot {
            preset: DitPreset::Ms40,
            layers,
            offset,
            revision: 1,
        }
    }

    #[test]
    fn checked_key_position_rejects_negative_positions() {
        let snapshot = snapshot_with(4, 8);
        assert_eq!(snapshot.key_len(0), 16); // 8 cached + 8 condition frames

        // offset 4 < 8 cached frames: the first four cached keys are negative.
        assert_eq!(snapshot.checked_key_position(0, 0), None);
        assert_eq!(snapshot.checked_key_position(0, 3), None);
        assert_eq!(snapshot.checked_key_position(0, 4), Some(0));
        assert_eq!(snapshot.checked_key_position(0, 5), Some(1));
        assert_eq!(snapshot.checked_key_position(0, 15), Some(11));

        // Out-of-range indices and layers are rejected, not clamped.
        assert_eq!(snapshot.checked_key_position(0, 16), None);
        assert_eq!(snapshot.checked_key_position(KV_DEPTH, 0), None);
    }

    #[test]
    fn positions_are_non_negative_when_offset_covers_the_cache() {
        let snapshot = snapshot_with(8, 8);
        assert_eq!(snapshot.key_len(0), 16);
        assert_eq!(snapshot.first_key_position(0), 0);
        assert_eq!(snapshot.last_key_position(0), 15);
        assert!(snapshot.checked_key_position(0, 15).is_some());
        assert_eq!(snapshot.checked_key_position(0, 16), None);
    }

    #[test]
    #[should_panic(expected = "has no valid absolute position")]
    fn key_position_panics_instead_of_returning_a_negative_value() {
        let snapshot = snapshot_with(2, 8);
        let _ = snapshot.key_position(0, 0);
    }
}
