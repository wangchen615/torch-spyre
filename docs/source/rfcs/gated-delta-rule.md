# Design: gated delta rule in `spyre::linear_attention` (Phase 2)

| Field | Value |
|---|---|
| Status | Draft design spec (for an RFC in `torch-spyre/rfcs` once agreed) |
| Authors | Chen Wang ([@wangchen615](https://github.com/wangchen615)) |
| Created | 2026-12-02 |
| Builds on | #5765 `spyre::linear_attention` (Phase 1 scope: plain, ungated, equal heads) |
| Consumer | spyre-inference Qwen3.5 GDN layer (`docs/architecture/rfcs/gdn-layer-spyre-inference.md` on `wangchen615/spyre-inference@feat/spyre-gdn-kernel`) |
| Phase | **2 of 2.** Phase 1 prototypes the kernel in spyre-inference as plain torch on `for_each_tile`. Phase 2 moves it here, as a custom op with a decomposition and a CPU reference. |

## 1. Motivation

Qwen3.5 (and the vLLM-SR d3/vela3 decision models built on it) put Gated DeltaNet (GDN) in 3 of
every 4 layers. `spyre::linear_attention` already provides the hard part: a chunked recurrence
lowered through `for_each_tile` with the state carried between chunks. Its own docstring lists what
GDN needs and it lacks: gating/decay, the delta-rule update, and grouped key/value heads.

Owning the kernel here instead of in spyre-inference:

- **The `for_each_tile` frontend is a prototype API.** The loop lowering it depends on lives here,
  so changes to it can be made in step with the kernel.
- **One kernel serves every linear-attention model,** not just one vLLM layer.
- **The precision work belongs here:** an fp32 carry and validation on Spyre 1.5 / BF16.
- **The CPU reference and fake op make it testable in torch-spyre's own suite,** with the same
  validator gating CPU and device.

## 2. API

A new op next to `spyre::linear_attention`. The existing op isn't widened: its semantics (no
decay, no delta, `o_t = q_t S_t` with an additive update) stay unchanged, and its validator stays
simple.

```python
@torch.library.custom_op("spyre::gated_delta_rule", mutates_args=(), device_types="spyre")
def gated_delta_rule(
    query: Tensor,               # [B, Hk, L, Dk]
    key: Tensor,                 # [B, Hk, L, Dk]
    value: Tensor,               # [B, Hv, L, Dv], Hv % Hk == 0
    g: Tensor,                   # [B, Hv, L]   log-decay, <= 0, fp32 or input dtype
    beta: Tensor,                # [B, Hv, L]   write strength in [0, 1]
    initial_state: Optional[Tensor] = None,   # [B, Hv, Dk, Dv]
    chunk_size: int = DEFAULT_CHUNK_SIZE,     # multiple of 64, <= 256
    scale: Optional[float] = None,            # default Dk ** -0.5, applied to query
    use_qk_l2norm: bool = False,              # L2-normalize q and k (eps 1e-6) inside the op
    state_dtype: Optional[torch.dtype] = None # carry dtype; None = query dtype
) -> tuple[Tensor, Tensor]:      # (output [B, Hv, L, Dv], final_state [B, Hv, Dk, Dv])
```

Semantics, per value head `h` with key head `h // (Hv / Hk)`, `S` starting from `initial_state` or
zero:

```text
S   = exp(g_t) · S
S   = S + k_t ⊗ β_t (v_t − Sᵀ k_t)
o_t = Sᵀ (scale · q_t)
```

- **Layout:** `[B, H, L, D]`, the same as `spyre::linear_attention`, so the two ops share the
  padding and slicing helpers. FLA uses `[B, L, H, D]`; callers transpose.
- **No `cu_seqlens`:** batch rows are independent sequences. Variable lengths are handled by end
  padding, which is exact for a causal recurrence (see `pad_sequence_end`). A varlen form is listed
  in §8.
- **Registrations:** `register_fake` (validates and returns shapes), a CPU kernel (the fp32
  reference), and a Spyre decomposition. An eager call on Spyre raises `Unsupported`, as the
  existing op does.

## 3. Validation (`check_gated_delta_rule`)

The validator reads only shapes, dtypes and devices, so it also works on fake tensors. It rejects
a call, giving the reason, when:

- any tensor isn't rank 4 (q/k/v/state) or rank 3 (g/beta), or any dim is ≤ 0;
- `key.shape != query.shape`;
- `value.shape[:1]`, `value.shape[2]` don't match the query's batch and length, or
  `Hv % Hk != 0`;
- `g` or `beta` aren't `[B, Hv, L]`;
- `chunk_size` isn't a multiple of 64 or is greater than `MAX_GDN_CHUNK_SIZE` (256). The `[C, C]`
  temporaries grow quadratically and the inverse needs log₂C squarings;
- the device dtype isn't in `DEVICE_DTYPES`: fp16 at first, with bf16 added only after a hardware
  check on 1p5;
- `state_dtype` isn't one of `{None, float16, float32}`, or float32 is requested before §5.3 lands;
- the devices differ.

## 4. Decomposition

### 4.1 Pre-loop (batched, outside `for_each_tile`)

The input is `L` end-padded to a multiple of `C`, then split into `N = L / C` chunks:
`[B, Hv, N, C, ·]`.

1. **GQA.** Expand q and k from `Hk` to `Hv` heads (`repeat_interleave` on dim 1). §8 covers
   indexing key heads instead of copying.
2. **Normalization.** If `use_qk_l2norm`, `q, k ← x · rsqrt(Σx² + 1e-6)` in fp32. Then
   `q ← scale · q`.
3. **Log-space cumulative decay.** `γ = cumsum(g, dim=chunk)` in fp32. This uses the existing fp32
   doubling-scan decomposition of `cumsum` (`spyre_cumsum`).
4. **Pairwise decay.** `Γ = exp(where(i ≥ j, γ_i − γ_j, −inf))`, computed in fp32 and cast. The
   `where` must come **before** `exp`: above the diagonal `γ_i − γ_j > 0` and overflows fp16. The
   triangular predicates come from the device `tril`/`triu`/`arange` path (#4647) or `_build_mask`.
5. **Delta-rule system.** `A = ((β ⊙ K) Kᵀ) ⊙ Γ ⊙ strict_lower` → `[B, Hv, N, C, C]`.
6. **Triangular inverse, matmul only.** `T = (I + A)⁻¹ = Π_{j<log₂C} (I + (−A)^{2^j})`. This is
   exact because `A` is strictly lower triangular, so `A^C = 0`. For `C = 64` it is 5 squarings
   plus 6 products of `[C×C]` matrices, batched over `B × Hv × N`. torch-spyre has no
   `linalg.solve_triangular`, and this adds none: everything is `matmul`.
7. **Per-chunk operands.**
   - `U = T(β ⊙ V)`
   - `W = T(β ⊙ K ⊙ exp(γ))`
   - `P = (QKᵀ) ⊙ Γ`
   - `Q̃ = Q ⊙ exp(γ)`
   - `K̃ = K ⊙ exp(γ_C − γ)`
   - `D = exp(γ_C)`, shaped `[B, Hv, N, 1, 1]`

### 4.2 Chunk loop (`for_each_tile`)

```python
def chunk_step(S, tiles):
    u, w, p, q_t, k_t, d = tiles               # one chunk each
    k_tT = k_t.transpose(-1, -2).contiguous()
    v_new = u - torch.matmul(w, S)
    out = torch.matmul(q_t, S) + torch.matmul(p, v_new)   # read S before it is updated
    S_next = S * d + torch.matmul(k_tT, v_new)
    return S_next, out

state, output = for_each_tile(
    chunk_step,
    (U, W, P, Q̃, K̃, D),
    dims=(2, 2, 2, 2, 2, Slice(2, 1)),   # chunk axis; D one row per step
    tile_size=1,                          # after reshaping to [B, Hv, N, C, ·]
    init=S0, out_dim=2,
)
```

- **Loop body:** four matmuls and one scaled add. That's one more matmul than
  `chunkwise_linear_attention`, plus the decay multiply.
- **Reading `S` before writing it** lets the loop lowering update the carry in place, as in the
  existing op.
- **Tiling the chunk axis.** Choose whichever lowers cleanly in the R1 probe (§7). Either tile the
  `N` axis of `[B, Hv, N, C, ·]` operands with tile size 1, or keep `[B, Hv, L, ·]` and tile `L`
  with `tile_size = C`, as the existing op does. The second form reuses the existing op's shapes
  and is preferred if `P` (`[B, Hv, N, C, C]`) can be laid out as `[B, Hv, L, C]`.
- **Single chunk (`N = 1`):** run the body once without a loop, matching the existing op.
- **`L == 1` decode:** a closed-form single step, `S = e^{g}S; S += k ⊗ β(v − Sᵀk); o = Sᵀq`. The
  contraction-1 outer product is padded to one stick (the same workaround
  `single_token_linear_attention` uses).

### 4.3 Post-loop

Slice off end padding and `.contiguous()` the output (as the existing op does). Return
`(output, state)`.

## 5. Precision

### 5.1 Where each quantity lives

| Quantity | dtype |
|---|---|
| `g`, `γ`, `exp(γ)`, the `Γ` exponent | fp32 (all ops in `SPYRE_FP32_OPS`) |
| `A`, `T`, `U`, `W`, `P`, `Q̃`, `K̃` | input dtype (fp16); matmuls accumulate in fp32 |
| Carry `S` | `state_dtype` (default input dtype) |

### 5.2 Evidence so far (CPU emulation)

These numbers come from emulating the decomposition on CPU, with fp16 inputs and the fp32 parts
of §5.1, compared against an fp64 token-by-token reference. Shapes were Qwen3.5-sized:
`Dk = Dv = 128`, gate scales 0.05–8.

| Setting | Relative output error |
|---|---|
| fp32 end to end, C ∈ {64, 128, 256} | 2.5e-7 – 3.4e-6 (squaring inverse identical to `linalg.inv`) |
| fp16, C ∈ {64, 128, 256}, L = 1024 | 5.8e-4 – 7.5e-4 |
| fp16 inputs, fp16 vs fp32 carry, L = 4096 | both ≈ 6.3e-4 – 7.5e-4 |

At these lengths the 16-bit carry isn't the dominant error. That needs confirming on hardware,
especially BF16 on 1p5, where the mantissa has 3 fewer bits than fp16.

### 5.3 fp32 carry (`state_dtype=torch.float32`)

This is the TODO already in `chunkwise_linear_attention`. Make the `for_each_tile` carry fp32
while the loop body's matmul operands stay 16-bit: `S` is cast down for the two reads and the
update is cast up for the add. The add and mul are in `SPYRE_FP32_OPS`. Needed:

- `for_each_tile` support for a carry whose dtype differs from the tiled operands (to be checked;
  the carry metadata must be stable across steps, which it is);
- a matmul whose 16-bit result feeds an fp32 add without an extra HBM round trip, which is the
  existing FP32-ephemeral path.

The same mechanism should then be offered to `spyre::linear_attention`.

## 6. Code layout

| File | Change |
|---|---|
| `torch_spyre/_inductor/linear_attention.py` | Add `check_gated_delta_rule`, `unit_lower_inverse`, `chunkwise_gated_delta_rule`, `single_token_gated_delta_rule`, `reference_gated_delta_rule` (fp32/fp64 token loop, sharing no structure with the chunked form) |
| `torch_spyre/_inductor/customops.py` | `spyre::gated_delta_rule` custom op, fake, CPU kernel |
| `torch_spyre/_inductor/decompositions.py` | `@register_spyre_decompositions([torch.ops.spyre.gated_delta_rule.default])` |
| `tests/inductor/test_gated_delta_rule.py` | §7 |
| `tests/configs/torch_spyre_tests/inductor/test_gated_delta_rule_config.yaml` | Suite registration, same labels as the linear-attention config |
| `docs/source/...` | User-facing op doc next to linear attention |

## 7. Tests

These mirror `tests/inductor/test_linear_attention.py`. CPU tests use the decomposition directly;
device tests compile under `torch.compile(backend="inductor")`.

| Test | Checks |
|---|---|
| `test_reference_matches_naive_recurrence` | The CPU reference against a literal per-token loop (oracle sanity) |
| `test_unit_lower_inverse_is_exact` | Squaring inverse vs `linalg.inv`, C ∈ {64, 128, 256}, fp32 and fp16 |
| `test_decomposition_matches_reference` | The `(C, L, Hv/Hk, gate scale)` grid, including L not a multiple of C |
| `test_initial_state_is_honoured` / `test_state_threading_matches_one_shot` | Seeded calls; split sequence equals one shot |
| `test_decode_steps_match_full_sequence` | `L = 1` steps equal the prefill |
| `test_chunk_size_does_not_change_the_result` | C invariance |
| `test_gqa_matches_repeated_heads` | `Hv/Hk ∈ {1, 2, 3}` |
| `test_zero_decay_is_plain_delta_rule` / `test_beta_zero_is_identity_state` | Boundary semantics |
| `test_decay_mask_does_not_overflow_in_fp16` | Large `γ` spans; no inf/nan |
| `test_chunk_loop_traces_to_one_scan_whatever_the_length` | Graph has one scan for N ∈ {4, 64} |
| `test_fake_op_shapes`, `test_unsupported_calls_raise` | Validator cases |
| Device: `test_device_matches_reference[...]` | On card: fp16, 1p0 and 1p5; no `FallbackWarning` |

### Hardware probes to run first

| # | Probe | If it fails |
|---|---|---|
| R1 | `for_each_tile` with 6 operands including a `Slice(…, 1)` decay table | Fold D into K̃ (pre-scale) and carry `S` pre-decayed |
| R2 | Batched `[B, Hv, N, C, C]` matmul chain for the inverse at `B·Hv·N = 1536` | Fold batch dims; split by heads |
| R3 | fp32 `cumsum` over the chunk axis on `[B, Hv, N, C]` | Shift-scan in fp32 already exists; else 16-bit triangular-matmul cumsum on rescaled g |
| R4 | `where(…, −inf)` then `exp` in fp32 | Clamp the exponent to a large negative finite value |
| R5 | Compile time for 24–48 layers × declared lengths | Larger C; fewer declared lengths |

## 8. Follow-ups (not in this spec)

- **GQA without copies:** index the key head per value-head group inside the body (a `Gather` on
  the head axis) instead of `repeat_interleave`.
- **Varlen:** `cu_seqlens`-style packed sequences via per-sequence `Gather` tiles, so callers need
  not pad to rectangles.
- **Intermediate states:** emit the state at chunk boundaries (`out=` Gather), which is what
  prefix caching of hybrid models needs.
- **Fused pre-loop:** fuse conv1d, the gates and the L2 norm with the projections in the caller's
  block graph. This is a caller concern, noted for the consumer.

## 9. Migration from Phase 1

spyre-inference's `v1/attention/ops/gated_delta.py` keeps this op's signature. Once the op ships in
a torch-spyre release that spyre-inference pins, the layer switches from the local function to
`torch.ops.spyre.gated_delta_rule`, and the local copy and its tests are deleted. The parity tests
in spyre-inference stay and cover the layer end to end.
