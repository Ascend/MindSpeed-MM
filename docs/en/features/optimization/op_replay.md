# Op Replay (Operator Replay)

> Op Replay is a tenant on top of the [Swap Core](../memory/swap_core.md) foundation, and its only interactions with the foundation are the two interfaces `put`/`pop`. The physical behavior of swapping in and out is determined by the shared `swap_plan` configuration. For the behavior and conventions of the foundation, see [Swap Core](../memory/swap_core.md). This document describes only the configuration and semantics of Op Replay itself.

## Applicable Backends

FSDP2

## Background and Challenges

Full recomputation (checkpoint) discards forward activations and recomputes them during the backward pass, trading a large amount of redundant computation for memory. The recomputation overhead of expensive operators such as matmul and attention is particularly significant. Existing per-operator skip mechanisms (skip FA / skip GDN) can eliminate the recomputation of key operators, but they require intrusive integration operator by operator, so every new operator needs another implementation, which makes evolution costly.

## Solution

Op Replay introduces a scope inside checkpoint: by defining the module range and the operator allowlist through configuration alone, users can make the outputs of allowlisted operators within the scope swapped out during the forward pass and fetched back directly during recomputation, skipping recomputation. Only the outputs of a small number of expensive operators are cached, using a controllable HBM budget + DDR bandwidth to eliminate most of the recomputation overhead. To this end, the operator outputs that must survive from the forward pass to recomputation are managed uniformly by the Swap Core foundation.

### Implementation Principle

```mermaid
flowchart LR
    subgraph FWD["Forward: cache mode"]
        FOP["operator dispatch within scope"] --> FQ{"allowlist cache_ops hit?"}
        FQ -->|"no"| FE["execute normally"]
        FQ -->|"yes"| FC["execute → put output into SwapCache<br/>(asynchronous swap-out to DDR), register route"]
    end

    subgraph BWD["Recomputation: replay mode"]
        ROP["the same operator within scope"] --> RQ{"route + cache hit?"}
        RQ -->|"hit"| RR["pop to fetch the output, skip computation<br/>set RNG to the post-op snapshot"]
        RQ -->|"miss"| RF["fall back to recomputing the whole operator<br/>(warning only; correctness is unaffected)"]
    end

    FC -.->|"replay by FIFO route during recompute"| RQ
```

Key points for reading the diagram:

- **Bit-exact RNG alignment**: the invariant is "the RNG stream position of recompute ≡ the same position in forward". The checkpoint-level `fork_rng` handles entry alignment, and Op Replay fills only one gap—a replayed (skipped) operator consumes 0 RNG, so during replay the RNG stream is moved to the post-op snapshot of that operator's forward pass. Operators that still need recomputation afterwards (including miss fallback) continue consuming from that position, consistent with forward.

## Use Cases

- **When to enable**: recomputation is already enabled and the recomputation overhead of expensive operators such as matmul/attention accounts for a significant share of step time. Use a controllable on-chip memory budget + DDR bandwidth to eliminate this part of the recomputation.
- **When not to enable**: when recomputation is not enabled there is no mount point (Op Replay is activated only inside checkpoint). When the scope falls outside the coverage of `recompute_plan.apply_modules`, replay never happens (no error is reported, it simply does not take effect). When all operators in the scope are cheap, the swap-out/fetch bandwidth overhead exceeds the recomputation saved, so there is no gain.

## How to Use

It takes effect only when all of the following are satisfied: `features.recompute: true`; `use_reentrant: false` (under reentrant, checkpoint does not use `context_fn`, so Op Replay is never activated and is skipped with a warning at startup); `op_replay_scopes` is non-empty (non-empty means enabled).

### Configuration Example

```yaml
features:
  recompute: true
  recompute_plan:
    # Op Replay does not take effect when true (reentrant checkpoint does not use context_fn)
    use_reentrant: false
    # Module pattern covered by recomputation
    apply_modules:
      - model.language_model.layers.{*}
    op_replay_scopes:
      - name: layer_attn
        # Scope region, which must fall within the coverage of recompute_plan.apply_modules
        apply_modules:
          - model.language_model.layers.{*}.self_attn
        # Keep true when the scope contains random operators such as dropout
        save_rng: true
        # Outputs are swapped out to SwapCache; the built-in allowlist is used when omitted, and [] means no caching
        cache_ops:
          - aten.matmul.default
          - aten.mm.default
          - aten.addmm.default
          - aten.linear.default
          - npu.npu_fusion_attention.default
        # Outputs stay in HBM and bypass SwapCore; union with cache_ops, and pinned takes precedence on overlap
        pinned_ops:
          - aten.matmul.default
        # null | {name: int8_pertoken} | {name: fp8_blockwise, block_size: 128}
        quantizer: null
  swap_plan:
    # When enabled together with Act Stash, plan by the total swap-out volume
    capacity_mb: 1024
```

`apply_modules` takes module patterns, while `cache_ops` and `pinned_ops` take fully qualified `torch.ops` names; do not mix the two. When `cache_ops` is omitted, the built-in allowlist is used. An explicit `[]` means no operators are cached. Operators listed in `pinned_ops` are still replayed, but their outputs are not put; if the same operator appears in both lists, it is handled as pinned.

### Parameter Description

**recompute-related fields**

| Configuration Item | Type | Default Value | Meaning and Value Constraints |
| --- | --- | --- | --- |
| `features.recompute` | bool | false | Master switch for recomputation (gradient checkpointing). Treated as false when not configured. Note that this field is a pass-through configuration item without type checking, and is evaluated by truthiness—write an unquoted boolean in YAML (`recompute: true`, not `recompute: "true"`). |
| `recompute_plan.apply_modules` | List[str] | [] | Modules to which recomputation is applied (module names are matched against the pattern, with `{*}` wildcard support, such as `model.language_model.layers.{*}`). |
| `recompute_plan.use_reentrant` | bool | false | Whether to use reentrant checkpoint. **Op Replay takes effect only when this is `false`**: under reentrant, checkpoint does not use `context_fn`, so Op Replay is never activated (it is skipped with a warning at startup). |
| `recompute_plan.op_replay_scopes` | List[scope] | [] | List of Op Replay scopes; **a non-empty value enables** Op Replay. Each scope is an independent configuration of "region × allowlist × RNG policy". |

**scope fields**

| Configuration Item | Type | Default Value | Meaning and Value Constraints |
| --- | --- | --- | --- |
| `op_replay_scopes[i].name` | string/null | None | Scope label, used for logging only. |
| `op_replay_scopes[i].apply_modules` | List[str] | [] | Modules that define the scope region. **Must fall within the coverage of `recompute_plan.apply_modules`**—dispatch mode is activated only inside checkpoint, so a scope outside that coverage never replays (no error is reported, it simply does not take effect). |
| `op_replay_scopes[i].save_rng` | bool | true | Whether to record/replay the RNG snapshot after execution of cached operators within this scope. When the scope contains random operators (such as dropout, randn_like, and so on), this keeps the recomputation RNG stream aligned operator by operator with forward, ensuring consistent gradients; it can be disabled when the scope contains no random operators. |
| `op_replay_scopes[i].cache_ops` | List[str]/null | None | allowlist of cached operators, whose elements are fully qualified `torch.ops` names (such as `aten.mm.default`, `npu.npu_fusion_attention.default`). `None` falls back to the built-in default allowlist: the matmul family (`aten.mm.default`/`aten.addmm.default`/`aten.bmm.default`/`aten.linear.default`) and `aten._scaled_dot_product_flash_attention.default`; **an explicit empty list = cache no operators**. Caching is always gated by the allowlist, and there is no "cache everything" mode. |
| `op_replay_scopes[i].pinned_ops` | List[str]/null | None | Operators whose outputs **Op Replay keeps in on-chip memory itself** ("self-managed recomputation"): they **completely bypass SwapCore** (no put/pop), so they are not constrained by `swap_plan.capacity_mb` and are not quantized. This forms a **union** with `cache_ops`: operators listed only here are still replayed; when both lists contain an operator, `pinned` takes precedence (no error is reported, and you do not need to change it in both places). The footprint is borne by the tenant, and a PINNED peak log is printed once the first time the footprint is non-zero. |
| `op_replay_scopes[i].quantizer` | dict/str/null | None | Payload quantizer used when the cached outputs of this scope are handed to Swap Cache (**static** per-scope configuration, not selected per tensor by size or data): `None` = no quantization (the default, bit-identical to the behavior without this field). The two forms are equivalent: a bare registered name string (such as `quantizer: int8_pertoken`), or a nested dictionary (fields are described in the next two rows). An unregistered name **fails at configuration parse time** (fail-fast, without waiting for wiring or the first put). It affects only the precision of the cached payload, not which operators are collected (that is decided by `cache_ops`). **Precision boundary: forward and loss are bit-identical**—only the tensor that recomputation should have produced during the backward pass is replaced (`pop` returns a new dequantized tensor, which is a lossy approximation of that tensor and is no longer the object that was put in); therefore a scope with quantization enabled can be accepted only with a tolerance criterion, and the bit-exact criterion holds only when `quantizer` is not configured. |
| `op_replay_scopes[i].quantizer.name` | str | Required | Quantizer registered name (dispatch label): `int8_pertoken` = INT8 per-token quantization; `fp8_blockwise` = FP8 E4M3 block-wise quantization (supported only on Ascend 950PR&950DT series products; the last dimension must be a multiple of the block size). |
| `op_replay_scopes[i].quantizer.block_size` | int | 128 | Valid only when `name: fp8_blockwise`: the column block size of `fp8_blockwise`, with the row block fixed at 1. The supported values are `64`, `128`, `192`, and `256`; configuring this item for `int8_pertoken` raises an error at configuration parse time. |

### Self-Managed Residency (PINNED)

By default, all cached outputs are handed to SwapCore: after put they are asynchronously swapped out, and replay may require an H2D read-back. If the outputs of some operators "are expensive to read back but have a controllable size", list them in `pinned_ops`—Op Replay keeps the tensors in its own routes, **bypassing SwapCore**, and forces them to reside on the on-chip memory side.

### Skipping Recomputation Only for the Last Layer

The activations of the last layer are consumed quickly, so they neither need checkpoint recomputation nor should be swapped out through SwapCore. The approach is to exclude the last layer from the recomputation and Op Replay coverage at the same time.

```yaml
features:
  recompute: true
  recompute_plan:
    use_reentrant: false
    # 93-layer model: indexes 0-92, with the last layer 92 excluded
    apply_modules:
      - model.language_model.layers.{0-91}
    op_replay_scopes:
      - name: layer_attn
        apply_modules:
          - model.language_model.layers.{0-91}.self_attn
  enable_activation_offload: true
  activation_offload_plan:
    apply_modules:
      - model.language_model.layers.{0-91}
```

For an N-layer model, write `layers.{0-(N-2)}`. The last layer is outside the checkpoint and scope coverage, so it is not recomputed and is not put by Op Replay; its activations stay in on-chip memory.

If you still want to keep the checkpoint of the last layer and only avoid swapping it out, keep `recompute_plan.apply_modules` as `{*}` and narrow only `op_replay_scopes.apply_modules` to `{0-(N-2)}`; the cost is that the last layer is still recomputed during the backward pass. If `chunkmbs_plan` is enabled, its `apply_modules` must be narrowed accordingly.

`pinned_ops` takes effect per operator type and cannot target a single layer; when you need per-layer control, use the range exclusion above instead of enumerating the operators of the last layer one by one.

### Registering Custom Operators

Cache decisions are gated by fully qualified `torch.ops` names, so a custom operator must be registered as a `torch.ops`-addressable op before it can enter the allowlist; bare Python functions and `autograd.Function` cannot be matched. Registration method:

```python
from torch.library import custom_op

@custom_op("mylib::my_op", mutates_args=())
def my_op(x: torch.Tensor, ...) -> torch.Tensor:
    ...
```

Write the three-part fully qualified name `mylib.my_op.default` in the allowlist, that is, "namespace.operator name.overload". Registration requirements:

- **`mutates_args=()` must be empty**: operators that declare argument mutation (mutable schema) are rejected for caching by the entry check, which prints a one-time warning. Operators that declare an empty list but do perform in-place writes internally cannot be detected, so you must ensure yourself that the output is not reused in place before it is fetched back; see "Known Constraints".
- **Return values must not alias inputs**: returns with view semantics (aliasing declared in the schema) are likewise rejected for caching; when a tuple is returned, each tensor is cached and fetched back independently.
- **Internal use of random numbers requires no special handling**: execution is skipped during replay, and the RNG stream is aligned through the post-op snapshot of `save_rng`.
- **Registration must precede binding**: binding happens after model construction completes, and importing the operator module during model construction performs registration. The allowlist is parsed strictly, and startup fails immediately when an op name cannot be parsed—typos, or the case where the model implementation branch does not actually use that operator, are exposed here.

## Notes

### Known Constraints

- **Operators intercepted by the entry check do not enter the cache**: operators with in-place (mutable schema) and view (returning an alias of the input) semantics are rejected based on schema checks (they should be removed from `cache_ops`); operators with storage changes, metadata operations, or inconsistent call order (`detach`/`set_`/`resize_`/`prim.device`, and so on) are excluded by op name through the built-in blacklist `_OP_REPLAY_IGNORED_OPS`—a custom operator with an inconsistent call order makes FIFO routing match the wrong op and silently produce wrong values, so you must confirm that the call order is consistent between the two executions.
- **Swapped-out operator outputs must not be overwritten in place**: the cached output must not be touched by any in-place write between put and fetch-back (the contract has no runtime fallback; violating it silently produces incorrect gradients). For the contract, see the usage conventions in [Swap Core](../memory/swap_core.md). A common safe pattern: residual in-place operations land on non-cached tensors (`hidden.add_(attn_out)`); dangerous patterns: directly overwriting the cached output (`out = mm(a, b); out.add_(bias)`), and reusing a shared workspace across layers (the entry check cannot stop this when the custom operator schema does not declare an alias). Remedies: switch to a functional form (`out = mm(a, b) + bias`), remove the operator from `cache_ops`, or narrow the scope to bypass such modules.
- **Mutually exclusive with nested recomputation**: when Op Replay is enabled, if `recompute_plan.apply_modules` matches both a module and its descendant modules (nested checkpoint), an error is raised directly during binding; remove the overlapping match patterns. Ordinary nested recomputation that does not enable Op Replay is not affected.
- **Scope priority**: when multiple scopes match the same module, the one earlier in the list takes effect (list order = priority); for nested scopes (the region of one scope falls inside another), the inner scope takes priority.
- **`kwargs` independence**: cache decisions occur at the operator dispatch layer and are gated by `torch.ops` name, independent of the specific form in which arguments are passed to the operator (`args`/`kwargs`).
