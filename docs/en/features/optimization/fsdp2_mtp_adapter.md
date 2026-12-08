# Integrating Generic MTP with FSDP2

Multi-Token Prediction (MTP) makes the model predict not only the next token but also the tokens further ahead during training, and adds this loss to the total loss.

"Generic MTP" means attaching MTP modules to the model before training starts, without modifying the model code, by adding only a few lines to the YAML configuration. This document describes how to enable generic MTP for a new model.

> When `mtp_num_layers > 0` is set, the framework attaches generic MTP automatically if the model has no `mtp` submodule. If the model code already provides MTP (the model has an `mtp` submodule), the framework uses the built-in implementation directly. In that case, configure it according to that model's documentation and do not configure `mtp_adapter` from section 3 of this document, otherwise startup fails with an error.

## 1. How MTP Works

Taking `mtp_num_layers: 2` as an example, each position `t` in the sequence is described as follows.

| Computation | Input | Prediction | Loss in Logs |
|---|---|---|---|
| Main model (original) | Hidden states from the backbone output | Token t+1 | `loss` |
| MTP step 1 | Backbone hidden states + token embedding of token t+1 | Token t+2 | `mtp_1 loss` |
| MTP step 2 | Output of step 1 + token embedding of token t+2 | Token t+3 | `mtp_2 loss` |

Each step first normalizes and projects the two inputs into a fused representation, passes it through one MTP decoder layer and a Norm, and then computes the prediction with the model's original output head (`lm_head`). MTP serves as an auxiliary training-time loss: it is computed only during training and does not affect inference.

## 2. Quick Start

If the model structure meets the conditions in section 2.1, two steps are enough to enable MTP.

Step 1: Enable MTP under `model`.

```yaml
model:
  mtp_num_layers: 1               # Additionally predict 1 token (token t+2); 0 disables it
  mtp_loss_scaling_factor: 0.1    # Weight of the MTP loss; optional, 0.1 by default
```

Step 2: If `parallel.fsdp_plan.apply_modules` lists modules explicitly, append `mtp` to the end of the list. The framework does not add it automatically; if it is missing, the MTP parameters are sharded together with the root module and must be gathered together with the token embeddings and the output head on every forward and backward pass, which increases memory usage.

```yaml
parallel:
  fsdp_plan:
    apply_modules:
      # ...keep the existing entries unchanged (for example - model.layers.{*})
      - mtp
```

After training starts, the presence of `mtp_1 loss` in the logs indicates that MTP is in effect.

### 2.1 Model Conditions for Automatic Detection

When the model's submodules follow the standard structure below, the framework detects the model automatically and attaches MTP (use `print(model)` to inspect the model structure).

```text
Model root object (for example XxxForCausalLM)
├── model               # Backbone, that is, the part before lm_head
│   ├── embed_tokens    # Token embeddings
│   ├── layers          # List of decoder layers
│   ├── norm            # Final Norm
│   └── rotary_emb      # Rotary position embedding (optional)
└── lm_head             # Output head
```

For multimodal models, the backbone is also detected automatically when it is located at `model.language_model` or `language_model.model`, and the output head is detected when it is located at `lm_head` or `language_model.lm_head`.

Besides the naming, the model must meet the following conditions. Hugging Face-style implementations generally do.

- The model's forward receives `input_ids` and `labels` as keyword arguments and returns an output object with a `loss` field rather than a tuple.
- The backbone's forward returns the hidden states after the final Norm, with shape `[batch, seq, hidden]` and the same sequence length as `input_ids`. A tensor, an object with `last_hidden_state`, and a tuple whose first element is a tensor are all accepted.
- The model config (or its `text_config`) contains `hidden_size` and `vocab_size`.
- The decoder layers in `layers` can be created individually with `XxxDecoderLayer(config, layer_idx)`, and their forward needs only the hidden states and regular arguments such as `attention_mask`, `position_ids`, and `position_embeddings`; it must not depend on extra data passed down from the previous layer.
- `position_ids` has the ordinary `[batch, seq]` shape. Multimodal three-dimensional position IDs require additional configuration; see section 3.4.

The framework creates the MTP decoder layer based on the type of the last layer in `layers` (by default all MTP steps share one layer; set `share_decoder: false` to give each step its own layer). Its parameters are not shared with the backbone. The token embeddings and the output head reuse the backbone modules directly.

If the conditions above are not met, adjust the configuration as described in section 3.

## 3. Configuration When the Model Structure Differs

All fields below are specified under `model.mtp_adapter`; only fields that differ from the defaults need to be set.

### 3.1 Different Submodule Names

Fill in the path of the corresponding submodule. **All paths start from the model root object**, with attribute names joined by dots. For example, if the code accesses the token embeddings as `root.text_backbone.embed_tokens`, write `text_backbone.embed_tokens`.

```yaml
model:
  mtp_num_layers: 1
  mtp_adapter:
    hidden_state_module: text_backbone    # Backbone
    lm_head: output_projection            # Output head
```

`decoder_layers`, `embed_tokens`, and `final_norm` default to `layers`, `embed_tokens`, and `norm` under the backbone (in the example above they become `text_backbone.layers` and so on). If these submodules also have different names, specify **the full path starting from the model root object** (for example, write `text_backbone.my_layers` rather than only `my_layers`).

### 3.2 Decoder Layer Cannot Be Reused Directly

By default, the system takes the class of the last backbone layer (`layers[-1]`) to instantiate the MTP layer. When integrating a new model, check the implementation of that decoder class; if any of the following applies, additional configuration is required.

| Check Item | Scenario for Additional Configuration | How to Configure |
|---|---|---|
| `__init__` signature | There are still required arguments other than `config` and the layer index. | Supply them through `layer_kwargs`. |
| `forward` arguments and return values | It accepts or returns cross-layer state (such as cross-layer residuals or the selection result of the previous layer), or the shape of the hidden states inside the layer differs from the `[batch, seq, hidden]` output of the backbone. | Specify `decoder_class`. |
| Layer type varies with the layer index | By default the class of `layers[-1]` is used but instantiated with `layer_index` (default `0`). If the layer type branches on the index inside `__init__`, this combination may build the structure of layer 0; if the layers belong to different classes, adjusting `layer_index` does not help either. | When all layers share one class, set the layer index through `layer_index`; when they belong to different classes, specify `decoder_class`. |
| The MLP is an MoE structure | After reuse, the MTP experts reside in `mtp.layers.{*}.mlp.experts`, which is outside the scope of the backbone's `parallel.ep_plan.apply_modules` and is therefore not split by expert parallelism. | Use `PlainResidualDecoder` to replace it with a dense MLP, or add the MTP expert path to `ep_plan.apply_modules` as well. |

If the model code already provides a suitable layer class, set `decoder_class` to its full import path.

```yaml
model:
  mtp_num_layers: 1
  mtp_adapter:
    decoder_class: your_package.modeling.YourDecoderLayer
    layer_kwargs:    # Optional, extra arguments passed when creating the layer
      some_argument: value
```

If no suitable layer class is available, use the `PlainResidualDecoder` provided by the framework. It assembles a standard decoder layer from the model's existing Attention, MLP, and Norm classes.

```text
h = h + Attention(Norm(h))
h = h + MLP(Norm(h))
```

```yaml
model:
  mtp_num_layers: 1
  mtp_adapter:
    decoder_class: mindspeed_mm.fsdp.models.mtp_decoders.PlainResidualDecoder
    layer_kwargs:
      attention_class: your_package.modeling.YourAttention
      mlp_class: your_package.modeling.YourMLP
      norm_class: your_package.modeling.YourRMSNorm
      config_overrides:    # Optional, modifies only the config used by the MTP layer, leaving the backbone unchanged
        some_config_field: value
```

When using `PlainResidualDecoder`:

- The Attention and MLP classes must be constructible with `Xxx(config)` or `Xxx(config, layer_idx)`.
- The Norm class must be constructible with `Xxx(hidden_size)`, `Xxx(hidden_size, eps=...)`, or `Xxx(hidden_size, variance_epsilon=...)`. Norm classes that accept only `config` are not supported.
- If Attention returns a tuple, its first element is taken automatically, but **the MLP must return a single tensor**; returning a tuple (for example an MoE that also returns router_logits) raises a type error because it cannot be added to the residual.

`layer_index` affects only the instantiation of the new layer; it does not copy the weights of the corresponding backbone layer.

For a complete example (a model with hybrid attention and cross-layer residual state, using `PlainResidualDecoder` and `mrope`), see [Generic MTP Configuration of Kimi-K3](../../../../examples/kimi_k3/README_en.md#5-generic-mtp-configuration).

### 3.3 Mismatched Attention Mask Format

By default, MTP calls `transformers.masking_utils.create_causal_mask` to generate a 4D causal mask and passes it to the decoder layer. If the model's decoder layer expects a different mask format, you must configure `causal_mask_builder` explicitly; otherwise the mask semantics are wrong, which usually shows up as a tensor dimension mismatch or an error inside the attention operator.

**How to determine and configure**: check the type of the `attention_mask` that the backbone `forward` actually passes to the decoder layers:

- **4D causal mask**: no additional configuration is needed; keep the default.
- **2D boolean padding mask `[batch, seq]`** (common in linear attention, sparse attention, and other structures that handle the causal mask inside the layer):
  - If the decoder layer accepts `None`: set `causal_mask_builder` to `none`.
  - If the decoder layer requires a non-empty mask: enter the import path of a custom builder function (see the pass-through implementation below).

```yaml
model:
  mtp_adapter:
    causal_mask_builder: none    # Do not generate a 4D mask; the decoder layer handles causality internally
```

When a custom function path is provided, all of the following keyword arguments are passed **unconditionally**, without filtering by the function signature, so the function must accept all of them or declare `**kwargs`; otherwise a `TypeError` is raised.

| Keyword | What Is Actually Passed |
|---|---|
| `config` | The text config used by MTP |
| `inputs_embeds` or `input_embeds` (named according to the function signature) | The **text-only** token embeddings obtained by re-looking up the token IDs shifted to the current MTP depth, rather than the embeddings produced after the backbone fuses visual features |
| `attention_mask` | The original `attention_mask` received by the model `forward` |
| `cache_position`, `past_key_values` | Consistent with the semantics in the backbone |
| `position_ids` | The **2-D** text positions after stripping the multimodal axes, not the original 3D or 4D positions |

The return value is passed directly to the decoder layer as `attention_mask`. To pass the original mask through unchanged, implement it as follows:

```python
def passthrough_mask(attention_mask=None, **kwargs):
    return attention_mask
```

Two things to note:

- **The function is not called when sequence packing is enabled**; the mask is always `None` and sample boundaries are handled by `cu_seqlens`. Models that rely on a custom mask must handle causality themselves under packing.
- Disabling the mask recognizes only the lowercase string `none`. If you write `null` or `~` following YAML conventions, it is treated as not configured and **silently falls back to the default 4D causal mask**, the opposite of what you intended; writing `None` raises a `ValueError`.

### 3.4 Multimodal Position Encoding

`position_ids_mode` is selected according to the shape of the `position_ids` received by the backbone forward.

| Value | `position_ids` Shape | Applicable Models |
|---|---|---|
| `text` (default) | `[batch, seq]` | Ordinary one-dimensional positions 0, 1, 2,..., which is the usual case for text-only models |
| `mrope` | `[3, batch, seq]` | Three-dimensional positions of multimodal models (temporal, height, and width, that is, M-RoPE); `[4, batch, seq]` (where the first row holds the text positions) is also handled automatically |

This field describes only the shape of `position_ids`; it is unrelated to whether the model uses RoPE.

The `position_ids` used by MTP are taken, in order, from the `position_ids` attribute of the backbone output, the arguments of the backbone forward, and the arguments of the model forward; if none of them is available, they are generated in the order 0, 1, 2,...

### 3.5 Validate the Configuration Without Starting Training

After configuration, you can validate it without occupying training devices. Run the following code in the training environment to confirm, within tens of seconds, whether the module paths, decoder components, and `config` fields resolve correctly.

```python
import json
from types import SimpleNamespace

from accelerate import init_empty_weights

from your_package.configuration_your_model import YourConfig    # Change this to your own
from your_package.modeling_your_model import YourForCausalLM    # Change this to your own
from mindspeed_mm.fsdp.models.mtp_adapter import attach_mtp_adapter

config = YourConfig(**json.load(open("/path/to/config.json")))
# In actual training, ModelHub calls overwrite_transformer_config to inject operator implementations;
# fill them in manually here as the model requires, otherwise layers may take default branches or fail on missing attributes.

with init_empty_weights():        # Weights are created on the meta device, so no device memory is used
    model = YourForCausalLM(config)

model_args = SimpleNamespace(
    mtp_num_layers=1,
    mtp_adapter={...},            # Paste the mtp_adapter section from the YAML as is
)
feature_args = SimpleNamespace(enable_chunk_loss=False, enable_dynamic_chunk_loss=False)

with init_empty_weights():
    model = attach_mtp_adapter(model, model_args, feature_args)
print(model.mtp)
```

Do not reduce `num_hidden_layers` to save time. When `decoder_class` is not configured, the adapter uses the class of `layers[-1]`, so reducing the number of layers means you validate against a layer other than the target one; moreover, many model configs check that the length of the per-layer lists matches the number of layers, so reducing the number of layers itself raises an error.

Problems that can be found: incorrect module paths, failures when constructing the components of `decoder_class` and `layer_kwargs`, missing `hidden_size` or `vocab_size` in the config, and import failures of `causal_mask_builder`. Problems that cannot be found: whether the mask semantics and tensor shapes are correct, whether there is enough memory, and whether the fields injected by `overwrite_transformer_config` are complete; these must be verified in actual training.

## 4. Other Training Configuration

| Configuration | Description |
|---|---|
| Sharding `parallel.fsdp_plan.apply_modules` | When modules are listed explicitly, append `mtp` to the end; see section 2 |
| Freezing `model.freeze` | Adding `mtp` freezes all MTP parameters, while adding `mtp.layers.{*}` freezes only the MTP decoder layers (use this only when resuming training with existing MTP weights and you do not want to update MTP; do not freeze `mtp` when MTP training is enabled for the first time). The token embeddings and the output head are shared with the backbone, so configure their paths under the backbone separately if they need to be frozen |
| ChunkLoss `features.chunkloss_plan.apply_module` | When ChunkLoss is enabled, enter the path of the output head, consistent with the `lm_head` used by MTP |
| Weight loading `training.load_strict` | The base weights contain no MTP parameters, so the framework initializes them automatically. Keep the default `false`; setting it to `true` raises an error because the MTP parameters are missing |
| Memory headroom | MTP momentarily increases the per-step memory peak by roughly the cost of one decoder layer, so confirm that memory headroom remains when integrating; the specific ways to free memory depend on the model configuration (such as the sequence length, the scope of recomputation and activation offload, and the budget of `features.swap_plan`) |

- **Checkpoint saving and inference loading**: in saved checkpoints the MTP parameter names start with `mtp.` and are loaded normally on resumption. The original model code defines no `mtp`, so the extra `mtp.*` weights are ignored when loading with the HuggingFace `from_pretrained` API and do not affect regular inference or evaluation; if another inference engine reports an error due to the extra weights, remove `mtp.*` during weight conversion.
- **Sequence packing and context parallelism**: when sequence packing is enabled, MTP predictions do not cross sample boundaries; when Ulysses CP is enabled, MTP splits the sequence in the same way automatically. Neither requires additional configuration.

## 5. Loss and Logs

```text
total loss = loss + weight × (mtp_1 loss + ... + mtp_N loss) / N
```

- The weight is `mtp_loss_scaling_factor`, 0.1 by default and adjustable as needed.
- `mtp_k loss` is the loss actually computed by MTP step k during training, not a fixed value.
- For example, with `mtp_num_layers: 2` and a weight of 0.2: `total loss = loss + 0.2 × (mtp_1 loss + mtp_2 loss)/2`.

| Log field | Meaning |
|---|---|
| `loss` | Main model loss, excluding MTP |
| `mtp_1 loss`, `mtp_2 loss`, ... | Loss of each MTP step (not multiplied by the weight) |
| `total loss` | Total loss actually used for backpropagation |

When the weight is 0, MTP is still computed but not included in the total loss. To disable MTP, set `mtp_num_layers: 0`.

## 6. Common Errors

| Error message | Cause | Solution |
|---|---|---|
| `Model already provides MTP; remove model.mtp_adapter` | The model already provides MTP | Remove the `mtp_adapter` configuration |
| `Cannot find the text backbone for MTP` | The backbone is not in the default location | Set `hidden_state_module` |
| `Cannot find the output head for MTP` | The output head is not in the default location | Set `lm_head` |
| `MTP module path '...' does not exist` | The configured path or the default inferred path does not exist | Check the corresponding field against the path in the error (it must be a full path starting from the model root object); see section 3.1 |
| `Cannot construct MTP decoder ...` | The default decoder layer cannot be created with the config and the layer index | Set `layer_kwargs` or switch to another `decoder_class`; see section 3.2 |
| `MTP input_ids and text hidden states have different batch/sequence shapes` | The sequence length of the backbone output does not match `input_ids` | Check whether `hidden_state_module` points to the text backbone; cases where the model expands tokens internally and changes the length are not supported yet |
| `MTP hidden_state_module '...' was not called` | The configured backbone is not called in the forward | Use the module that the forward actually calls |
| `MTP requires return_dict=True from the model` | The model returns a tuple | Make the model return an output object |
| `MTP backbone config has no hidden_size` (or `vocab_size`) | The config found by default is not the text config | Specify it with `config_path`, for example `config.language_config` |

## 7. Configuration Reference

Under `model`:

| Field | Default | Description |
|---|---|---|
| `mtp_num_layers` | `0` | Number of additionally predicted tokens N, that is, the number of MTP prediction steps; `0` disables it |
| `mtp_loss_scaling_factor` | `0.1` | Weight of the MTP loss |
| `mtp_adapter` | Not configured | Required only when the model structure differs from the default rules; see the table below for the fields |

Under `model.mtp_adapter` (all optional):

| Field | Default | When to set it |
|---|---|---|
| `hidden_state_module` | Tries `model.language_model`, `language_model.model`, and `model` in order, taking the first module that contains both `layers` and `embed_tokens` | The backbone is not in any of these locations |
| `decoder_layers` | `layers` under the backbone | The decoder layer list has a different name (when setting it manually, provide the full path starting from the model root object) |
| `embed_tokens` | `embed_tokens` under the backbone | The token embeddings have a different name (when setting it manually, provide the full path starting from the model root object) |
| `final_norm` | `norm` under the backbone | The final Norm has a different name (when setting it manually, provide the full path starting from the model root object); the Norm in MTP uses the same class |
| `lm_head` | Tries `lm_head` and `language_model.lm_head` in order | The output head is not in these locations |
| `rotary_emb` | `rotary_emb` under the backbone; not used if absent | The rotary position embedding is elsewhere. It cannot be disabled when the backbone has one but the MTP layer does not need it; point it to a compatible module instead |
| `config_path` | The backbone's `config`; it falls back to the model's `config.text_config` or `config` **only when the backbone has no `config`** | The backbone's `config` exists but `hidden_size` is under its `text_config` (no automatic fallback happens in this case, and an error about the missing `hidden_size` is raised). Enter the full path starting from the model root object, for example `config.text_config` |
| `decoder_class` | Class of the last backbone layer | See section 3.2 |
| `layer_kwargs` | None | Additional arguments are needed to create the decoder layer; see section 3.2 |
| `layer_index` | `0` | The layer behavior depends on the layer index; see section 3.2 |
| `share_decoder` | `true` | `true` means all MTP steps share one decoder layer; `false` gives each step its own layer, increasing the parameter count with `mtp_num_layers` |
| `position_ids_mode` | `text` | Set it to `mrope` for multimodal three-dimensional position encoding; see section 3.4 |
| `causal_mask_builder` | `transformers.masking_utils.create_causal_mask` | Set it when the decoder layer expects something other than a 4D causal mask; see section 3.3 |
