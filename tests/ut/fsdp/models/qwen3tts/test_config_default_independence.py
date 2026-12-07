import ast
from pathlib import Path

SOURCE = (
    Path(__file__).resolve().parents[5]
    / "mindspeed_mm/fsdp/models/qwen3tts/core/tokenizer_25hz/configuration_qwen3_tts_tokenizer_v1.py"
)


def test_default_lists_are_not_shared_between_configs():
    tree = ast.parse(SOURCE.read_text(), filename=str(SOURCE))
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in {
            "Qwen3TTSTokenizerV1DecoderDiTConfig",
            "Qwen3TTSTokenizerV1DecoderBigVGANConfig",
        }
    ]
    namespace = {"PretrainedConfig": object}
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(SOURCE), "exec"), namespace)

    first_dit = namespace["Qwen3TTSTokenizerV1DecoderDiTConfig"]()
    second_dit = namespace["Qwen3TTSTokenizerV1DecoderDiTConfig"]()
    first_dit.look_ahead_layers.append(99)
    first_dit.enc_channels.append(1024)
    assert second_dit.look_ahead_layers == [10]
    assert second_dit.look_backward_layers == [0, 20]
    assert len(second_dit.enc_channels) == 5
    assert len(second_dit.enc_kernel_sizes) == 5
    assert len(second_dit.enc_dilations) == 5

    first_vgan = namespace["Qwen3TTSTokenizerV1DecoderBigVGANConfig"]()
    second_vgan = namespace["Qwen3TTSTokenizerV1DecoderBigVGANConfig"]()
    first_vgan.resblock_kernel_sizes.append(13)
    first_vgan.resblock_dilation_sizes[0].append(7)
    first_vgan.upsample_rates.append(4)
    first_vgan.upsample_kernel_sizes.append(3)
    assert second_vgan.resblock_kernel_sizes == [3, 7, 11]
    assert second_vgan.resblock_dilation_sizes == [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
    assert len(second_vgan.upsample_rates) == 6
    assert len(second_vgan.upsample_kernel_sizes) == 6
