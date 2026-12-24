import torch
from torch import nn
from safetensors.torch import save_file

from turbodiffusion.h3.dit.channel_int8 import (
    FORMAT,
    ChannelInt8Linear,
    load_channel_mlp,
    wrap_channel_mlp,
)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(8, 16, bias=False, device="meta")
        self.mlp.fc2 = nn.Linear(8, 8, bias=False, device="meta")
        self.mlp.w1 = self.mlp.fc1
        self.mlp.w2 = self.mlp.fc2


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_Block()])


def test_wrap_channel_mlp_preserves_projection_shapes():
    model = _Model()
    assert wrap_channel_mlp(model) == 2
    assert isinstance(model.blocks[0].mlp.fc1, ChannelInt8Linear)
    assert model.blocks[0].mlp.fc1.weight.shape == (16, 8)
    assert model.blocks[0].mlp.fc2.weight.shape == (8, 8)


def test_load_channel_mlp_materializes_buffers(tmp_path):
    model = _Model()
    wrap_channel_mlp(model)
    path = tmp_path / "channel.safetensors"
    save_file(
        {
            "blocks.0.mlp.fc1.weight": torch.ones(16, 8, dtype=torch.int8),
            "blocks.0.mlp.fc1.weight_scale": torch.ones(16, 1),
            "blocks.0.mlp.fc2.weight": torch.ones(8, 8, dtype=torch.int8),
            "blocks.0.mlp.fc2.weight_scale": torch.ones(8, 1),
        },
        str(path),
        metadata={"format": FORMAT},
    )
    assert load_channel_mlp(model, path, device="cpu") == 2
    assert model.blocks[0].mlp.fc1.weight.device.type == "cpu"
    assert model.blocks[0].mlp.fc1.weight[0, 0].item() == 1
