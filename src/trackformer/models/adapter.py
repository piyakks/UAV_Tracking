"""
Bottleneck adapters for the deformable encoder, injected without editing
deformable_transformer.py: an Adapter module is attached to every
DeformableTransformerEncoderLayer and its forward_ffn is swapped for a version
that adds the adapter in parallel to the FFN.

The adapter output layer is zero-initialized, so right after injection the model
behaves exactly like the pretrained one.
"""
import types

import torch.nn as nn

from .deformable_transformer import DeformableTransformerEncoderLayer


class Adapter(nn.Module):
    def __init__(self, d_model, bottleneck=64):
        super().__init__()
        self.down = nn.Linear(d_model, bottleneck)
        self.act = nn.ReLU(inplace=True)
        self.up = nn.Linear(bottleneck, d_model)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        # self.v=[d_model,bottleneck]

    def forward(self, x):
        # print(self.v)
        return self.up(self.act(self.down(x)))


def _forward_ffn_with_adapter(self, src):
    # original: src = norm2(src + dropout3(ffn(src)))
    src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
    src = src + self.dropout3(src2) + self.adapter_scale * self.adapter(src)
    src = self.norm2(src)
    return src


def add_encoder_adapters(model, bottleneck=64, scale=1.0):
    num_layers = 0
    for module in model.modules():
        if isinstance(module, DeformableTransformerEncoderLayer) and not hasattr(module, 'adapter'):
            module.adapter = Adapter(module.linear1.in_features, bottleneck)
            module.adapter_scale = scale
            module.forward_ffn = types.MethodType(_forward_ffn_with_adapter, module)
            num_layers += 1
    return num_layers


def freeze_except(model, trainable_keywords):
    """requires_grad=True only for parameters whose name contains one of the keywords."""
    for name, param in model.named_parameters():
        param.requires_grad = any(k in name for k in trainable_keywords)
