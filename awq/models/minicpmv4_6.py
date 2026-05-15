import gc
import tqdm
import torch.nn as nn
from typing import List, Tuple
from .base import BaseAWQForCausalLM
from awq.utils.fused_utils import fuse_qkv
from awq.modules.fused.norm import FasterTransformerRMSNorm
from awq.modules.linear import (
    WQLinear_GEMM,
    WQLinear_GEMV,
    WQLinear_Marlin,
    WQLinear_GEMVFast,
)
from awq.utils.module import get_named_linears, set_op_by_name


class MiniCPMV4_6AWQForCausalLM(BaseAWQForCausalLM):
    layer_type = "Qwen3_5DecoderLayer"
    max_seq_len_key = "max_position_embeddings"

    @staticmethod
    def get_model_layers(model):
        return model.model.language_model.layers

    @staticmethod
    def get_act_for_scaling(module):
        return dict(is_scalable=False)

    @staticmethod
    def move_embed(model, device: str):
        model.model.language_model.embed_tokens = model.model.language_model.embed_tokens.to(device)
        if hasattr(model.model.language_model, 'rotary_emb'):
            model.model.language_model.rotary_emb = model.model.language_model.rotary_emb.to(device)

    @staticmethod
    def get_layers_for_scaling(module, input_feat, module_kwargs):
        layers = []

        has_full_attn = hasattr(module, 'self_attn')
        has_linear_attn = hasattr(module, 'linear_attn')

        if has_full_attn:
            # Full attention layer: standard q/k/v/o projections
            layers.append(
                dict(
                    prev_op=module.input_layernorm,
                    layers=[
                        module.self_attn.q_proj,
                        module.self_attn.k_proj,
                        module.self_attn.v_proj,
                    ],
                    inp=input_feat["self_attn.q_proj"],
                    module2inspect=module.self_attn,
                    kwargs=module_kwargs,
                )
            )

            if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape:
                layers.append(
                    dict(
                        prev_op=module.self_attn.v_proj,
                        layers=[module.self_attn.o_proj],
                        inp=input_feat["self_attn.o_proj"],
                    )
                )

        elif has_linear_attn:
            # GatedDeltaNet: ALL projections from input_layernorm must be included
            # so apply_scale compensates their weights when it modifies the layernorm.
            # in_proj_a/in_proj_b are not quantized but share the same layernorm input;
            # omitting them breaks the recurrent gating (beta, decay).
            layers.append(
                dict(
                    prev_op=module.input_layernorm,
                    layers=[
                        module.linear_attn.in_proj_qkv,
                        module.linear_attn.in_proj_z,
                        module.linear_attn.in_proj_a,
                        module.linear_attn.in_proj_b,
                    ],
                    inp=input_feat["linear_attn.in_proj_qkv"],
                    module2inspect=module.linear_attn,
                    kwargs=module_kwargs,
                )
            )

        # MLP: gate_proj and up_proj
        layers.append(
            dict(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.gate_proj, module.mlp.up_proj],
                inp=input_feat["mlp.gate_proj"],
                module2inspect=module.mlp,
            )
        )

        # MLP: down_proj
        layers.append(
            dict(
                prev_op=module.mlp.up_proj,
                layers=[module.mlp.down_proj],
                inp=input_feat["mlp.down_proj"],
            )
        )

        return layers
