import gc
import tqdm
import torch.nn as nn
from typing import List, Tuple
from .base import BaseAWQForCausalLM
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer as OldQwen3DecoderLayer,
    Qwen3ForCausalLM as OldQwen3ForCausalLM,
)
from awq.utils.fused_utils import fuse_qkv
from awq.modules.fused.block import QwenBlock
from awq.modules.fused.model import LlamaLikeModel
from awq.modules.fused.norm import FasterTransformerRMSNorm
from awq.modules.linear import (
    WQLinear_GEMM,
    WQLinear_GEMV,
    WQLinear_Marlin,
    WQLinear_GEMVFast,
)
from awq.utils.module import get_named_linears, set_op_by_name


class MiniCPMOAWQForCausalLM(BaseAWQForCausalLM):
    layer_type = "Qwen3DecoderLayer"
    max_seq_len_key = "max_position_embeddings"

    def forward(self, *args, **kwargs):
        """Override forward to use llm directly for quantization."""
        if hasattr(self.model, 'llm'):
            return self.model.llm(*args, **kwargs)
        else:
            return self.model(*args, **kwargs)

    def quantize(self, *args, **kwargs):
        """Override quantize to use llm model instead of full model."""
        original_model = self.model
        if hasattr(self.model, 'llm'):
            self.model = self.model.llm
        try:
            result = super().quantize(*args, **kwargs)
        finally:
            self.model = original_model
        return result

    @staticmethod
    def fuse_layers(model):
        fuser = MiniCPMOFuser(model)
        fuser.fuse_transformer()

    # 重写基类方法：基类只替换 LLM 的 Linear，这里额外把 TTS 的 Linear 也替换为量化版本，
    # 否则加载含 TTS 量化权重的 checkpoint 时会因 shape 不匹配而报错。
    def _load_quantized_modules(
        self, model, quant_config, version, use_exllama, use_exllama_v2, use_ipex=False
    ):
        # 基类只处理 LLM 层
        BaseAWQForCausalLM._load_quantized_modules(
            self, model, quant_config, version, use_exllama, use_exllama_v2, use_ipex
        )

        # 额外处理 TTS 模块中的量化层（基类不覆盖）
        modules_to_not_convert = quant_config.modules_to_not_convert or []
        if "tts" in modules_to_not_convert or not hasattr(model, 'tts'):
            return

        pack_num = 32 // quant_config.w_bit
        tts_module = model.tts
        named_linears = get_named_linears(tts_module)

        q_linear_module_map = {
            "gemm": WQLinear_GEMM,
            "gemv": WQLinear_GEMV,
            "gemv_fast": WQLinear_GEMVFast,
            "marlin": WQLinear_Marlin,
        }
        q_linear_module = q_linear_module_map.get(version, WQLinear_GEMM)

        # 将 TTS 中符合条件的 Linear 替换为量化的 WQLinear
        for name, module in named_linears.items():
            if any(skip in name for skip in modules_to_not_convert):
                continue
            if module.in_features % quant_config.q_group_size != 0:
                continue
            if module.out_features % pack_num != 0:
                continue

            q_linear = q_linear_module.from_linear(
                module, quant_config.w_bit, quant_config.q_group_size, True
            )
            set_op_by_name(tts_module, name, q_linear)

        gc.collect()

    @staticmethod
    def get_model_layers(model):
        # Handle both full MiniCPMO model and Qwen3ForCausalLM (llm) model
        # If model has 'llm' attribute, it's the full MiniCPMO model
        # Otherwise, it's already the Qwen3ForCausalLM (llm) model
        if hasattr(model, 'llm'):
            # Full MiniCPMO model: model.llm.model.layers
            return model.llm.model.layers
        else:
            # Qwen3ForCausalLM model: model.model.layers
            return model.model.layers

    @staticmethod
    def get_act_for_scaling(module: OldQwen3DecoderLayer):
        return dict(is_scalable=False)

    @staticmethod
    def move_embed(model, device: str):
        # Handle both full MiniCPMO model and Qwen3ForCausalLM (llm) model
        if hasattr(model, 'llm'):
            # Full MiniCPMO model
            model.llm.model.embed_tokens = model.llm.model.embed_tokens.to(device)
            model.llm.model.rotary_emb = model.llm.model.rotary_emb.to(device)
        else:
            # Qwen3ForCausalLM model
            model.model.embed_tokens = model.model.embed_tokens.to(device)
            model.model.rotary_emb = model.model.rotary_emb.to(device)

    @staticmethod
    def get_layers_for_scaling(module: OldQwen3DecoderLayer, input_feat, module_kwargs):
        layers = []

        # attention input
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

        # attention out
        # Please refer to https://github.com/mit-han-lab/llm-awq/pull/67#issue-1850622696
        if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape:
            layers.append(
                dict(
                    prev_op=module.self_attn.v_proj,
                    layers=[module.self_attn.o_proj],
                    inp=input_feat["self_attn.o_proj"],
                )
            )

        # linear 1
        layers.append(
            dict(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.gate_proj, module.mlp.up_proj],
                inp=input_feat["mlp.gate_proj"],
                module2inspect=module.mlp,
            )
        )

        # linear 2
        layers.append(
            dict(
                prev_op=module.mlp.up_proj,
                layers=[module.mlp.down_proj],
                inp=input_feat["mlp.down_proj"],
            )
        )

        return layers


class MiniCPMOFuser:
    def __init__(self, model):
        self.model = model

        self.qwen3_blocks: List[Tuple[str, OldQwen3DecoderLayer]] = [
            (name, module)
            for name, module in self.model.named_modules()
            if "Qwen3DecoderLayer".lower() in module.__class__.__name__.lower()
        ]
        
    def fuse_transformer(self):
        blocks = []

        module: OldQwen3DecoderLayer
        # MiniCPMO has llm.model.layers instead of model.model.layers
        for module in tqdm.tqdm(self.model.llm.model.layers, desc="Fusing layers..."):
            device = next(iter(module.state_dict().values())).device
            qkv = fuse_qkv(
                module,
                module.self_attn.q_proj,
                module.self_attn.k_proj,
                module.self_attn.v_proj,
            )
            norm_1 = FasterTransformerRMSNorm(
                module.input_layernorm.weight, module.input_layernorm.variance_epsilon
            )
            norm_2 = FasterTransformerRMSNorm(
                module.post_attention_layernorm.weight,
                module.post_attention_layernorm.variance_epsilon,
            )
            # Use max_seq_len if available, otherwise use max_position_embeddings
            max_seq_len = getattr(self.model.llm.config, 'max_seq_len', None)
            if max_seq_len is None:
                max_seq_len = getattr(self.model.llm.config, 'max_position_embeddings', 4096)
            
            blocks.append(
                QwenBlock(
                    hidden_size=self.model.llm.config.hidden_size,
                    n_heads=self.model.llm.config.num_attention_heads,
                    n_kv_heads=self.model.llm.config.num_key_value_heads,
                    qkv_layer=qkv,
                    o_proj=module.self_attn.o_proj,
                    mlp=module.mlp,
                    norm_1=norm_1,
                    norm_2=norm_2,
                    dev=device,
                    max_seq_len=max_seq_len,
                    rope_theta=self.model.llm.config.rope_theta,
                    q_norm=module.self_attn.q_norm,
                    k_norm=module.self_attn.k_norm,
                    head_dim=self.model.llm.config.head_dim,
                )
            )

        self.model.llm.model = LlamaLikeModel(
            self.model.llm.config.vocab_size,
            blocks,
            self.model.llm.model.embed_tokens,
            self.model.llm.model.norm,
        )
        setattr(self.model.llm.model, "blocks", self.model.llm.model.blocks)

