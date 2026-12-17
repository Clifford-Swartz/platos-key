"""
Shared Qwen4-35B-A3B (`qwen4_moe`) specification for Plato's Key surgical distillation.

Architecture (`Qwen/Qwen4-35B-A3B`, 40 trunk layers + 1 MTP):
  - 30 GDN linear-attention layers (`i % 4 != 3`): 0,1,2, 4,5,6, ..., 36,37,38
  - 10 QSA full-attention layers   (`i % 4 == 3`): 3, 7, 11, 15, 19, 23, 27, 31, 35, 39
  - 4-stream Hyper-Connections (`hc_count=4`, `hc_lowrank=256`, `hc_dim=8192`) on every layer
  - 256 routed experts (`top_k=8`, `IQ4_XS`/`Q4_K` in GGUF) + 1 shared expert (`Q8_0`) per layer
  - 20B PLE n-gram lookup table (layer 2, Shard 2 — completely frozen & untouched)

Surgical LoRA Surface (410 pure `Q8_0` matrices in `trunk40-UD-IQ4_XS.gguf`, ~555 MiB, ~3.0% of trunk):
  - 10 QSA layers x 4 (`self_attn.{q,k,v,o}_proj`)                                      =  40 matrices
  - 30 GDN layers x 3 (`linear_attn.{out_proj,in_proj_a,in_proj_b}`)                    =  90 matrices
  - 40 layers     x 4 (`{attn,mlp}_hyper_connection.{input_mix_weight_down,block_inject_weight}`) = 160 matrices
  - 40 layers     x 3 (`mlp.shared_expert.{gate_proj,up_proj,down_proj}`)               = 120 matrices
  Total = 410 pure Q8_0 matrices. Zero routed experts, zero PLE, zero MTP, zero vision touched.
"""

from __future__ import annotations

import re

QWEN4_HF_ID = "Qwen/Qwen4-35B-A3B"
NUM_LAYERS = 40
HIDDEN_SIZE = 2048
HC_COUNT = 4

# 3-depth semantic probe points sitting cleanly on QSA full-attention layer boundaries:
# L11 (~30% depth), L23 (~60% depth), L35 (~90% depth).
STUDENT_HOOK_LAYERS = [11, 23, 35]

QSA_LAYERS = tuple(i for i in range(NUM_LAYERS) if i % 4 == 3)
GDN_LAYERS = tuple(i for i in range(NUM_LAYERS) if i % 4 != 3)

# Exact HF leaf module name -> trunk40-UD-IQ4_XS.gguf tensor suffix (all pure Q8_0!)
QSA_LEAF_TO_GGUF: dict[str, str] = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
}

GDN_LEAF_TO_GGUF: dict[str, str] = {
    "linear_attn.out_proj": "ssm_out.weight",
    "linear_attn.in_proj_a": "ssm_alpha.weight",
    "linear_attn.in_proj_b": "ssm_beta.weight",
}

HC_Q8_LEAF_TO_GGUF: dict[str, str] = {
    "attn_hyper_connection.input_mix_weight_down": "hc_attn_down.weight",
    "attn_hyper_connection.block_inject_weight": "hc_attn_inject.weight",
    "mlp_hyper_connection.input_mix_weight_down": "hc_ffn_down.weight",
    "mlp_hyper_connection.block_inject_weight": "hc_ffn_inject.weight",
}

SHEXP_LEAF_TO_GGUF: dict[str, str] = {
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
}

# Combined leaf lookup table (used by PEFT LoRA target matching & GGUF patcher)
LEAF_TO_GGUF: dict[str, str] = {
    **QSA_LEAF_TO_GGUF,
    **GDN_LEAF_TO_GGUF,
    **HC_Q8_LEAF_TO_GGUF,
    **SHEXP_LEAF_TO_GGUF,
}

# Expected GGUF [out_features, in_features] shapes (note GGUF header stores [ne0=in, ne1=out])
EXPECTED_SHAPES_OUT_IN: dict[str, tuple[int, int]] = {
    "attn_q.weight": (8192, 2048),
    "attn_k.weight": (512, 2048),
    "attn_v.weight": (512, 2048),
    "attn_output.weight": (2048, 4096),
    "ssm_out.weight": (2048, 4096),
    "ssm_alpha.weight": (32, 2048),
    "ssm_beta.weight": (32, 2048),
    "hc_attn_down.weight": (256, 8192),
    "hc_attn_inject.weight": (4, 8192),
    "hc_ffn_down.weight": (256, 8192),
    "hc_ffn_inject.weight": (4, 8192),
    "ffn_gate_shexp.weight": (512, 2048),
    "ffn_up_shexp.weight": (512, 2048),
    "ffn_down_shexp.weight": (2048, 512),
}


def build_surgical_module_map(include_shared_experts: bool = True) -> dict[str, str]:
    """
    Returns ordered dict mapping full HF module name (under `model.language_model.layers.{i}.*`)
    to exact `trunk40-UD-IQ4_XS.gguf` tensor name (`blk.{i}.*`).
    """
    out: dict[str, str] = {}
    for i in range(NUM_LAYERS):
        hf_p = f"model.language_model.layers.{i}."
        gg_p = f"blk.{i}."
        if i % 4 == 3:
            for leaf, gname in QSA_LEAF_TO_GGUF.items():
                out[hf_p + leaf] = gg_p + gname
        else:
            for leaf, gname in GDN_LEAF_TO_GGUF.items():
                out[hf_p + leaf] = gg_p + gname
        for leaf, gname in HC_Q8_LEAF_TO_GGUF.items():
            out[hf_p + leaf] = gg_p + gname
        if include_shared_experts:
            for leaf, gname in SHEXP_LEAF_TO_GGUF.items():
                out[hf_p + leaf] = gg_p + gname
    return out


def hf_lora_key_to_gguf(peft_prefix: str) -> str | None:
    """
    Maps a PEFT adapter prefix such as:
      base_model.model.model.language_model.layers.11.self_attn.q_proj
    -> blk.11.attn_q.weight
    Returns None if not in the pure-Q8_0 surgical target set.
    """
    m = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$", peft_prefix)
    if not m:
        return None
    layer_idx = int(m.group(1))
    leaf = m.group(2)
    if layer_idx < 0 or layer_idx >= NUM_LAYERS:
        return None
    g_suffix = LEAF_TO_GGUF.get(leaf)
    if not g_suffix:
        return None
    return f"blk.{layer_idx}.{g_suffix}"


def pool_qwen4_hc_hidden(h):
    """
    Convert a Qwen4 layer output tensor (which may be 4-stream hyper-connection
    `[B, T, 4, 2048]`, `[B, T, 8192]`, or already pooled `[B, T, 2048]`) into
    a single `[B, T, 2048]` semantic residual vector via mean over the 4 HC streams.
    Works for both PyTorch tensors and NumPy arrays.
    """
    if h.ndim == 4 and h.shape[-2] == HC_COUNT and h.shape[-1] == HIDDEN_SIZE:
        return h.mean(dim=-2) if hasattr(h, "dim") else h.mean(axis=-2)
    if h.ndim == 3 and h.shape[-1] == HC_COUNT * HIDDEN_SIZE:
        reshaped = h.reshape(h.shape[0], h.shape[1], HC_COUNT, HIDDEN_SIZE)
        return reshaped.mean(dim=-2) if hasattr(h, "dim") else reshaped.mean(axis=-2)
    return h


def is_hygiene_clean_cot(think: str, max_chars: int = 3500) -> bool:
    """Anti-spiral filter proven essential in Plato Coder v2 (prevents truncation blowup)."""
    if len(think) > max_chars:
        return False
    # Reject repetitive self-doubt loops ("Wait, let me re-check..." repeated >= 4x)
    low = think.lower()
    if low.count("wait,") >= 5 or low.count("let me recheck") >= 3 or low.count("actually, wait") >= 3:
        return False
    return True


def format_qwen4_tool_calls(calls: list[dict]) -> str:
    """Serialize tool calls into Qwen4's exact chat_template.jinja `<tool_call><function=...>` syntax."""
    import json

    parts = []
    for c in calls:
        if "function" in c and isinstance(c["function"], dict):
            fn_name = str(c["function"].get("name", ""))
            raw_args = c["function"].get("arguments", {})
        else:
            fn_name = str(c.get("name", ""))
            raw_args = c.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except Exception:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        lines = [f"<tool_call>\n<function={fn_name}>"]
        for k, v in args.items():
            v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            lines.append(f"<parameter={k}>\n{v_str}\n</parameter>")
        lines.append("</function>\n</tool_call>")
        parts.append("\n".join(lines))
    return "\n".join(parts)


def sorted_teacher_npz_keys(npz_files: list[str]) -> list[str]:
    """Return teacher hidden-state keys (`Z_l6`, `Z_l13`, `Z_l19` or `layer_6`, ...) sorted NUMERICALLY by layer index."""
    z_keys = [k for k in npz_files if re.fullmatch(r"Z_l\d+", k)]
    if z_keys:
        return sorted(z_keys, key=lambda k: int(k.split("_l", 1)[1]))
    l_keys = [k for k in npz_files if re.fullmatch(r"layer_\d+", k)]
    if l_keys:
        return sorted(l_keys, key=lambda k: int(k.split("_", 1)[1]))
    raise KeyError(f"No teacher layer keys (`Z_l*` or `layer_*`) found in npz: {sorted(npz_files)}")
