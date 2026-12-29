"""Modelo MoE looped para minigolfo: GQA-2, QK-Norm, RMSNorm y SwiGLU denso.

Archivo autocontenido: se copia como `modeling_moe_looped.py` en los checkpoints
Hugging Face para cargarse con `trust_remote_code=True`.
"""
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


def rope_cache(length, head_dim, device, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return x * cos + torch.cat([-b, a], -1) * sin


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        width = config.hidden_size
        self.q_proj = nn.Linear(width, self.heads * self.head_dim)
        self.k_proj = nn.Linear(width, self.kv_heads * self.head_dim)
        self.v_proj = nn.Linear(width, self.kv_heads * self.head_dim)
        self.proj = nn.Linear(width, width)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q = rotate(self.q_norm(q), cos, sin)
        k = rotate(self.k_norm(k), cos, sin)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=(self.heads != self.kv_heads)
        )
        a = a.transpose(1, 2).reshape(b, t, self.heads * self.head_dim)
        return self.proj(a)


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class GELUMLP(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.ln1 = RMSNorm(width, config.rms_norm_eps)
        self.attn = Attention(config)
        self.ln2 = RMSNorm(width, config.rms_norm_eps)
        self.mlp = SwiGLU(width, config.intermediate_size)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        return x + self.mlp(self.ln2(x))


class MoEBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.config = config
        self.ln1 = RMSNorm(width, config.rms_norm_eps)
        self.attn = Attention(config)
        self.ln_moe = RMSNorm(width, config.rms_norm_eps)
        self.loops = config.loops
        self.escala = nn.Parameter(torch.zeros(config.loops, width))
        self.sesgo = nn.Parameter(torch.zeros(config.loops, width))
        self.alpha = nn.Parameter(torch.ones(config.loops))
        self.router = nn.Linear(width, config.num_experts)
        self.shared = GELUMLP(width, config.moe_intermediate_size)
        self.experts = nn.ModuleList(
            GELUMLP(width, config.moe_intermediate_size)
            for _ in range(config.num_experts)
        )
        self._use_grouped = True

    def _route(self, h):
        b, t, c = h.shape
        flat = h.reshape(-1, c)
        scores = self.router(flat).float()
        probs = scores.softmax(-1)
        top_p, top_i = probs.max(-1)
        onehot = F.one_hot(top_i, num_classes=self.config.num_experts).to(probs.dtype)
        frac = onehot.mean(0)
        balance = (probs.mean(0) * frac * self.config.num_experts).sum()
        shared = self.shared(flat)
        if self._use_grouped and flat.is_cuda and flat.dtype == torch.bfloat16 and hasattr(F, "grouped_mm"):
            order = top_i.argsort()
            load = torch.bincount(top_i, minlength=self.config.num_experts)
            offsets = load.cumsum(0, dtype=torch.int32)
            x_sorted = flat[order]
            w_up = torch.stack([m.up.weight for m in self.experts]).to(flat.dtype)
            w_down = torch.stack([m.down.weight for m in self.experts]).to(flat.dtype)
            y = F.gelu(F.grouped_mm(x_sorted, w_up.mT, offs=offsets))
            y = F.grouped_mm(y, w_down.mT, offs=offsets)
            y = y * top_p[order].to(y.dtype).unsqueeze(-1)
            routed = torch.empty_like(y)
            routed[order] = y
            out = shared + routed
        else:
            out = shared
            for i, expert in enumerate(self.experts):
                idx = (top_i == i).nonzero(as_tuple=True)[0]
                if idx.numel():
                    y = expert(flat[idx]) * top_p[idx].to(flat.dtype).unsqueeze(-1)
                    out = out.index_add(0, idx, y.to(out.dtype))
        return out.view(b, t, c), balance, frac

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        balance = torch.zeros((), device=x.device, dtype=torch.float32)
        frac = torch.zeros(self.config.num_experts, device=x.device, dtype=torch.float32)
        for k in range(self.loops):
            ln_x = self.ln_moe(x)
            escala = (1.0 + self.escala[k]).to(ln_x.dtype)
            sesgo = self.sesgo[k].to(ln_x.dtype)
            h = ln_x * escala + sesgo
            moe, b, f = self._route(h)
            balance = balance + b
            frac = frac + f.float()
            x = x + self.alpha[k].to(moe.dtype) * moe
        return x, balance, frac


class MoELoopedConfig(PretrainedConfig):
    model_type = "moe_looped"

    def __init__(
        self,
        vocab_size=16384,
        hidden_size=768,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=64,
        num_hidden_layers=12,
        intermediate_size=2048,
        moe_intermediate_size=800,
        num_experts=4,
        top_k=1,
        loops=2,
        dense_pre=2,
        moe_layers=8,
        dense_post=2,
        max_position_embeddings=1000,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=True,
        **kwargs,
    ):
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.num_hidden_layers = num_hidden_layers
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.loops = loops
        self.dense_pre = dense_pre
        self.moe_layers = moe_layers
        self.dense_post = dense_post
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        if top_k != 1:
            raise ValueError("Solo se implementa top_k=1")
        if dense_pre + moe_layers + dense_post != num_hidden_layers:
            raise ValueError("dense_pre + moe_layers + dense_post debe igualar num_hidden_layers")


class MoELoopedLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.emb = nn.Embedding(config.vocab_size, width)
        self.pre = nn.ModuleList(Block(config) for _ in range(config.dense_pre))
        self.central = nn.ModuleList(MoEBlock(config) for _ in range(config.moe_layers))
        self.post = nn.ModuleList(Block(config) for _ in range(config.dense_post))
        self.ln = RMSNorm(width, config.rms_norm_eps)
        cos, sin = rope_cache(config.max_position_embeddings, config.head_dim, "cpu", config.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        self._init_residual()

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)
        if isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)

    def _init_residual(self):
        n_passes = self.config.num_hidden_layers + self.config.moe_layers * (self.config.loops - 1)
        scale = 0.02 / (2 * n_passes) ** 0.5
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name.endswith((".proj.weight", ".down.weight")):
                    nn.init.normal_(p, 0.0, scale)
            for block in self.central:
                block.alpha.fill_(1.0)
                block.escala.zero_()
                block.sesgo.zero_()

    def forward(self, idx, return_stats=False):
        t = idx.shape[1]
        x = self.emb(idx)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        cos = self.cos[:t].unsqueeze(0).unsqueeze(0)
        sin = self.sin[:t].unsqueeze(0).unsqueeze(0)
        aux = torch.zeros((), device=x.device, dtype=torch.float32)
        frac = torch.zeros(self.config.num_experts, device=x.device, dtype=torch.float32)
        for block in self.pre:
            x = block(x, cos, sin)
        for block in self.central:
            x, b, f = block(x, cos, sin)
            aux = aux + b
            frac = frac + f.float()
        for block in self.post:
            x = block(x, cos, sin)
        logits = F.linear(self.ln(x), self.emb.weight)
        if not return_stats:
            return logits, aux
        calls = self.config.moe_layers * self.config.loops
        return logits, aux, frac / calls


def parameter_counts(net):
    """Parámetros totales, activos únicos por token y ejecutados por token."""
    c = net.config
    width = c.hidden_size
    expert = 2 * width * c.moe_intermediate_size
    total = sum(p.numel() for p in net.parameters())
    inactive = c.moe_layers * (c.num_experts - 1) * expert
    active_unique = total - inactive
    ln_moe = width  # RMSNorm: solo peso
    router = width * c.num_experts + c.num_experts
    executed = active_unique + c.moe_layers * (c.loops - 1) * (ln_moe + router + 2 * expert)
    return {"total": total, "active_unique": active_unique, "executed": executed}


class MoELoopedForCausalLM(PreTrainedModel):
    config_class = MoELoopedConfig
    _supports_sdpa = True
    _tied_weights_keys = []

    def __init__(self, config):
        super().__init__(config)
        self.model = MoELoopedLM(config)

    def _init_weights(self, module):
        # MoELoopedLM ya inicializa sus pesos en su constructor.
        return

    def get_input_embeddings(self):
        return self.model.emb

    def get_output_embeddings(self):
        return self.model.emb

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Se requiere relleno a la derecha")
        logits, _ = self.model(input_ids)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[..., :-1, :].float().reshape(-1, logits.size(-1)),
                labels[..., 1:].reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logits)


MoELoopedConfig.register_for_auto_class()
MoELoopedForCausalLM.register_for_auto_class("AutoModelForCausalLM")
