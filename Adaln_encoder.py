import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_cos_sin(pos, dim, base=10000.0):
    """Rotary position tables for token positions pos [L] (float) -> cos, sin [L, dim // 2]."""
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim))
    ang = pos.float().unsqueeze(-1) * inv
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, rope):
    """Rotate channel pairs of x [B, H, L, D] by the positions behind rope = (cos, sin), each [L, D // 2]."""
    cos, sin = rope
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class AdaLN_Block(nn.Module):
    def __init__(self, model_dim, n_heads, cond_dim, ff_size, dropout=0.1):
        super().__init__()
        # self-attention
        self.attn = nn.MultiheadAttention(model_dim, n_heads, dropout=dropout, batch_first=True)
        
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, ff_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_size, model_dim),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(model_dim, elementwise_affine=False)
        
        # AdaLN 投影層：將 cond 映射成 4 個參數 (gamma_1, beta_1, gamma_2, beta_2)
        self.adaln_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, model_dim * 6)
        )

        nn.init.normal_(self.adaln_proj[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.adaln_proj[-1].bias)

    def rope_attention(self, x, padding_mask, rope):
        """Self-attention with the same weights as self.attn, rotary positions applied to queries and keys."""
        B, L, D = x.shape
        H = self.attn.num_heads
        q, k, v = F.linear(x, self.attn.in_proj_weight, self.attn.in_proj_bias).view(B, L, 3, H, D // H).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, rope), apply_rope(k, rope)
        keep = None if padding_mask is None else (~padding_mask.bool()).view(B, 1, 1, L)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=keep,
                                             dropout_p=self.attn.dropout if self.training else 0.0)
        return self.attn.out_proj(out.transpose(1, 2).reshape(B, L, D))

    def forward(self, input, cond, padding_mask, rope=None):
        # input = [B, L, D]
        # genearted nomalization factor: beta & gemma
        scale_shift = self.adaln_proj(cond)
        gamma_1, beta_1, gamma_2, beta_2,alpha_1, alpha_2 = scale_shift.chunk(6, dim=-1)
        
        # Self-Attention
        input_norm = self.norm1(input)
        input_modulated = input_norm * (1 + gamma_1) + beta_1 
        
        if rope is not None:
            attn_out = self.rope_attention(input_modulated, padding_mask, rope)
        else:
            attn_out, _ = self.attn(query=input_modulated, 
                                    key=input_modulated, 
                                    value=input_modulated, 
                                    key_padding_mask=padding_mask,
                                    need_weights=False)
        input = input + alpha_1 * attn_out
        
        #  Feed Forward
        input_norm2 = self.norm2(input)
        input_modulated2 = input_norm2 * (1 + gamma_2) + beta_2
        
        ffn_out = self.ffn(input_modulated2)
        output = input + alpha_2 * ffn_out
        
        return output


class AdaLN_ControlBranch(nn.Module):
    # ControlNet-style trainable copy: reads (main input + aligned source canvas),
    # returns per-layer residuals, each through its own zero-init linear (zero-conv)
    def __init__(self, model_dim, n_heads, cond_dim, ff_size, n_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([AdaLN_Block(model_dim, n_heads, cond_dim, ff_size, dropout) for _ in range(n_layers)])
        self.zero_in = nn.Linear(model_dim, model_dim)
        self.zero_projs = nn.ModuleList([nn.Linear(model_dim, model_dim) for _ in range(n_layers)])
        self.init_zero_layers()

    def init_zero_layers(self):
        # zero connections: injection starts silent, main branch untouched at step 0
        nn.init.zeros_(self.zero_in.weight)
        nn.init.zeros_(self.zero_in.bias)
        for proj in self.zero_projs:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    def forward(self, x, control, cond, padding_mask=None, return_hiddens=False, rope=None):
        c = x + self.zero_in(control)
        residuals = []
        hiddens = []
        for layer, zero_proj in zip(self.layers, self.zero_projs):
            c = layer(c, cond, padding_mask, rope=rope)
            residuals.append(zero_proj(c))
            hiddens.append(c)
        if return_hiddens:
            return residuals, hiddens
        return residuals   # [r_1 ... r_L], depth-matched to the main blocks


class AdaLN_Encoder(nn.Module):
    def __init__(self, model_dim, n_heads, cond_dim, ff_size, n_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([AdaLN_Block(model_dim, n_heads, cond_dim, ff_size, dropout) for _ in range(n_layers)])
        
        # DiT 標準架構
        self.final_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.final_adaln_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim,model_dim * 2) # 最後只需要一組 gamma 和 beta (No FFN)
        )

        nn.init.normal_(self.final_adaln_proj[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.final_adaln_proj[-1].bias)

    def forward(self, x, cond, padding_mask=None, control_residuals=None, control_gate=None,
                delta_residuals=None, delta_gate=None, rope=None):
        """
        x: [B, L, model_dim] -> 純動作特徵 (masked_motion_tokens)
        cond: [B, L, cond_dim] -> 融合後的 Text+Video 條件特徵 (cond_fused)
        control_residuals: per-layer residuals from AdaLN_ControlBranch (ControlNet-style injection)
        control_gate: [B, 1, 1], 1 for edit samples, 0 keeps gen samples structurally untouched
        """
        for i, layer in enumerate(self.layers):
            x = layer(x, cond, padding_mask, rope=rope)
            if control_residuals is not None:
                r = control_residuals[i]
                if control_gate is not None:
                    r = r * control_gate
                x = x + r
            if delta_residuals is not None:
                r = delta_residuals[i]
                if delta_gate is not None:
                    r = r * delta_gate
                x = x + r
            
        # final normalize - without feed forward
        gamma_f, beta_f = self.final_adaln_proj(cond).chunk(2, dim=-1)
        x = self.final_norm(x)
        x = x * (1 + gamma_f) + beta_f
        
        return x


class ModalityPath(nn.Module):
    """One modality's own weights in a joint-attention block (MM-DiT; MotionLab's "modality path"): adaLN
    modulation, QKV and output projections, FFN. pre_only: the last block's context paths only feed keys and values
    (their outputs are not used), so they have no output projection or FFN."""

    def __init__(self, model_dim, cond_dim, ff_size, dropout=0.1, pre_only=False):
        super().__init__()
        self.pre_only = pre_only
        self.norm1 = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.qkv = nn.Linear(model_dim, model_dim * 3)
        self.adaln_proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, model_dim * (2 if pre_only else 6)))
        if not pre_only:
            self.out_proj = nn.Linear(model_dim, model_dim)
            self.norm2 = nn.LayerNorm(model_dim, elementwise_affine=False)
            self.ffn = nn.Sequential(
                nn.Linear(model_dim, ff_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ff_size, model_dim),
                nn.Dropout(dropout),
            )

    def init_zero(self):
        # adaLN-Zero: every gate starts at 0, so each block starts as the identity
        nn.init.zeros_(self.adaln_proj[-1].weight)
        nn.init.zeros_(self.adaln_proj[-1].bias)

    def pre(self, x, cond, n_heads, rope):
        """Modulate, project to q, k, v [B, H, L, Dh] (rotary positions if rope); return them and the FFN modulation."""
        mods = self.adaln_proj(cond).chunk(2 if self.pre_only else 6, dim=-1)
        h = self.norm1(x) * (1 + mods[0]) + mods[1]
        B, L, D = x.shape
        q, k, v = self.qkv(h).view(B, L, 3, n_heads, D // n_heads).permute(2, 0, 3, 1, 4)
        if rope is not None:
            q, k = apply_rope(q, rope), apply_rope(k, rope)
        return q, k, v, mods[2:]

    def post(self, x, attn_out, mods):
        gamma_2, beta_2, alpha_1, alpha_2 = mods
        x = x + alpha_1 * self.out_proj(attn_out)
        return x + alpha_2 * self.ffn(self.norm2(x) * (1 + gamma_2) + beta_2)


class JointAdaLN_Block(nn.Module):
    """Joint attention over [target, source, text] tokens (MotionLab's MotionFlow Transformer block, after MM-DiT):
    each modality has its own path; their q, k, v are concatenated, attended together, and split back."""

    def __init__(self, model_dim, n_heads, cond_dim, ff_size, dropout=0.1, n_context=2, last=False):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.last = last
        self.target = ModalityPath(model_dim, cond_dim, ff_size, dropout)
        self.context = nn.ModuleList([ModalityPath(model_dim, cond_dim, ff_size, dropout, pre_only=last)
                                      for _ in range(n_context)])

    def init_zero(self):
        self.target.init_zero()
        for path in self.context:
            path.init_zero()

    def forward(self, x, contexts, cond, context_cond, keep, rope=None, context_ropes=None):
        """x [B, Lx, D] target tokens, AdaLN condition cond [B, Lx or 1, D]; contexts: list of [B, Li, D], one per
        context path, all modulated by context_cond [B, 1, D]; keep [B, Lx + sum Li] bool, True = real token;
        rope / context_ropes: rotary tables for the target / each context (None = no rotation, e.g. text)."""
        context_ropes = context_ropes or [None] * len(contexts)
        q, k, v, mods = self.target.pre(x, cond, self.n_heads, rope)
        qs, ks, vs, cmods = [q], [k], [v], []
        for path, c, r in zip(self.context, contexts, context_ropes):
            cq, ck, cv, cm = path.pre(c, context_cond, self.n_heads, r)
            qs.append(cq)
            ks.append(ck)
            vs.append(cv)
            cmods.append(cm)
        B, Lx, D = x.shape
        # the last block only needs the target's outputs
        query = q if self.last else torch.cat(qs, dim=2)
        out = F.scaled_dot_product_attention(query, torch.cat(ks, dim=2), torch.cat(vs, dim=2),
                                             attn_mask=keep.bool().view(B, 1, 1, -1),
                                             dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, -1, D)
        x = self.target.post(x, out[:, :Lx], mods)
        if self.last:
            return x, contexts
        new_contexts, start = [], Lx
        for path, c, cm in zip(self.context, contexts, cmods):
            new_contexts.append(path.post(c, out[:, start:start + c.shape[1]], cm))
            start += c.shape[1]
        return x, new_contexts


class JointAdaLN_Encoder(nn.Module):
    """Drop-in for AdaLN_Encoder whose blocks attend jointly to the source and text tokens at every layer, instead of
    seeing them only through the cross attention in front of the stack. Control / delta residuals are added to the
    target stream after each block, as in AdaLN_Encoder."""

    def __init__(self, model_dim, n_heads, cond_dim, ff_size, n_layers, dropout=0.1, n_context=2):
        super().__init__()
        self.layers = nn.ModuleList([JointAdaLN_Block(model_dim, n_heads, cond_dim, ff_size, dropout, n_context,
                                                      last=(i == n_layers - 1)) for i in range(n_layers)])
        self.final_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.final_adaln_proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, model_dim * 2))

    def init_zero(self):
        for block in self.layers:
            block.init_zero()
        nn.init.zeros_(self.final_adaln_proj[-1].weight)
        nn.init.zeros_(self.final_adaln_proj[-1].bias)

    def forward(self, x, cond, padding_mask=None, control_residuals=None, control_gate=None,
                delta_residuals=None, delta_gate=None, rope=None,
                contexts=None, context_keep=None, context_cond=None, context_ropes=None):
        """As AdaLN_Encoder.forward, plus contexts (list of [B, Li, D]), context_keep (list of [B, Li] bool, True =
        real token), context_cond ([B, 1, D], modulates the context paths) and context_ropes (per context)."""
        B, Lx, _ = x.shape
        x_keep = torch.ones(B, Lx, dtype=torch.bool, device=x.device) if padding_mask is None else ~padding_mask.bool()
        keep = torch.cat([x_keep] + [k.bool() for k in context_keep], dim=1)
        for i, layer in enumerate(self.layers):
            x, contexts = layer(x, contexts, cond, context_cond, keep, rope=rope, context_ropes=context_ropes)
            if control_residuals is not None:
                r = control_residuals[i]
                if control_gate is not None:
                    r = r * control_gate
                x = x + r
            if delta_residuals is not None:
                r = delta_residuals[i]
                if delta_gate is not None:
                    r = r * delta_gate
                x = x + r
        gamma_f, beta_f = self.final_adaln_proj(cond).chunk(2, dim=-1)
        return self.final_norm(x) * (1 + gamma_f) + beta_f
