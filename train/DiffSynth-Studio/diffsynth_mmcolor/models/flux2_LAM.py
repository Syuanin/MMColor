import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm_x = torch.mean(x**2, dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(norm_x + self.eps)
        return self.weight * x_normed

class TFBlock(nn.Module):
    def __init__(self, dim, num_heads, ff_expansion=1.3, dropout=0.0):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        ff_dim = int(dim * ff_expansion)
        self.ff_norm = RMSNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.SiLU(), 
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        h = self.attn_norm(x)
        attn_out, _ = self.attn(h, h, h)
        x = x + attn_out

        h = self.ff_norm(x)
        ff_out = self.ff(h)
        x = x + ff_out
        return x


class QueryLayerAttentionPooling(nn.Module):
    def __init__(self, in_dim=2560, out_dim=7680, num_layers=6, num_heads=20):
        super().__init__()
        self.in_dim = in_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_head = in_dim // num_heads 
        
        self.queries = nn.Parameter(torch.randn(1, 1, num_heads, self.d_head) * 0.02)
        
        self.k_proj = nn.Linear(in_dim, in_dim, bias=False)
        self.v_proj = nn.Linear(in_dim, in_dim, bias=False)
        
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        
        self.unify_heads = nn.Linear(in_dim, in_dim)
        
        self.expansion_proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(), 
            nn.Linear(out_dim, out_dim) 
        )

    def forward(self, x):
        B, L, N, D = x.shape
        
        K = self.k_proj(x).view(B, L, N, self.num_heads, self.d_head).permute(0, 1, 3, 2, 4)
        V = self.v_proj(x).view(B, L, N, self.num_heads, self.d_head).permute(0, 1, 3, 2, 4)
        
        Q = self.queries 
        
        Q = self.q_norm(Q)
        K = self.k_norm(K)
        
        attn_scores = torch.matmul(Q.unsqueeze(-2), K.transpose(-1, -2)) / (self.d_head ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        fused = torch.matmul(attn_weights, V).squeeze(-2) 
        
        fused = fused.reshape(B, L, D)
        fused = self.unify_heads(fused)
        
        out = self.expansion_proj(fused)
        return out


class UniFusionIdentityAdapter(nn.Module):
    def __init__(self, qwen_dim=2560, num_layers=6, flux_dim=7680, use_refiner=False):
        super().__init__()
        self.use_refiner = use_refiner
        
        self.lap_module = QueryLayerAttentionPooling(
            in_dim=qwen_dim, 
            out_dim=flux_dim, 
            num_layers=num_layers,
            num_heads=20
        )
        
        if self.use_refiner:
            self.refiner = nn.ModuleList([
                TFBlock(dim=flux_dim, num_heads=16) for _ in range(2)
            ])
        else:
            self.refiner = None

    def forward(self, stacked_states):
        x = stacked_states.permute(0, 2, 1, 3)
        
        x = self.lap_module(x)
        
        if self.use_refiner:
            for block in self.refiner:
                x = block(x)
                
        return x

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
