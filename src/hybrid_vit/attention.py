class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim=768, num_heads=6, attn_drop=0.2, proj_drop=0.2):
        super().__init__()
        # verify embed_dim is divisible by num_heads and set num_heads, head_dim, scale
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # define qkv linear layer, attention dropout, output projection linear, and proj dropout
        self.qkv = nn.Linear(embed_dim, embed_dim*3, bias=False)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        n_samples, n_tokens, dim = x.shape
        # project x to qkv, reshape into (3, n_samples, num_heads, N, head_dim), and unpack q, k, v
        qkv = self.qkv(x).reshape(n_samples, n_tokens, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # compute scaled attention scores, softmax probabilities, and apply attn_drop
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_drop(attn_probs)

        # weight v by attn_probs, merge heads back to (B, N, D), apply proj and proj_drop
        out = (attn_probs @ v).transpose(1, 2).reshape(n_samples, n_tokens, dim)
        out = self.proj_drop(self.proj(out))
        return out


class MLPBlock(nn.Module):
    def __init__(self, embed_dim=768, mlp_ratio=4.0, drop=0.2):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        # define fc1, activation (e.g. GELU), drop1, fc2, and drop2
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        # pass x through fc1 -> act -> drop1 -> fc2 -> drop2
        x = self.drop1(self.act(self.fc1(x)))
        x = self.drop2(self.fc2(x))
        return x


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim=768, num_heads=6, mlp_ratio=4.0, drop=0.2):
        super().__init__()
        # define norm1, attn, norm2, and mlp
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention (
            embed_dim=embed_dim, num_heads=num_heads, attn_drop=drop, proj_drop=drop
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLPBlock(embed_dim=embed_dim, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
