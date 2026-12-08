class VisionTransformerModel(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=11,
        embed_dim=768,
        depth=6, # number of  blocks
        num_heads=6,
        mlp_ratio=4.0,
        drop_rate=0.2,
    ):
        super().__init__()
        # instantiate PatchEmbedding and get num_patches
        self.patch_embed = HybridPatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # create learnable cls_token (1, 1, embed_dim), pos_embed (1, num_patches + 1, embed_dim), and pos_drop
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(drop_rate)

        # create nn.ModuleList of TransformerEncoderBlock layers
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
            )
            for _ in range(depth)
        ])

        # define final LayerNorm and classification head Linear(embed_dim, num_classes)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # initialize weights (e.g. truncated normal for pos_embed/cls_token/Linear, ones/zeros for LayerNorm)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            nn.init.zeros_(m.bias)
        # ======================================== REVISE

    def forward(self, x):
        n_samples = x.shape[0]
        # embed patches -> prepend expanded cls_token -> add pos_embed -> apply pos_drop
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(n_samples, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        # pass token sequence through each encoder block
        for block in self.blocks:
            x = block(x)

        # apply final norm, extract cls token at index 0, and return head logits
        x = self.norm(x)
        cls_out = x[:, 0]
        return self.head(cls_out)
