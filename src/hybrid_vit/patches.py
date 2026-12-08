# ======================= clasic patch embedding asper the original paper =======================
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768): # patch_size * patch_size * in_channels
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        # define Conv2d patch projection (kernel_size=patch_size, stride=patch_size), basically apply linear
        # P x P for each region of image, but since non-overlapping = conv with stride = filter size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        # project x -> flatten spatial dims -> transpose to (num_samples, num_patches, embed_dim)
        x = self.proj(x).flatten(2)
        x = x.transpose(1, 2)
        return x

#  ======================= tuning of embedding using hybrid approach of multiole conv layers  =======================
class HybridPatchEmbedding(nn.Module):
    def __init__(self, img_size=256, patch_size=16, in_channels=3, embed_dim=384):
        super().__init__()
        assert patch_size == 16, "This stem downsamples by 16x (four stride-2 stages)."
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        # 4 stages of stride-2 convs = 16x spatial reduction
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
    def forward(self, x):
        # (B, 3, 256, 256) -> (B, embed_dim, 16, 16) -> (B, 256, embed_dim)
        x = self.stem(x).flatten(2).transpose(1, 2)
        return x
