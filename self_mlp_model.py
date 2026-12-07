# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

import torch
from torch import nn

# ----- Submodules -----

class MLP(nn.Module):
    def __init__(self, dim, intermediate_dim, dropout=0.):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, intermediate_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(intermediate_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.mlp(x)

class T1(nn.Module):
    def forward(self, x):
        return torch.permute(x, (0, 2, 1))  # [B, C, T] ↔ [B, T, C]

class MixerLayer(nn.Module):
    def __init__(self, embedding_dim, num_tokens, token_intermediate_dim, channel_intermediate_dim, dropout=0.):
        super().__init__()
        self.token_mixer = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            T1(),
            MLP(num_tokens, token_intermediate_dim, dropout),
            T1()
        )
        self.channel_mixer = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            MLP(embedding_dim, channel_intermediate_dim, dropout)
        )

    def forward(self, x):
        x = x + self.token_mixer(x)    # Token mixing + skip connection
        x = x + self.channel_mixer(x)  # Channel mixing + skip connection
        return x

# ----- MLP-Mixer for Time Series -----

class MLPMixerTimeSeries(nn.Module):
    def __init__(self, num_tokens, in_channels, embedding_dim, num_classes,
                 depth, token_intermediate_dim, channel_intermediate_dim, dropout=0.):
        super().__init__()

        self.input_projection = nn.Linear(in_channels, embedding_dim)  # Maps features → embedding

        self.mixers = nn.ModuleList([
            MixerLayer(embedding_dim, num_tokens, token_intermediate_dim, channel_intermediate_dim, dropout)
            for _ in range(depth)
        ])

        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        # Input shape: [B, T, C] = [batch_size, 300, 9]
        x = self.input_projection(x)  # → [B, 300, embedding_dim]
        for mixer in self.mixers:
            x = mixer(x)
        x = self.layer_norm(x)
        x = x.mean(dim=1)  # Global average pooling over time
        return self.classifier(x)



X = torch.rand(300, 300, 9) # a batch of 64 samples with 1 channel 28*28 images

t1 = T1()                       # switches dimension "2" and "3"
t2 = T2()                       # flat the last 2 dimensions and switch dimension "2" and "3"
ml = MixerLayer(128, 49, 256, 256)

print("Inpput shape:                   ", X.shape)
# y1 = pe(X)
# print("Patch Embedding output shape:   ", y1.shape)
y2 = t2(x)
print("T2 transformation output shape: ", y2.shape)
y3 = t1(y2)
print("T1 transformation output shape: ", y3.shape)
y4 = t1(y3)
print("T1 transformation output shape: ", y4.shape)
y5 = ml(y4)
print("Mixer Layer output shape:       ", y5.shape)


model = MLPMixer(in_channels=in_channels, image_size=image_size, patch_size=2, num_classes=10,
                  embedding_dim=channel_dim, depth=depth, token_intermediate_dim=token_dim, channel_intermediate_dim=channel_dim).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)