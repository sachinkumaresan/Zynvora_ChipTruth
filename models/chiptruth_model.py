import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            )
        )

    def forward(self, x):
        return x + self.block(x)


class ChipTruth(nn.Module):

    def __init__(
        self,
        in_channels=1,
        features=48,
        num_blocks=8
    ):
        super().__init__()

        # Feature extraction
        self.head = nn.Conv2d(
            in_channels,
            features,
            kernel_size=3,
            padding=1
        )

        # Deep restoration body
        self.body = nn.Sequential(
            *[
                ResidualBlock(features)
                for _ in range(num_blocks)
            ]
        )

        self.refine = nn.Sequential(
            nn.Conv2d(
                features,
                features,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True)
        )

        # 2x Super Resolution
        self.upscale = nn.Sequential(
            nn.Conv2d(
                features,
                features * 4,
                kernel_size=3,
                padding=1
            ),

            nn.PixelShuffle(2),

            nn.ReLU(inplace=True)
        )

        # Final restored grayscale image
        self.restore_head = nn.Conv2d(
            features,
            1,
            kernel_size=3,
            padding=1
        )

        # Evidence / confidence map
        self.evidence_head = nn.Sequential(
            nn.Conv2d(
                features,
                16,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                16,
                1,
                kernel_size=3,
                padding=1
            ),

            nn.Sigmoid()
        )

    def forward(self, x):

        # Feature extraction
        features = self.head(x)

        # Residual restoration
        residual = self.body(features)

        features = features + residual

        # Refinement
        features = self.refine(features)

        # --------------------------------------------------
        # Always perform 2x super-resolution
        #
        # 128x128  -> 256x256
        # 256x256  -> 512x512
        # --------------------------------------------------

        up_features = self.upscale(features)

        restored = self.restore_head(
            up_features
        )

        evidence = self.evidence_head(
            up_features
        )

        restored = torch.clamp(
            restored,
            0.0,
            1.0
        )

        evidence = torch.clamp(
            evidence,
            0.0,
            1.0
        )

        return restored, evidence


def build_model():
    return ChipTruth(
        in_channels=1,
        features=48,
        num_blocks=8
    )
