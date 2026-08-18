import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )

    def forward(self, x):
        return x + self.block(x)


class ChipTruth(nn.Module):
    """
    ChipTruth
    Evidence-Aware AI Restoration for Degraded
    Semiconductor Inspection Images.
    """

    def __init__(self, in_channels=1, features=48, num_blocks=8):
        super().__init__()

        # Feature extraction
        self.head = nn.Conv2d(
            in_channels,
            features,
            kernel_size=3,
            padding=1
        )

        # Restoration backbone
        blocks = [
            ResidualBlock(features)
            for _ in range(num_blocks)
        ]

        self.body = nn.Sequential(*blocks)

        # Feature refinement
        self.refine = nn.Sequential(
            nn.Conv2d(features, features, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        # Restored grayscale image
        self.restore_head = nn.Conv2d(
            features,
            1,
            kernel_size=3,
            padding=1
        )

        # Evidence / confidence map
        self.evidence_head = nn.Sequential(
            nn.Conv2d(features, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.head(x)

        residual = self.body(features)

        features = features + residual

        features = self.refine(features)

        # Residual restoration
        restoration = self.restore_head(features)

        restored = x + restoration

        # Keep image values between 0 and 1
        restored = torch.clamp(restored, 0.0, 1.0)

        # Evidence/confidence map
        evidence = self.evidence_head(features)

        return restored, evidence


def build_model():
    """
    Create ChipTruth model.
    """
    return ChipTruth(
        in_channels=1,
        features=48,
        num_blocks=8
    )


if __name__ == "__main__":
    model = build_model()

    dummy = torch.rand(1, 1, 256, 256)

    restored, evidence = model(dummy)

    print("ChipTruth model test successful")
    print("Input shape:     ", dummy.shape)
    print("Restored shape:  ", restored.shape)
    print("Evidence shape:  ", evidence.shape)
    print(
        "Parameters:      ",
        sum(p.numel() for p in model.parameters())
    )
