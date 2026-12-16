import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g,   F_int, kernel_size=1),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l,   F_int, kernel_size=1),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1,     kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        if g1.shape != x1.shape:
            g1 = nn.functional.interpolate(
                g1, size=x1.shape[2:],
                mode='bilinear', align_corners=True
            )
        attention = self.psi(self.relu(g1 + x1))
        return x * attention


class UNetAttention(nn.Module):
    def __init__(self, in_ch: int = 15, out_ch: int = 13, transposed: bool = False):
        super().__init__()

        self.enc1 = ConvBlock(in_ch, 64)
        self.enc2 = ConvBlock(64,    128)
        self.enc3 = ConvBlock(128,   256)
        self.enc4 = ConvBlock(256,   512)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = ConvBlock(512, 1024)

        self.att4 = AttentionGate(F_g=512,  F_l=512,  F_int=256)
        self.att3 = AttentionGate(F_g=256,  F_l=256,  F_int=128)
        self.att2 = AttentionGate(F_g=128,  F_l=128,  F_int=64)
        self.att1 = AttentionGate(F_g=64,   F_l=64,   F_int=32)

        # The team's checkpoints use two decoders: ConvTranspose2d (keys up4.weight) or
        # bilinear Upsample + Conv2d (keys up4.1.weight). build_model() picks the right one.
        def up(inp: int, out: int) -> nn.Module:
            if transposed:
                return nn.ConvTranspose2d(inp, out, kernel_size=2, stride=2)
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(inp, out, kernel_size=3, padding=1),
            )

        self.up4 = up(1024, 512)
        self.dec4 = ConvBlock(1024, 512)

        self.up3 = up(512, 256)
        self.dec3 = ConvBlock(512, 256)

        self.up2 = up(256, 128)
        self.dec2 = ConvBlock(256, 128)

        self.up1 = up(128, 64)
        self.dec1 = ConvBlock(128, 64)

        self.out = nn.Conv2d(64, out_ch, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def features(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        e4 = self.att4(g=d4, x=e4)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        e3 = self.att3(g=d3, x=e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        e2 = self.att2(g=d2, x=e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        e1 = self.att1(g=d1, x=e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return d1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.out(self.features(x)))


class TemporalUNet(UNetAttention):
    """Optional temporal model: prior + gate * (cloudy - prior) + change.

    Input = 15 bands + last clear S2 (13). An all-zero prior switches to the direct head.
    """
    def __init__(self, out_ch: int = 13):
        super().__init__(in_ch=15 + out_ch, out_ch=out_ch)
        self.change = nn.Conv2d(64, out_ch, kernel_size=1)
        self.gate = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prior = x[:, 15:]
        features = self.features(x)
        has_prior = (prior.abs().amax((1, 2, 3), keepdim=True) > 0).float()
        direct = self.sigmoid(self.out(features))
        gate = self.sigmoid(self.gate(features))
        temporal = prior + gate * (x[:, 2:15] - prior) + self.change(features)
        return (has_prior * temporal + (1 - has_prior) * direct).clamp(0, 1)


def build_model(state_dict) -> UNetAttention:
    """Build the network a checkpoint was trained with and load every layer, or raise."""
    state = {k.replace('.up.1.', '.1.'): v for k, v in state_dict.items()}   # older training code wrapped the decoder
    out_ch = state['out.weight'].shape[0]
    if 'change.weight' in state:
        model = TemporalUNet(out_ch)
    else:
        model = UNetAttention(state['enc1.block.0.weight'].shape[1], out_ch, transposed='up4.weight' in state)
    model.load_state_dict(state, strict=True)
    return model
