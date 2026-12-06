"""Model code for the SurfaceGuard AI demo.

This is the same network code as in my Kaggle training notebooks. It must stay exactly the
same, otherwise the saved weights (.pt files) will not load: every layer name and shape has
to match what was saved during training.

Network = U-Net with a pretrained encoder + a small "is this defect present?" head.
The final models (3c and 3d) use an EfficientNet-B1 encoder and run at 1.5x input resolution.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

H, W = 128, 800   # every image in the competition is 128 pixels high and 800 wide


# ================================ encoders ================================
# The encoder reads the image and produces feature maps at 5 scales
# (1/2, 1/4, 1/8, 1/16 and 1/32 of the input size). The decoder later uses all of them.

def _load_tv(name, pretrained):
    """Get a backbone from torchvision, with ImageNet weights if pretrained=True.
    In the app pretrained is False, because the trained weights come from my .pt file."""
    import torchvision
    fn = getattr(torchvision.models, name)
    if pretrained:
        try:
            return fn(weights="DEFAULT"), "imagenet"
        except Exception as e:
            print(f"WARNING: could not download pretrained {name} ({type(e).__name__}). "
                  f"Using RANDOM init - turn Internet ON in the notebook settings for transfer learning!")
    return fn(weights=None), "random"


class ResNetEncoder(nn.Module):
    """ResNet encoder (used by Model 2). Kept here because build_net() can create either encoder.
    Returns feature maps at strides 2, 4, 8, 16, 32."""
    def __init__(self, name="resnet34", pretrained=True):
        super().__init__()
        m, self.weights_status = _load_tv(name, pretrained)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)    # first conv: 1/2 size
        self.pool = m.maxpool
        self.l1, self.l2, self.l3, self.l4 = m.layer1, m.layer2, m.layer3, m.layer4
        self.channels = [64, 64, 128, 256, 512] if name in ("resnet18", "resnet34") else [64, 256, 512, 1024, 2048]

    def forward(self, x):
        f2 = self.stem(x)               # 1/2
        f4 = self.l1(self.pool(f2))     # 1/4
        f8 = self.l2(f4)                # 1/8
        f16 = self.l3(f8)               # 1/16
        f32 = self.l4(f16)              # 1/32 (deepest, most "semantic" features)
        return [f2, f4, f8, f16, f32]


class FeaturesEncoder(nn.Module):
    """EfficientNet-B1 encoder (Models 3, 3b, 3c, 3d, 3e).

    torchvision's EfficientNet is a list of blocks (`.features`). Instead of hard-coding which
    block gives which size, I pass one dummy image through it and record the last block at each
    scale (1/2 ... 1/32) and its number of channels. For B1 this gives 16, 24, 40, 112, 320 channels."""
    def __init__(self, name="efficientnet_b1", pretrained=True, drop_last=True):
        super().__init__()
        m, self.weights_status = _load_tv(name, pretrained)
        feats = list(m.features.children())
        if drop_last:
            feats = feats[:-1]                       # drop the last 1280-channel conv (only needed for classification)
        self.features = nn.ModuleList(feats)
        self.eval()
        taps = {}                                    # scale -> (block index, channels)
        with torch.no_grad():
            x = torch.zeros(1, 3, H, W)              # dummy image, only to measure the shapes
            for i, f in enumerate(self.features):
                x = f(x)
                taps[H // x.shape[-2]] = (i, int(x.shape[1]))
        strides = [2, 4, 8, 16, 32]
        assert all(s in taps for s in strides), f"unexpected strides found: {sorted(taps)}"
        self.tap_idx = [taps[s][0] for s in strides]     # which blocks to take outputs from
        self.channels = [taps[s][1] for s in strides]    # their channel counts (used by the decoder)

    def forward(self, x):
        out = {}
        for i, f in enumerate(self.features):
            x = f(x)
            if i in self.tap_idx:        # keep the output at each of the 5 scales
                out[i] = x
        return [out[i] for i in self.tap_idx]


# ================================ decoder + heads ================================
class DecoderBlock(nn.Module):
    """One decoder step: upsample the deeper features to the size of the skip connection,
    join them (concatenate), then two Conv-BN-ReLU layers."""
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], 1))   # skip connection brings back fine detail


class UNetCls(nn.Module):
    """U-Net with a pluggable encoder + an image-level 'defect present' head.

    Input : image batch [B, 3, 128, 800] with values in 0..1
    Output: segmentation logits [B, 4, 128, 800]  (one mask per defect class)
            presence logits     [B, 4]            (is each defect class in the image at all?)"""
    def __init__(self, encoder, input_scale=1, dec=(256, 128, 64, 32), n_classes=4):
        super().__init__()
        self.encoder, self.input_scale = encoder, input_scale
        # ImageNet mean/std, because the encoder was pretrained on ImageNet
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        c2, c4, c8, c16, c32 = encoder.channels
        # decoder: go back up from 1/32 to 1/2, using the encoder map of the same size each time
        self.up16 = DecoderBlock(c32, c16, dec[0])
        self.up8 = DecoderBlock(dec[0], c8, dec[1])
        self.up4 = DecoderBlock(dec[1], c4, dec[2])
        self.up2 = DecoderBlock(dec[2], c2, dec[3])
        # segmentation head: 4 output channels = 4 defect masks
        self.head = nn.Sequential(nn.Conv2d(dec[3], 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
                                  nn.ReLU(inplace=True), nn.Conv2d(32, n_classes, 1))
        # presence head: average + max pooled deepest features -> 4 numbers
        self.cls_drop, self.cls_fc = nn.Dropout(0.2), nn.Linear(2 * c32, n_classes)

    def forward(self, x):
        size = x.shape[-2:]
        x = (x - self.mean) / self.std
        if self.input_scale != 1:
            # Models 3c/3d: enlarge the image 1.5x (128x800 -> 192x1200) so small, thin
            # defects cover more pixels inside the network
            x = F.interpolate(x, scale_factor=self.input_scale, mode="bilinear", align_corners=False)
        f2, f4, f8, f16, f32 = self.encoder(x)
        d = self.up16(f32, f16)
        d = self.up8(d, f8)
        d = self.up4(d, f4)
        d = self.up2(d, f2)
        d = F.interpolate(d, size=size, mode="bilinear", align_corners=False)   # back to 128x800
        seg = self.head(d)
        v = torch.cat([f32.mean((2, 3)), f32.amax((2, 3))], 1)
        return seg, self.cls_fc(self.cls_drop(v))


def build_net(cfg, pretrained=None):
    """Create the network described by a config dict (encoder name + input_scale).
    The config is saved inside each checkpoint, so the app rebuilds exactly the trained model."""
    pre = cfg["pretrained"] if pretrained is None else pretrained
    enc = ResNetEncoder(cfg["encoder"], pre) if cfg["encoder"].startswith("resnet") else FeaturesEncoder(cfg["encoder"], pre)
    net = UNetCls(enc, cfg["input_scale"])
    net.weights_status = enc.weights_status
    return net
