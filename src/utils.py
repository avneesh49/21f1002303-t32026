"""Shared building blocks: data loading, RLE, dataset, models, metric, post-processing, loss, EMA, validation.

Importing this module locates the competition data (DATA_ROOT, default /kaggle/input) and builds the
train/validation split (stratified by defect combination, seed 42 -> 9114 / 2279 images).
"""
from config import *  # noqa: F401,F403  (settings, CFG, device, set_seed, ...)

# ============================================================ 1. DATA: RLE, files, split, dataset, loaders
# ---------------------------------------------------------------- RLE (column-major, 1-based)
def rle_decode(rle, shape=(H, W)):
    n = shape[0] * shape[1]
    flat = np.zeros(n, dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        v = np.array(rle.split(), dtype=np.int64)
        if len(v) % 2:
            raise ValueError("RLE must contain start/length pairs")
        for s, l in zip(v[0::2] - 1, v[1::2]):
            if s < 0 or l < 0 or s + l > n:
                raise ValueError(f"RLE run out of bounds: start={s + 1}, length={l}")
            flat[s:s + l] = 1
    return flat.reshape(shape, order="F")


def rle_encode(mask):
    px = np.concatenate([[0], np.asarray(mask).astype(np.uint8).flatten(order="F"), [0]])
    runs = np.where(px[1:] != px[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(map(str, runs))


def is_nonempty(x):
    return isinstance(x, str) and len(x.strip()) > 0


# ---------------------------------------------------------------- locate files
def find_csv(name, required_cols):
    for cand in sorted(DATA_ROOT.rglob(name)):
        try:
            if set(required_cols).issubset(pd.read_csv(cand, nrows=0).columns):
                return cand
        except Exception:
            continue
    raise FileNotFoundError(f"{name} not found under {DATA_ROOT}")


TRAIN_CSV = find_csv("train.csv", ["image_id", "defect_type", "mask_rle"])
SAMPLE_CSV = find_csv("sample_submission.csv", ["ID", "image_id", "defect_type", "mask_rle"])
IMAGE_PATHS = {}
for p in DATA_ROOT.rglob("*"):
    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        IMAGE_PATHS.setdefault(p.stem, p)
print("train.csv:", TRAIN_CSV, "| images indexed:", len(IMAGE_PATHS))

df = pd.read_csv(TRAIN_CSV, dtype={"image_id": str})
sample_df = pd.read_csv(SAMPLE_CSV, dtype={"image_id": str}, keep_default_na=False)
wide = (df.pivot(index="image_id", columns="defect_type", values="mask_rle")
        .reindex(columns=CLASSES).sort_index())
wide.index = wide.index.astype(str)
presence = wide.apply(lambda col: col.map(is_nonempty)).astype(int)

# ---------------------------------------------------------------- SAME split as Model 1 (seed 42, stratified by class combination)
combo = presence.apply(lambda r: "+".join([c for c in CLASSES if r[c] == 1]) or "clean", axis=1)
vc = combo.value_counts()
strata = combo.map(lambda v: v if vc[v] >= 2 else "rare_other")
all_ids = wide.index.to_numpy()
try:
    tr_ids, va_ids = train_test_split(all_ids, test_size=CFG["val_fraction"], random_state=CFG["split_seed"],
                                      stratify=strata.loc[all_ids])
except ValueError as e:
    print("stratified split failed:", e)
    tr_ids, va_ids = train_test_split(all_ids, test_size=CFG["val_fraction"], random_state=CFG["split_seed"], shuffle=True)
tr_ids, va_ids = list(map(str, tr_ids)), list(map(str, va_ids))
if DEBUG:
    tr_ids, va_ids = tr_ids[:160], va_ids[:96]
VAL_HASH = hashlib.md5(",".join(sorted(va_ids)).encode()).hexdigest()[:12]
test_ids = list(dict.fromkeys(sample_df["image_id"].tolist()))
missing = [i for i in tr_ids + va_ids + test_ids if i not in IMAGE_PATHS]
assert not missing, f"{len(missing)} images missing, e.g. {missing[:5]}"
print(f"train {len(tr_ids)} | validation {len(va_ids)} (hash {VAL_HASH}) | test {len(test_ids)}")
if not DEBUG and (len(tr_ids), len(va_ids)) != (9114, 2279):
    print("WARNING: split sizes differ from Model 1 (9114 / 2279) - results are not directly comparable.")
print("validation positives per class:", presence.loc[va_ids].sum().to_dict())


def build_gt(ids):
    rles = wide.loc[list(ids), CLASSES].to_numpy(dtype=object)
    out = np.zeros((len(ids), len(CLASSES), H, W), dtype=bool)
    for i in range(len(ids)):
        for j in range(len(CLASSES)):
            out[i, j] = rle_decode(rles[i, j]).astype(bool)
    return out


# ---------------------------------------------------------------- dataset
class SegDataset(Dataset):
    """x: float image [3,H,W] in [0,1] (the network normalises internally). y: masks [4,H,W]."""
    def __init__(self, ids, with_masks=True, augment=False):
        self.ids = [str(i) for i in ids]
        self.paths = [IMAGE_PATHS[i] for i in self.ids]
        self.rles = wide.loc[self.ids, CLASSES].to_numpy(dtype=object) if with_masks else None
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = cv2.imread(str(self.paths[i]), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read {self.paths[i]}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
        if self.rles is None:
            masks = np.zeros((len(CLASSES), H, W), dtype=np.float32)
        else:
            masks = np.stack([rle_decode(self.rles[i, j]) for j in range(len(CLASSES))]).astype(np.float32)
        if self.augment:
            if random.random() < 0.5:
                img, masks = img[:, ::-1], masks[:, :, ::-1]
            if random.random() < 0.5:
                img, masks = img[::-1], masks[:, ::-1]
            img = np.clip((img - 0.5) * random.uniform(0.90, 1.10) + 0.5 + random.uniform(-0.04, 0.04), 0.0, 1.0)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()
        y = torch.from_numpy(np.ascontiguousarray(masks)).float()
        return x, y


# ---------------------------------------------------------------- class imbalance: mild image sampler + pixel pos_weight
train_presence = presence.loc[tr_ids].to_numpy(dtype=np.float32)
boost = np.sqrt(len(tr_ids) / np.maximum(train_presence.sum(0), 1.0))
sample_weights = np.ones(len(tr_ids))
for k, row in enumerate(train_presence):
    act = np.where(row > 0)[0]
    if len(act):
        sample_weights[k] += float(np.mean(boost[act] - 1.0))
sample_weights = np.clip(sample_weights, 1.0, CFG["sampler_max_weight"])


def rle_area(rle):
    return int(np.array(rle.split(), dtype=np.int64)[1::2].sum()) if is_nonempty(rle) else 0


pos_px = np.array([sum(rle_area(v) for v in wide.loc[tr_ids, c].tolist()) for c in CLASSES], dtype=np.float64)
neg_px = len(tr_ids) * NPIX - pos_px
pos_weight_np = np.clip(np.sqrt(neg_px / np.maximum(pos_px, 1.0)), 1.0, CFG["pos_weight_cap"])
pos_weight = torch.tensor(pos_weight_np, dtype=torch.float32, device=device).view(1, 4, 1, 1)
print("pixel pos_weight per class:", np.round(pos_weight_np, 2))


def make_loaders(cfg):
    sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double),
                                    num_samples=len(tr_ids), replacement=True)
    kw = dict(num_workers=cfg["num_workers"], pin_memory=AMP)
    train_loader = DataLoader(SegDataset(tr_ids, True, True), batch_size=cfg["batch_size"], sampler=sampler,
                              drop_last=True, **kw)
    valid_loader = DataLoader(SegDataset(va_ids, True, False), batch_size=cfg["batch_size"], shuffle=False, **kw)
    return train_loader, valid_loader


def make_test_loader(ids, cfg):
    return DataLoader(SegDataset(ids, False, False), batch_size=cfg["batch_size"], shuffle=False,
                      num_workers=cfg["num_workers"], pin_memory=AMP)


# ============================================================ 2. MODELS
# ================================ encoders ================================
def _load_tv(name, pretrained):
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
    """Returns feature maps at strides 2, 4, 8, 16, 32."""
    def __init__(self, name="resnet34", pretrained=True):
        super().__init__()
        m, self.weights_status = _load_tv(name, pretrained)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)
        self.pool = m.maxpool
        self.l1, self.l2, self.l3, self.l4 = m.layer1, m.layer2, m.layer3, m.layer4
        self.channels = [64, 64, 128, 256, 512] if name in ("resnet18", "resnet34") else [64, 256, 512, 1024, 2048]

    def forward(self, x):
        f2 = self.stem(x)
        f4 = self.l1(self.pool(f2))
        f8 = self.l2(f4)
        f16 = self.l3(f8)
        f32 = self.l4(f16)
        return [f2, f4, f8, f16, f32]


class FeaturesEncoder(nn.Module):
    """Any torchvision net with `.features` (EfficientNet, MobileNet, ...). The last feature map at each
    stride 2/4/8/16/32 is found automatically with a dummy pass, so no channel numbers are hard-coded."""
    def __init__(self, name="efficientnet_b1", pretrained=True, drop_last=True):
        super().__init__()
        m, self.weights_status = _load_tv(name, pretrained)
        feats = list(m.features.children())
        if drop_last:
            feats = feats[:-1]                       # drop the 1280-channel classification conv
        self.features = nn.ModuleList(feats)
        self.eval()
        taps = {}
        with torch.no_grad():
            x = torch.zeros(1, 3, H, W)
            for i, f in enumerate(self.features):
                x = f(x)
                taps[H // x.shape[-2]] = (i, int(x.shape[1]))
        strides = [2, 4, 8, 16, 32]
        assert all(s in taps for s in strides), f"unexpected strides found: {sorted(taps)}"
        self.tap_idx = [taps[s][0] for s in strides]
        self.channels = [taps[s][1] for s in strides]

    def forward(self, x):
        out = {}
        for i, f in enumerate(self.features):
            x = f(x)
            if i in self.tap_idx:
                out[i] = x
        return [out[i] for i in self.tap_idx]


# ================================ decoder + heads ================================
class DecoderBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], 1))


class UNetCls(nn.Module):
    """U-Net with a pluggable encoder + an image-level 'defect present' head.
    forward(x in [0,1]) -> (segmentation logits [B,4,H,W], presence logits [B,4])."""
    def __init__(self, encoder, input_scale=1, dec=(256, 128, 64, 32), n_classes=4):
        super().__init__()
        self.encoder, self.input_scale = encoder, input_scale
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        c2, c4, c8, c16, c32 = encoder.channels
        self.up16 = DecoderBlock(c32, c16, dec[0])
        self.up8 = DecoderBlock(dec[0], c8, dec[1])
        self.up4 = DecoderBlock(dec[1], c4, dec[2])
        self.up2 = DecoderBlock(dec[2], c2, dec[3])
        self.head = nn.Sequential(nn.Conv2d(dec[3], 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
                                  nn.ReLU(inplace=True), nn.Conv2d(32, n_classes, 1))
        self.cls_drop, self.cls_fc = nn.Dropout(0.2), nn.Linear(2 * c32, n_classes)

    def forward(self, x):
        size = x.shape[-2:]
        x = (x - self.mean) / self.std
        if self.input_scale != 1:
            x = F.interpolate(x, scale_factor=self.input_scale, mode="bilinear", align_corners=False)
        f2, f4, f8, f16, f32 = self.encoder(x)
        d = self.up16(f32, f16)
        d = self.up8(d, f8)
        d = self.up4(d, f4)
        d = self.up2(d, f2)
        d = F.interpolate(d, size=size, mode="bilinear", align_corners=False)
        seg = self.head(d)
        v = torch.cat([f32.mean((2, 3)), f32.amax((2, 3))], 1)
        return seg, self.cls_fc(self.cls_drop(v))


def build_net(cfg, pretrained=None):
    pre = cfg["pretrained"] if pretrained is None else pretrained
    enc = ResNetEncoder(cfg["encoder"], pre) if cfg["encoder"].startswith("resnet") else FeaturesEncoder(cfg["encoder"], pre)
    net = UNetCls(enc, cfg["input_scale"])
    net.weights_status = enc.weights_status
    return net


# smoke test: shapes with random weights (no download), on CPU
with torch.no_grad():
    _t = build_net(CFG, pretrained=False).eval()
    _s, _c = _t(torch.zeros(1, 3, H, W))
    assert tuple(_s.shape) == (1, 4, H, W) and tuple(_c.shape) == (1, 4), (_s.shape, _c.shape)
    print(f"architecture OK: {CFG['encoder']} U-Net | params {sum(p.numel() for p in _t.parameters()) / 1e6:.1f}M | "
          f"encoder channels {_t.encoder.channels}")
    del _t, _s, _c


# ============================================================ 3. METRIC AND POST-PROCESSING
# ================================ competition-style metric ================================
# score = 0.70*foreground Dice + 0.20*false-positive score + 0.10*empty-prediction accuracy.
# Official FP score (Milestone 4 Q7 / Milestone 5 Q4): "pixel" = 1 - mean(|P| / 102,400) over empty pairs.
# "pair" (share of empty pairs with NO predicted pixel) is an older, stricter guess kept for comparison.
def assemble(dice_sum, fp_cnt, fp_pix, npos, nemp, fp_mode="pair"):
    fg = dice_sum / max(npos, 1)
    empty_acc = 1.0 - fp_cnt / max(nemp, 1)
    fp_pair, fp_pixel = empty_acc, 1.0 - fp_pix / max(nemp, 1)
    sp = 0.7 * fg + 0.2 * fp_pair + 0.1 * empty_acc
    sx = 0.7 * fg + 0.2 * fp_pixel + 0.1 * empty_acc
    return dict(fg_dice=float(fg), empty_acc=float(empty_acc), fp_pair=float(fp_pair), fp_pixel=float(fp_pixel),
                score_pair=float(sp), score_pixel=float(sx), score=float(sp if fp_mode == "pair" else sx))


# ================================ post-processing search: threshold x min component area x image-level gate ================================
THR_GRID = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9]
AREA_GRID = [0, 32, 64, 96, 128, 192, 256, 384, 512]
GATE_GRID = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]      # 0.0 = gate off
if DEBUG:
    THR_GRID, AREA_GRID, GATE_GRID = [0.4, 0.5, 0.6], [0, 64, 256], [0.0, 0.5]


def compute_class_stats(prob_c, gt_c, cls_c):
    N, T, A = len(prob_c), len(THR_GRID), len(AREA_GRID)
    pred_px = np.zeros((T, A, N), dtype=np.int64)
    inter = np.zeros((T, A, N), dtype=np.int64)
    gt_px = gt_c.reshape(N, -1).sum(1).astype(np.int64)
    for n in range(N):
        p, g = prob_c[n], gt_c[n]
        pmax, has_g = float(p.max()), gt_px[n] > 0
        for ti, t in enumerate(THR_GRID):
            if pmax < t:
                continue
            cnt, lab, st, _ = cv2.connectedComponentsWithStats((p >= t).astype(np.uint8), connectivity=8)
            if cnt <= 1:
                continue
            areas = st[1:, cv2.CC_STAT_AREA]
            ic = np.bincount(lab[g], minlength=cnt)[1:] if has_g else np.zeros(cnt - 1, dtype=np.int64)
            for ai, a in enumerate(AREA_GRID):
                keep = areas >= a
                pred_px[ti, ai, n], inter[ti, ai, n] = areas[keep].sum(), ic[keep].sum()
    return dict(pred_px=pred_px, inter=inter, gt_px=gt_px, cls_prob=np.asarray(cls_c, np.float32))


def class_counts(S, ti, ai, gate, idx):
    ps, it = S["pred_px"][ti, ai][idx], S["inter"][ti, ai][idx]
    gp, cp = S["gt_px"][idx], S["cls_prob"][idx]
    kept = (ps > 0) & (cp >= gate)
    pos = gp > 0
    kp, ke = kept & pos, kept & ~pos
    return (float((2.0 * it[kp] / (ps[kp] + gp[kp])).sum()), int(ke.sum()), float((ps[ke] / NPIX).sum()),
            int(pos.sum()), int((~pos).sum()))


def tune(stats, idx=None):
    n = len(stats[CLASSES[0]]["gt_px"])
    idx = np.arange(n) if idx is None else np.asarray(idx)
    npos_t = sum(int((stats[c]["gt_px"][idx] > 0).sum()) for c in CLASSES)
    nemp_t = sum(int((stats[c]["gt_px"][idx] == 0).sum()) for c in CLASSES)
    params = {}
    for c in CLASSES:
        S, best, bv = stats[c], None, -1e18
        for ti, t in enumerate(THR_GRID):
            for ai, a in enumerate(AREA_GRID):
                for g in GATE_GRID:
                    d, fpc, fpp, _, _ = class_counts(S, ti, ai, g, idx)
                    v = 0.7 * d / max(npos_t, 1) - 0.2 * (fpc if FP_MODE == "pair" else fpp) / max(nemp_t, 1) \
                        - 0.1 * fpc / max(nemp_t, 1)
                    if v > bv:
                        bv, best = v, dict(threshold=float(t), min_area=int(a), gate=float(g))
        params[c] = best
    return params


def evaluate(stats, params, idx=None):
    n = len(stats[CLASSES[0]]["gt_px"])
    idx = np.arange(n) if idx is None else np.asarray(idx)
    tot = np.zeros(5)
    for c in CLASSES:
        p = params[c]
        tot += np.array(class_counts(stats[c], THR_GRID.index(p["threshold"]), AREA_GRID.index(p["min_area"]), p["gate"], idx))
    return assemble(*tot, fp_mode=FP_MODE)


def honest_estimate(stats, seed=0):
    """Tune on one half of validation, score on the other half (and vice versa) -> unbiased by the tuning."""
    n = len(stats[CLASSES[0]]["gt_px"])
    perm = np.random.RandomState(seed).permutation(n)
    a, b = perm[: n // 2], perm[n // 2:]
    res = [evaluate(stats, tune(stats, tr), te) for tr, te in ((a, b), (b, a))]
    return {k: float(np.mean([r[k] for r in res])) for k in res[0]}


def postprocess_mask(prob, cls_p, p):
    m = (prob >= p["threshold"]).astype(np.uint8)
    if cls_p < p["gate"] or not m.any():
        return np.zeros_like(m)
    cnt, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(cnt, dtype=bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= p["min_area"]
    return keep[lab].astype(np.uint8)


# ============================================================ 4. LOSS, EMA, VALIDATION
# ================================ loss ================================
def compound_loss(seg_logits, cls_logits, y, cfg):
    """0.5*BCE(pos_weight) + 0.5*soft Dice (same recipe as Model 1/2) + 0.3*BCE on the image-level presence head."""
    seg_logits, cls_logits = seg_logits.float(), cls_logits.float()
    bce = F.binary_cross_entropy_with_logits(seg_logits, y, pos_weight=pos_weight)
    p = torch.sigmoid(seg_logits)
    inter = (p * y).sum((2, 3))
    den = p.sum((2, 3)) + y.sum((2, 3))
    dice = 1.0 - ((2.0 * inter + 1.0) / (den + 1.0)).mean()
    present = (y.amax((2, 3)) > 0.5).float()
    cls = F.binary_cross_entropy_with_logits(cls_logits, present)
    return cfg["bce_w"] * bce + cfg["dice_w"] * dice + cfg["cls_w"] * cls


# ================================ EMA of weights ================================
class ModelEMA:
    """Exponential moving average of the weights; the EMA copy is what gets validated and saved."""
    def __init__(self, model, decay=0.998):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


# ================================ fast per-epoch validation ================================
VAL_THRS = [0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


@torch.no_grad()
def run_validation(net, loader, cfg, thr_list=VAL_THRS):
    """One pass; accumulates everything on the GPU (no per-item syncs) for all thresholds at once."""
    net.eval()
    T = len(thr_list)
    z = lambda *s: torch.zeros(*s, device=device)
    dice_sum, fp_cnt, fp_pix = z(T, 4), z(T, 4), z(T, 4)
    npos, nemp = z(4), z(4)
    tp_px, pp_px, gp_px = z(T), z(T), z(1)
    c_tp, c_fp, c_fn, c_tn = z(1), z(1), z(1), z(1)
    loss_sum, seen = z(1), 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=AMP):
            s, c = net(x)
        loss_sum += compound_loss(s, c, y, cfg) * x.size(0)
        seen += x.size(0)
        p, yb = torch.sigmoid(s.float()), y > 0.5
        gp = yb.sum((2, 3)).float()
        pos = gp > 0
        emp = ~pos
        npos += pos.sum(0).float()
        nemp += emp.sum(0).float()
        gp_px += gp.sum()
        cp = torch.sigmoid(c.float()) >= 0.5
        c_tp += (cp & pos).sum().float(); c_fp += (cp & emp).sum().float()
        c_fn += (~cp & pos).sum().float(); c_tn += (~cp & emp).sum().float()
        for ti, t in enumerate(thr_list):
            pred = p >= t
            pp = pred.sum((2, 3)).float()
            it = (pred & yb).sum((2, 3)).float()
            dice = 2.0 * it / (pp + gp).clamp_min(1.0)
            dice_sum[ti] += (dice * pos).sum(0)
            fp_cnt[ti] += ((pp > 0) & emp).sum(0).float()
            fp_pix[ti] += (pp / NPIX * emp).sum(0)
            tp_px[ti] += it.sum(); pp_px[ti] += pp.sum()
    g = lambda t: t.detach().cpu().numpy()
    return dict(val_loss=float(loss_sum.item() / max(seen, 1)), dice_sum=g(dice_sum), fp_cnt=g(fp_cnt), fp_pix=g(fp_pix),
                npos=g(npos), nemp=g(nemp), tp_px=g(tp_px), pp_px=g(pp_px), gp_px=float(gp_px.item()),
                c=[float(t.item()) for t in (c_tp, c_fp, c_fn, c_tn)], thr=list(thr_list))


def summarize_validation(v, fp_mode=None):
    fp_mode = fp_mode or FP_MODE
    thr = v["thr"]
    npos_t, nemp_t = float(v["npos"].sum()), float(v["nemp"].sum())
    rows = []
    for ti, t in enumerate(thr):
        r = assemble(v["dice_sum"][ti].sum(), v["fp_cnt"][ti].sum(), v["fp_pix"][ti].sum(), npos_t, nemp_t, fp_mode)
        r["threshold"] = t
        r["pixel_f1"] = 2 * v["tp_px"][ti] / max(v["pp_px"][ti] + v["gp_px"], 1.0)
        rows.append(r)
    best_global = max(rows, key=lambda r: r["score"])
    pick = []
    for j in range(4):
        vals = []
        for ti in range(len(thr)):
            fpterm = v["fp_cnt"][ti, j] if fp_mode == "pair" else v["fp_pix"][ti, j]
            vals.append(0.7 * v["dice_sum"][ti, j] / max(npos_t, 1) - 0.2 * fpterm / max(nemp_t, 1)
                        - 0.1 * v["fp_cnt"][ti, j] / max(nemp_t, 1))
        pick.append(int(np.argmax(vals)))
    tuned = assemble(sum(v["dice_sum"][pick[j], j] for j in range(4)), sum(v["fp_cnt"][pick[j], j] for j in range(4)),
                     sum(v["fp_pix"][pick[j], j] for j in range(4)), npos_t, nemp_t, fp_mode)
    tp, fp, fn, tn = v["c"]
    return dict(table=pd.DataFrame(rows), best_global=best_global, tuned=tuned,
                class_thr={c: thr[pick[j]] for j, c in enumerate(CLASSES)},
                presence_acc=(tp + tn) / max(tp + fp + fn + tn, 1.0), presence_f1=2 * tp / max(2 * tp + fp + fn, 1.0))
