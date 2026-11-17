"""Final inference: ensemble of checkpoints -> 4-view TTA -> per-class tuning on validation -> submission.csv.

Order of operations: TTA (inverse-flip, average) -> ensemble average (probability space)
-> per-class threshold -> min-area filter (8-connectivity) -> image-level gate -> RLE.

Example (the configuration that scored 0.65101 on the public leaderboard):
    python src/inference.py --ckpts /kaggle/input/.../best_model3_effnet_b1_unet.pt \
                                    /kaggle/input/.../best_model3b_effnet_b1_unet.pt
"""
import argparse
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--ckpts", nargs="+", required=True, help="checkpoint files to ensemble")
p.add_argument("--debug", action="store_true")
p.add_argument("--fp-mode", default="pixel", choices=["pixel", "pair"])
args = p.parse_args()
os.environ.update(DEBUG="1" if args.debug else "0", FP_MODE=args.fp_mode, USE_WANDB="0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import *  # noqa: E402,F401,F403

CKPT_PATHS = list(args.ckpts)
for _p in CKPT_PATHS:
    _ck = torch.load(_p, map_location="cpu")
    assert _ck.get("val_hash") == VAL_HASH or DEBUG, f"{_p} was trained on a different validation split"
    print("using", _p, "| epoch", _ck["epoch"], "| its own val score", round(_ck["val_score"], 4))
ckpt_path = Path(CKPT_PATHS[0])
history_df = pd.DataFrame([dict(epoch=-1, val_score=float("nan"))])

# ================================ validation predictions with 4-view TTA -> tune post-processing ================================
def load_net(path):
    ck = torch.load(path, map_location=device)
    net = build_net(ck["cfg"], pretrained=False).to(device)      # weights come from the checkpoint (no download)
    net.load_state_dict(ck["model_state_dict"]); net.eval()
    return net


VIEWS = [(), (3,), (2,), (2, 3)]        # none, h-flip, v-flip, both


@torch.no_grad()
def predict_batch(nets, x, tta=True):
    seg_sum, cls_sum, n = 0.0, 0.0, 0
    for net in nets:
        for dims in (VIEWS if tta else [()]):
            xi = torch.flip(x, dims) if dims else x
            with torch.autocast(device_type="cuda", enabled=AMP):
                s, c = net(xi)
            s, c = torch.sigmoid(s.float()), torch.sigmoid(c.float())
            seg_sum = seg_sum + (torch.flip(s, dims) if dims else s)
            cls_sum = cls_sum + c; n += 1
    return seg_sum / n, cls_sum / n


@torch.no_grad()
def predict_loader(nets, loader, tta=True):
    N = len(loader.dataset)
    seg = np.empty((N, 4, H, W), np.float16); cls = np.empty((N, 4), np.float32); k = 0
    for x, _ in loader:
        s, c = predict_batch(nets, x.to(device, non_blocking=True), tta)
        b = x.shape[0]; seg[k:k + b] = s.half().cpu().numpy(); cls[k:k + b] = c.cpu().numpy(); k += b
    return seg, cls


_, valid_loader = make_loaders(CFG)
nets = [load_net(p) for p in CKPT_PATHS]
print('models in ensemble:', len(nets))
t0 = time.time()
val_seg, val_cls = predict_loader(nets, valid_loader, tta=True)
val_gt = build_gt(va_ids)
stats = {c: compute_class_stats(val_seg[:, j], val_gt[:, j], val_cls[:, j]) for j, c in enumerate(CLASSES)}
del val_seg, val_gt; gc.collect()
FINAL_PARAMS = tune(stats)
ins, hon = evaluate(stats, FINAL_PARAMS), honest_estimate(stats)
print(f"TTA + tuned post-processing ({time.time() - t0:.0f}s)")
print(f"  in-sample : score {ins['score']:.4f} | pixel-FP variant {ins['score_pixel']:.4f} | dice {ins['fg_dice']:.4f} | empty acc {ins['empty_acc']:.4f}")
print(f"  HONEST    : score {hon['score']:.4f} | pixel-FP variant {hon['score_pixel']:.4f}")
print(f"  expected public LB ~ {hon['score_pixel'] - LB_OFFSET:.3f} (pixel-FP honest score minus the {LB_OFFSET} gap seen on earlier submissions)")
print("  params:", json.dumps(FINAL_PARAMS))
json.dump(dict(name=CFG["name"], params=FINAL_PARAMS, honest=hon, insample=ins, val_hash=VAL_HASH),
          open(WORK / f"{CFG['name']}_postproc.json", "w"), indent=1)
pd.DataFrame([dict(model=CFG["name"], honest_score=hon["score"], honest_score_pixelfp=hon["score_pixel"],
                   insample_score=ins["score"], fg_dice=ins["fg_dice"], empty_acc=ins["empty_acc"],
                   best_epoch=int(history_df.loc[history_df.val_score.fillna(-1).idxmax(), "epoch"]))]
             ).to_csv(WORK / f"{CFG['name']}_summary.csv", index=False)
del stats; gc.collect()

# ================================ test inference + submission ================================
empty_vals = pd.read_csv(SAMPLE_CSV, dtype=str, keep_default_na=False)["mask_rle"].unique()
EMPTY_TOKEN = empty_vals[0] if len(empty_vals) == 1 else " "
ids_test = test_ids[:48] if DEBUG else test_ids
test_loader = make_test_loader(ids_test, CFG)
rles, k = {}, 0
for x, _ in test_loader:
    s, c = predict_batch(nets, x.to(device, non_blocking=True), tta=True)
    s, c = s.cpu().numpy(), c.cpu().numpy()
    for b in range(s.shape[0]):
        for j, cls_name in enumerate(CLASSES):
            rles[(ids_test[k + b], cls_name)] = rle_encode(postprocess_mask(s[b, j], c[b, j], FINAL_PARAMS[cls_name]))
    k += s.shape[0]
    if (k // CFG["batch_size"]) % 40 == 0:
        print(f"  test {k}/{len(ids_test)}")

sub = sample_df[["ID", "image_id", "defect_type"]].copy()
sub["mask_rle"] = [rles.get((str(i), c), "") or EMPTY_TOKEN for i, c in zip(sub.image_id, sub.defect_type)]
assert len(sub) == len(sample_df) and (sub[["ID", "image_id", "defect_type"]].astype(str).values
                                       == sample_df[["ID", "image_id", "defect_type"]].astype(str).values).all()
assert not sub.duplicated(["image_id", "defect_type"]).any()
for v in sub.mask_rle:
    if v != EMPTY_TOKEN:
        a = np.array(v.split(), dtype=np.int64)
        assert len(a) % 2 == 0 and (a[0::2] >= 1).all() and (a[1::2] >= 1).all() and (a[0::2] + a[1::2] - 1 <= NPIX).all()
out = WORK / ("submission_debug.csv" if DEBUG else "submission.csv")
sub.to_csv(out, index=False)
nonempty = sub.mask_rle != EMPTY_TOKEN
print("saved", out, "| rows", len(sub), "| non-empty masks", int(nonempty.sum()))
print("non-empty share per class (train prevalence: a 9.5%, b 2.7%, c 36%, d 15%):")
print((sub[nonempty].defect_type.value_counts().reindex(CLASSES, fill_value=0) / (len(sub) // 4)).round(3).to_string())
