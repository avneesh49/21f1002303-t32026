"""Train one model and log it to Weights & Biases.

Examples (Kaggle or any GPU machine with the competition data under DATA_ROOT):
    python src/train.py --model model3 --debug        # 3-minute smoke test
    python src/train.py --model model3                # full run, ~70 min on a Kaggle T4
    python src/train.py --model model3b               # second seed for the ensemble
Writes WORK_DIR/best_<name>.pt and WORK_DIR/<name>_training_history.csv.
"""
import argparse
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--model", default="model3", choices=["model2", "model3", "model3b"])
p.add_argument("--preset", default="long", choices=["long", "mid", "full"])
p.add_argument("--debug", action="store_true")
p.add_argument("--no-wandb", action="store_true")
args = p.parse_args()
os.environ.update(MODEL=args.model, PRESET=args.preset, DEBUG="1" if args.debug else "0",
                  USE_WANDB="0" if args.no_wandb else "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import *  # noqa: E402,F401,F403

# ================================ training: warmup + cosine, EMA, AMP, early stopping, W&B ================================
def make_optimizer(net, cfg):
    enc_ids = {id(p) for p in net.encoder.parameters()}
    dec = [p for p in net.parameters() if id(p) not in enc_ids]
    return torch.optim.AdamW([{"params": list(net.encoder.parameters()), "lr": cfg["enc_lr"]},
                              {"params": dec, "lr": cfg["dec_lr"]}], weight_decay=cfg["weight_decay"])


def lr_factor(step, total, warm, min_frac):
    if step < warm:
        return (step + 1) / max(warm, 1)
    prog = (step - warm) / max(total - warm, 1)
    return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * prog))


def init_wandb(cfg, extra):
    if not USE_WANDB or DEBUG:
        return None
    try:
        import wandb
        try:
            from kaggle_secrets import UserSecretsClient
            wandb.login(key=UserSecretsClient().get_secret("WANDB_API_KEY"), relogin=True)
        except Exception as e:
            print("W&B secret not found (", type(e).__name__, ") - run will be offline/not comparable")
        return wandb.init(project=f"{ROLL_NO}-t32026", name=cfg["run_name"], job_type="train",
                          config={**cfg, **extra}, reinit=True)
    except Exception as e:
        print("W&B disabled:", type(e).__name__, e)
        return None


def train_model(cfg):
    train_loader, valid_loader = make_loaders(cfg)
    net = build_net(cfg).to(device)
    ema = ModelEMA(net, cfg["ema_decay"])
    opt = make_optimizer(net, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    steps_per_epoch = len(train_loader)
    total, warm = cfg["epochs"] * steps_per_epoch, int(cfg["warmup_epochs"] * steps_per_epoch)
    base_lrs = [g["lr"] for g in opt.param_groups]
    run = init_wandb(cfg, dict(weights=net.weights_status, train_images=len(tr_ids), val_images=len(va_ids),
                               val_hash=VAL_HASH, params_m=round(sum(p.numel() for p in net.parameters()) / 1e6, 2)))
    ckpt_path = WORK / f"best_{cfg['name']}.pt"
    best, bad, hist, step = -1.0, 0, [], 0
    print(f"=== {cfg['name']} | encoder weights: {net.weights_status} | {steps_per_epoch} steps/epoch ===")
    try:
        for epoch in range(1, cfg["epochs"] + 1):
            t0 = time.time()
            net.train()
            tl, seen = 0.0, 0
            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                f = lr_factor(step, total, warm, cfg["min_lr_frac"])
                for g, b in zip(opt.param_groups, base_lrs):
                    g["lr"] = b * f
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", enabled=AMP):
                    s, c = net(x)
                loss = compound_loss(s, c, y, cfg)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {epoch}")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
                scaler.step(opt); scaler.update(); ema.update(net)
                tl += loss.item() * x.size(0); seen += x.size(0); step += 1
            v = run_validation(ema.ema, valid_loader, cfg)
            sm = summarize_validation(v)
            tuned, bg = sm["tuned"], sm["best_global"]
            row = dict(epoch=epoch, train_loss=tl / max(seen, 1), val_loss=v["val_loss"], val_fg_dice=tuned["fg_dice"],
                       val_empty_acc=tuned["empty_acc"], val_score=tuned["score"], val_score_pixelfp=tuned["score_pixel"],
                       val_score_global_thr=bg["score"], val_pixel_f1=bg["pixel_f1"],
                       val_presence_acc=sm["presence_acc"], val_presence_f1=sm["presence_f1"],
                       lr_enc=opt.param_groups[0]["lr"], lr_dec=opt.param_groups[1]["lr"], seconds=time.time() - t0)
            hist.append(row)
            if run is not None:
                run.log(row, step=epoch)
            print(f"ep {epoch:02d}/{cfg['epochs']} loss {row['train_loss']:.4f} val_loss {row['val_loss']:.4f} | "
                  f"EMA score {row['val_score']:.4f} (pixel-FP {row['val_score_pixelfp']:.4f}) dice {row['val_fg_dice']:.4f} "
                  f"emptyAcc {row['val_empty_acc']:.4f} | pixF1 {row['val_pixel_f1']:.3f} presAcc {row['val_presence_acc']:.3f} "
                  f"presF1 {row['val_presence_f1']:.3f} | {row['seconds']:.0f}s")
            if row["val_score"] > best:
                best, bad = row["val_score"], 0
                torch.save({"model_state_dict": ema.ema.state_dict(), "epoch": epoch, "cfg": cfg,
                            "val_score": best, "class_thr": sm["class_thr"], "val_hash": VAL_HASH}, ckpt_path)
                if run is not None:
                    run.summary.update({"best_val_score": best, "best_epoch": epoch})
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    print("early stopping")
                    break
        pd.DataFrame(hist).to_csv(WORK / f"{cfg['name']}_training_history.csv", index=False)
        if run is not None:
            best_row = max(hist, key=lambda r: r["val_score"])
            run.summary.update({k: v for k, v in best_row.items() if k.startswith("val_")})
            run.save(str(ckpt_path)); run.save(str(WORK / f"{cfg['name']}_training_history.csv"))
            try:
                import wandb
                art = wandb.Artifact(f"{cfg['name']}-checkpoint", type="model", metadata={"best_val_score": float(best)})
                art.add_file(str(ckpt_path)); run.log_artifact(art)      # versioned model, reusable from any notebook
            except Exception as e:
                print("W&B artifact upload skipped:", type(e).__name__, e)
    finally:
        if run is not None:
            run.finish()
    del net, opt, ema; gc.collect(); torch.cuda.empty_cache()
    return ckpt_path, pd.DataFrame(hist)


if __name__ == "__main__":
    ckpt_path, history_df = train_model(CFG)
    print("best checkpoint:", ckpt_path)
    print(history_df[["epoch", "val_score", "val_fg_dice", "val_empty_acc", "val_pixel_f1", "val_presence_f1"]]
          .round(4).to_string(index=False))
