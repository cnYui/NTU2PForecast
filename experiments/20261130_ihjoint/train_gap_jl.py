"""JL 在 train 中心窗与 H-val 中心窗上的 mpjpe（只报告，口径同 20261129 train_gap2.py），seed 0、1。"""
import torch
from data_loaders.forecasting.ntu2p_xyz_seq_cache import NTU2PXYZSeqCache, eval_windows, iter_eval_batches
from model.forecasting_ntu2p_jitflow import load_ntu2p_jitflow_checkpoint
from scripts.run_ntu2p_jitflow import PROTOCOLS
from scripts.run_ntu2p_ih_joint import paths, real

P = PROTOCOLS["subjval"]
dev = torch.device("cuda:0")
caches = {s: eval_windows(NTU2PXYZSeqCache.load(str(real(P["cache"])), s, manifest_path=str(real(P["manifest"])), device="cpu"))
          for s in ("train", "val")}
for seed in (0, 1):
    model, _ = load_ntu2p_jitflow_checkpoint(str(paths(seed)[1] / "ema/model000010000.pt"), dev)
    model.readout, model.temperature = "sample", 0.0
    out = {}
    for split, w in caches.items():
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in iter_eval_batches(w, 64):
                model.reset_sampler(0)
                pred = model(b["obs_xyz"].to(dev), b["action"].to(dev))
                tot += float((pred - b["target_xyz"].to(dev)).norm(dim=-1).mean(dim=(1, 2, 3)).sum()); n += pred.shape[0]
        out[split] = tot / n
    print(seed, "JL", "train %.5f val %.5f gap %.1f%%" % (out["train"], out["val"], 100 * (out["val"] / out["train"] - 1)), flush=True)
    del model; torch.cuda.empty_cache()
