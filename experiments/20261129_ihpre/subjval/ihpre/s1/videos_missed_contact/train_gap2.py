"""PL/P/L（与已完成的 S）在 train 中心窗与 H-val 中心窗上的 mpjpe，seed 0、1（只报告）。"""
import os, torch
from data_loaders.forecasting.ntu2p_xyz_seq_cache import NTU2PXYZSeqCache, eval_windows, iter_eval_batches
from model.forecasting_ntu2p_jitflow import load_ntu2p_jitflow_checkpoint
from scripts.run_ntu2p_jitflow import PROTOCOLS
P = PROTOCOLS["subjval"]
dev = torch.device("cuda:0")
caches = {s: eval_windows(NTU2PXYZSeqCache.load(P["cache"], s, manifest_path=P["manifest"], device="cpu")) for s in ("train", "val")}
paths = {"C": "ntu2p_bandflow_subjval_BR_s{}_10000", "P": "ntu2p_ihpre_subjval_P_s{}_10000", "L": "ntu2p_ihpre_subjval_L_s{}_10000",
         "PL": "ntu2p_ihpre_subjval_PL_s{}_10000", "S": "ntu2p_shortseq_subjval_S_s{}_10000"}
for seed in (0, 1):
    for arm, tpl in paths.items():
        path = "save/forecasting/ntu120_label/" + tpl.format(seed) + "/ema/model000010000.pt"
        if not os.path.exists(path):
            continue
        model, _ = load_ntu2p_jitflow_checkpoint(path, dev)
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
        print(seed, arm, "train %.5f val %.5f gap %.1f%%" % (out["train"], out["val"], 100 * (out["val"] / out["train"] - 1)), flush=True)
        del model; torch.cuda.empty_cache()
