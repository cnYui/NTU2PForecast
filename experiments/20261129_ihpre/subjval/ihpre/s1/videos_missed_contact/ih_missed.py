import torch, collections
from utils.ntu2p_interaction_timing import receiver_events
from utils.ntu2p_contact_graph import hand_body_distances
from utils.ntu2p_naturalness import smooth_time
S='results/forecasting/ntu120_label/ntu2p_jitflow/subjval/'
names={0:'kick?',}
tot=collections.Counter()
for seed in (0,1,2):
    c=torch.load(S+'turnstart_s%d/CBR_ode0_arrays.pt'%seed)
    if seed==0: print(list(c.keys()))
    obs,tgt=c['obs_xyz'],c['target_xyz']
    act=c['actions'].reshape(-1)
    rows={'C':c['methods']['model']}
    for arm in ('P','PL'):
        rows[arm]=torch.load(S+'ihpre/s%d/%sBR_ode0_arrays.pt'%(seed,arm))['methods']['model']
    for th in (0.20,0.25,0.30):
        gt=receiver_events(obs,tgt,th)['event']
        for k,v in rows.items():
            ev=receiver_events(obs,v,th)['event']
            miss=gt&~ev
            tot[k]+=int(miss.sum())
            for w in miss.any(1).nonzero().flatten().tolist():
                tot[(k,int(act[w]) if act is not None else -1)]+=int(miss[w].sum())
            # 最小距离：方法未来里对方手到本人躯干的最小距离（漏接触时）
            if th==0.20:
                full=torch.cat((obs,v),1).double()
                d=smooth_time(hand_body_distances(full).amin(dim=(-1,-2)).flip(2))[:,10:].min(1).values
                tot[(k,'mind')]+= float(d[miss].sum()); tot[(k,'nm')]+=int(miss.sum())
print({k:v for k,v in tot.items() if isinstance(k,str)})
for k in ('C','P','PL'): print(k,'漏接触时最近距离均值(0.20)',tot[(k,'mind')]/max(tot[(k,'nm')],1))
acts=sorted({a for (k,a) in [x for x in tot if isinstance(x,tuple)] if isinstance(a,int)})
for a in acts: print(a,[tot[(k,a)] for k in ('C','P','PL')])
