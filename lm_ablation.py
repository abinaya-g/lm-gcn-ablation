# Ten-seed factorial ablation: learner (MLP / GCN) x feature set (edge-only, host, host-LM) + residual and neighbour-summary variants.
# Self-contained re-implementation of the topology-A testbed, Table 4/5 features, Eq.(2)-(4) model. CPU only.
import numpy as np, torch, torch.nn as nn, json, sys, time, math
from sklearn.metrics import average_precision_score
from scipy.stats import wilcoxon
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
OUT = sys.argv[3] if len(sys.argv) > 3 else "results.json"
torch.set_num_threads(2)
NH, NN = 18, 20; T = 21600.0
WS = list(range(12)); FS1, FS2, DB1, DB2, WEB, DC = 12, 13, 14, 15, 16, 17; SRV = [12, 13, 14, 15, 16]
EXT_IN, EXT_OUT = 18, 19
ADMIN = {445, 135, 3389, 5985, 22}
PORTS = [443, 445, 1433, 3389, 5985, 22, 135]

def gen(seed):
    r = np.random.default_rng(seed); F = []
    def add(t, u, v, port, mu, y=0, fail=0.0):
        if t < 0 or t >= T: return
        b = float(np.exp(r.normal(mu, 1.0))); p = max(1.0, b / float(np.exp(r.normal(5.5, 0.4))))
        d = float(np.exp(r.normal(0.5, 1.0))) * (0.05 if r.random() < fail else 1)
        F.append((t, u, v, port, b, p, d, 1.0 if (r.random() < fail) else 0.0, y))
    def pois(rate):
        n = r.poisson(rate * T); return np.sort(r.uniform(0, T, n))
    for w in WS:
        for t in pois(1 / 150): add(t, w, WEB, 443, 7.5)
        for t in pois(1 / 200): add(t, w, int(r.choice([FS1, FS2])), 445, 8.0, fail=0.02)
    for t in pois(1 / 20): add(t, WEB, int(r.choice([DB1, DB2])), 1433, 7.0)
    for k in range(int(T // 600)):
        for s in SRV: add(k * 600 + r.uniform(0, 30), DC, s, int(r.choice([135, 445])), 6.5)
    for t in pois(1 / 120): add(t, 0, int(r.choice(SRV)), int(r.choice([3389, 5985, 22])), 7.0)
    for t in pois(1 / 15): add(t, EXT_IN, WEB, 443, 6.0, fail=0.1)
    for t in pois(1 / 18): add(t, WEB, EXT_OUT, 443, 7.0)
    for t in pois(1 / 600):                                   # helpdesk RDP between workstations
        a, b = r.choice(WS, 2, replace=False); add(t, int(a), int(b), 3389, 7.0)
    for t in np.sort(r.uniform(0, T, 4)):                     # software deployment fan-out
        for w in WS: add(t + r.uniform(0, 20), FS2, w, 445, 8.0)
    for t in pois(1 / 2000):                                  # benign two-hop jump-host administration
        a = int(r.choice(WS)); add(t, a, FS1, 5985, 7.0); add(t + r.uniform(3, 10), FS1, DB1, 5985, 7.0)
    def att(t, u, v, port): add(t, u, v, port, 7.0, y=1, fail=0.05)
    for _ in range(8):  t = r.uniform(0, T - 100); a = int(r.choice(WS)); att(t, a, int(r.choice(SRV)), int(r.choice(list(ADMIN))))
    for _ in range(8):
        t = r.uniform(0, T - 100); a = int(r.choice(WS))
        att(t, a, FS1, 445); att(t + r.uniform(5, 20), FS1, DC, 135); att(t + r.uniform(25, 45), DC, int(r.choice(SRV)), 445)
    for _ in range(7):
        t = r.uniform(0, T - 100); a = int(r.choice(WS))
        for b in r.choice([w for w in WS if w != a], 4, replace=False): att(t + r.uniform(0, 50), a, int(b), int(r.choice([445, 5985])))
    for _ in range(5):
        t = r.uniform(0, T - 1500); a = int(r.choice(WS)); s1, s2 = r.choice(SRV, 2, replace=False)
        att(t, a, int(s1), 3389); att(t + r.uniform(180, 600), int(s1), int(s2), 5985); att(t + r.uniform(800, 1200), int(s2), DC, 135)
    for _ in range(6):
        t = r.uniform(0, T - 100); a = int(r.choice(WS))
        for b in r.choice([x for x in range(NH) if x != a], 8, replace=False): att(t + r.uniform(0, 30), a, int(b), int(r.choice(list(ADMIN))))
        att(t + 40, a, FS1, 445); att(t + 55, FS1, DC, 135)
    F.sort(key=lambda x: x[0]); return np.array(F)

LM_N = [2, 3, 6, 8]      # node: log_fanout, log_admin_out, novelty, chain_depth
LM_E = [4]               # edge: is_new_pair
def build(F, D=60.0, S=10.0):
    t = F[:, 0]; U = F[:, 1].astype(int); V = F[:, 2].astype(int); P = F[:, 3].astype(int)
    first_trip, first_pair, first_host = {}, {}, {}
    for i in range(len(F)):
        k = (U[i], V[i], P[i]); first_trip.setdefault(k, t[i])
        k2 = (min(U[i], V[i]), max(U[i], V[i])); first_pair.setdefault(k2, t[i])
        first_host.setdefault(U[i], t[i]); first_host.setdefault(V[i], t[i])
    role = np.zeros((NN, 4)); role[WS, 0] = 1; role[SRV, 1] = 1; role[DC, 2] = 1; role[[EXT_IN, EXT_OUT], 3] = 1
    Xn, A, EW, EU, EV, EX, EY, tend = [], [], [], [], [], [], [], []
    for te in np.arange(D, T + 1e-9, S):
        ts = te - D; idx = np.where((t >= ts) & (t < te))[0]
        if len(idx) == 0: continue
        w = len(Xn); X = np.zeros((NN, 13)); Aw = np.zeros((NN, NN))
        peers = [set() for _ in range(NN)]; outs = np.zeros(NN); ins = np.zeros(NN); adm = np.zeros(NN); bs = [[] for _ in range(NN)]; fl = np.zeros(NN); tot = np.zeros(NN)
        for i in idx:
            u, v = U[i], V[i]; Aw[u, v] += 1; peers[u].add(v); peers[v].add(u); outs[u] += 1; ins[v] += 1
            if P[i] in ADMIN: adm[u] += 1
            bs[u].append(F[i, 4]); bs[v].append(F[i, 4]); fl[u] += F[i, 7]; fl[v] += F[i, 7]; tot[u] += 1; tot[v] += 1
        depth = np.zeros(NN)
        for i in idx:
            if P[i] in ADMIN: depth[V[i]] = max(depth[V[i]], depth[U[i]] + 1)
        for h in range(NN):
            if tot[h] == 0: continue
            newp = sum(1 for p in peers[h] if first_pair[(min(h, p), max(h, p))] >= ts)
            X[h] = [np.log1p(ins[h]), np.log1p(outs[h]), np.log1p(len(peers[h])), np.log1p(adm[h]), np.log1p(np.mean(bs[h])), fl[h] / tot[h],
                    newp / max(1, len(peers[h])), 1.0 if first_host[h] > ts - 30 else 0.0, depth[h], 0, 0, 0, 0]
        X[:, 9:13] = role
        for i in idx:
            u, v = U[i], V[i]
            xe = [np.log1p(F[i, 4]), np.log1p(F[i, 5]), np.log1p(F[i, 6]), 1.0 if P[i] in ADMIN else 0.0,
                  1.0 if first_trip[(u, v, P[i])] >= ts else 0.0, F[i, 7]] + [1.0 if P[i] == pp else 0.0 for pp in PORTS]
            EW.append(w); EU.append(u); EV.append(v); EX.append(xe); EY.append(int(F[i, 8]))
        Xn.append(X); A.append(np.log1p(Aw)); tend.append(te)
    return dict(Xn=np.array(Xn, np.float32), A=np.array(A, np.float32), EW=np.array(EW), EU=np.array(EU), EV=np.array(EV),
                EX=np.array(EX, np.float32), EY=np.array(EY), tend=np.array(tend))

def split(d):
    nW = len(d['Xn']); te = d['tend']; b = te[-1]; 
    tr_end, va_end = te[0] + 0.6 * (b - te[0]), te[0] + 0.8 * (b - te[0])
    wsplit = np.where(te <= tr_end - 60, 0, np.where((te > tr_end + 0) & (te <= va_end - 60), 1, np.where(te > va_end + 0, 2, -1)))
    return wsplit

def norm_adj(A):
    As = A + A.transpose(1, 2) + torch.eye(NN)
    dinv = As.sum(2).pow(-0.5)
    return dinv.unsqueeze(2) * As * dinv.unsqueeze(1)

class Net(nn.Module):
    def __init__(s, kind, dn, de, hid=32, drop=0.3):
        super().__init__(); s.kind = kind
        if kind in ("gcn", "gcnres"): s.W1 = nn.Linear(dn, hid); s.W2 = nn.Linear(hid, hid); zd = hid + (dn if kind == "gcnres" else 0)
        elif kind == "mlp": zd = dn
        elif kind == "mlpnbr": zd = 2 * dn
        else: zd = 0
        s.head = nn.Sequential(nn.Linear(2 * zd + de, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 2)); s.drop = nn.Dropout(drop)
    def forward(s, X, Ah, w, u, v, xe):
        if s.kind in ("gcn", "gcnres"):
            H = torch.relu(Ah @ s.W1(X)); H = s.drop(H); H = torch.relu(Ah @ s.W2(H))
            Z = torch.cat([H, X], 2) if s.kind == "gcnres" else H
        elif s.kind == "mlp": Z = X
        elif s.kind == "mlpnbr":
            Z = torch.cat([X, Ah @ X], 2)       # fixed (non-learned) one-hop neighbour mean, no learned message passing
        else: return s.head(xe)
        return s.head(torch.cat([Z[w, u], Z[w, v], xe], 1))

def run_model(kind, lm, d, ws, seed, tr_stats):
    torch.manual_seed(seed); np.random.seed(seed)
    mu_n, sd_n, mu_e, sd_e = tr_stats
    Xn = (d['Xn'] - mu_n) / sd_n; Xe = (d['EX'] - mu_e) / sd_e
    if not lm:
        Xn[:, :, LM_N] = 0; Xe[:, LM_E] = 0
    Xn = torch.tensor(Xn); Xe = torch.tensor(Xe, dtype=torch.float32); Ah = norm_adj(torch.tensor(d['A']))
    EW, EU, EV, EY = [torch.tensor(d[k]) for k in ('EW', 'EU', 'EV', 'EY')]
    wsp = ws[d['EW']]; tri = np.where(wsp == 0)[0]; vai = np.where(wsp == 1)[0]; tei = np.where(wsp == 2)[0]
    pos = EY[tri].sum().item(); neg = len(tri) - pos
    net = Net(kind, Xn.shape[2], Xe.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=5e-4)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, neg / max(pos, 1)], dtype=torch.float32))
    def score(ix):
        net.eval()
        with torch.no_grad(): return torch.softmax(net(Xn, Ah, EW[ix], EU[ix], EV[ix], Xe[ix]), 1)[:, 1].numpy()
    best, bstate, bad = -1, None, 0
    for ep in range(EPOCHS):
        net.train(); perm = np.random.permutation(tri)
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]; opt.zero_grad()
            loss = lossf(net(Xn, Ah, EW[b], EU[b], EV[b], Xe[b]), EY[b]); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
        sv = score(vai); ap = average_precision_score(EY[vai].numpy(), sv) if EY[vai].sum() > 0 else 0
        if ap > best: best, bstate, bad = ap, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8: break
    net.load_state_dict(bstate); sv = score(vai); yv = EY[vai].numpy()
    ths = np.unique(np.quantile(sv, np.linspace(0.5, 0.999, 200))); bf, bt = -1, 0.5
    for th in ths:
        p = sv >= th; tp = (p & (yv == 1)).sum(); f = 2 * tp / max(1, p.sum() + yv.sum())
        if f > bf: bf, bt = f, th
    st = score(tei); yt = EY[tei].numpy(); p = st >= bt; tp = (p & (yt == 1)).sum()
    return dict(f1=float(2 * tp / max(1, p.sum() + yt.sum())), prec=float(tp / max(1, p.sum())), rec=float(tp / max(1, yt.sum())),
                prauc=float(average_precision_score(yt, st)) if yt.sum() > 0 else 0.0)

MODELS = [("MLP edge-only", "edge", True), ("MLP host+LM", "mlp", True), ("MLP host, no LM", "mlp", False),
          ("GCN host+LM", "gcn", True), ("GCN host, no LM", "gcn", False), ("GCN + residual self path", "gcnres", True),
          ("MLP + neighbour mean", "mlpnbr", True), ("GCN + residual, no LM", "gcnres", False)]
res = {m[0]: [] for m in MODELS}; meta = []
t0 = time.time()
for s in range(NS):
    seed = 100 + s; F = gen(seed); d = build(F); ws = split(d)
    wtr = ws[d['EW']] == 0
    mu_n = d['Xn'][ws == 0].reshape(-1, 13).mean(0); sd_n = d['Xn'][ws == 0].reshape(-1, 13).std(0) + 1e-6
    mu_e = d['EX'][wtr].mean(0); sd_e = d['EX'][wtr].std(0) + 1e-6
    meta.append(dict(seed=seed, flows=len(F), mal=int(F[:, 8].sum()), test_mal_edges=int(d['EY'][ws[d['EW']] == 2].sum())))
    for name, kind, lm in MODELS:
        res[name].append(run_model(kind, lm, d, ws, seed, (mu_n, sd_n, mu_e, sd_e)))
    print(seed, meta[-1], {k: round(v[-1]['f1'], 3) for k, v in res.items()}, f"{time.time()-t0:.0f}s", flush=True)
f1 = {k: np.array([x['f1'] for x in v]) for k, v in res.items()}
cmp = [("MLP host+LM", "MLP edge-only"), ("GCN host+LM", "MLP host+LM"), ("MLP host+LM", "MLP host, no LM"), ("GCN host+LM", "GCN host, no LM"),
       ("GCN host+LM", "GCN + residual self path"), ("MLP + neighbour mean", "MLP host+LM"), ("GCN + residual self path", "MLP host+LM"),
       ("GCN host, no LM", "MLP host, no LM"), ("GCN + residual, no LM", "GCN + residual self path")]
tests = []
for a, b in cmp:
    dlt = f1[a] - f1[b]; w = int((dlt > 0).sum()); l = int((dlt < 0).sum())
    try: p = float(wilcoxon(f1[a], f1[b]).pvalue)
    except Exception: p = 1.0
    tests.append(dict(a=a, b=b, dF1=float(dlt.mean()), wins=w, losses=l, p=p, r=(w - l) / len(dlt)))
summ = {k: dict(f1_mean=float(v.mean()), f1_sd=float(v.std(ddof=1)), prec=float(np.mean([x['prec'] for x in res[k]])), rec=float(np.mean([x['rec'] for x in res[k]])),
                prauc=float(np.mean([x['prauc'] for x in res[k]]))) for k, v in f1.items()}
json.dump(dict(per_seed=res, meta=meta, summary=summ, tests=tests), open(OUT, "w"), indent=1)
for k, v in summ.items(): print(f"{k:28s} F1 {v['f1_mean']:.3f}±{v['f1_sd']:.3f} P {v['prec']:.3f} R {v['rec']:.3f} PR-AUC {v['prauc']:.3f}")
for t in tests: print(f"{t['a']} - {t['b']}: dF1 {t['dF1']:+.3f} wins {t['wins']}/{NS} p {t['p']:.3f}")
