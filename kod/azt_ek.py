import sys, json, time, numpy as np, pandas as pd, torch
sys.path.insert(0,"/home/claude/kod")
from azt_veri import pencereler, zaman_bol
from modeller import LSTMTahmin, egit, tahmin

T0=time.time()
veri = pd.read_csv("/home/claude/azt/azt1d_hazir.csv", parse_dates=["zaman"])
EK = {}

# ---------- A) GORULMEMIS HASTA (6 kat x 4 hasta) ----------
for dk, ufuk in [(30,6),(60,12)]:
    X,y,g0,hid,zmn = pencereler(veri, ufuk=ufuk)
    hastalar = np.unique(hid); rng = np.random.RandomState(0)
    karisik = rng.permutation(hastalar); katlar = np.array_split(karisik, 6)
    rmse_l, rmse_k, hasta_rmse = [], [], {}
    for ki, kat in enumerate(katlar):
        te = np.isin(hid, kat); kalan = ~te
        ic = np.where(kalan)[0]; rng2 = np.random.RandomState(ki); rng2.shuffle(ic)
        kes = int(len(ic)*0.85); eg, dg = ic[:kes], ic[kes:]
        mu = X[eg].reshape(-1,X.shape[-1]).mean(0); sd = X[eg].reshape(-1,X.shape[-1]).std(0)+1e-6
        Xn = (X-mu)/sd
        torch.manual_seed(0); np.random.seed(0)
        M,_ = egit(LSTMTahmin(X.shape[-1]), Xn[eg],y[eg], Xn[dg],y[dg])
        ti = np.where(te)[0]; tp = tahmin(M, Xn[ti])
        rmse_l.append(float(np.sqrt(((tp-y[ti])**2).mean())))
        rmse_k.append(float(np.sqrt((y[ti]**2).mean())))
        for h in kat:
            m = hid[ti]==h
            hasta_rmse[int(h)] = dict(lstm=float(np.sqrt(((tp[m]-y[ti][m])**2).mean())),
                                      kalicilik=float(np.sqrt((y[ti][m]**2).mean())))
        print(f"[{dk}dk] kat{ki+1} hasta {sorted(kat.tolist())}: LSTM {rmse_l[-1]:.2f} | kalicilik {rmse_k[-1]:.2f} ({time.time()-T0:.0f}sn)", flush=True)
    iyi = sum(1 for v in hasta_rmse.values() if v["lstm"] < v["kalicilik"])
    EK[f"gorulmemis_{dk}"] = dict(lstm=float(np.mean(rmse_l)), kalicilik=float(np.mean(rmse_k)),
                                  kat_lstm=rmse_l, hasta=hasta_rmse, iyi_hasta=iyi, toplam_hasta=len(hasta_rmse))
    print(f"[{dk}dk] GORULMEMIS: LSTM {np.mean(rmse_l):.2f} | kalicilik {np.mean(rmse_k):.2f} | {iyi}/{len(hasta_rmse)} hastada iyi", flush=True)
    json.dump(EK, open("/home/claude/azt/ek_sonuclar.json","w"), indent=1)

# ---------- B) HIPOGLISEMI ALARMI ----------
def alarm(g0, gercek_delta, tah_delta, esik_gercek=70, esik_tah=70):
    gercek = g0+gercek_delta; tah = g0+tah_delta
    P = gercek < esik_gercek; A = tah < esik_tah
    tp = int((P&A).sum()); fp = int((~P&A).sum()); fn = int((P&~A).sum())
    return dict(duyarlilik=tp/(tp+fn) if tp+fn else 0.0,
                kesinlik=tp/(tp+fp) if tp+fp else 0.0, olay=int(P.sum()), alarm=int(A.sum()))

for dk in [30,60]:
    d = np.load(f"/home/claude/azt/tah_{dk}.npz")
    g0, yg, tp = d["g0"], d["y"], d["tah"]
    a = {"LSTM": alarm(g0,yg,tp), "Kalicilik": alarm(g0,yg,np.zeros_like(yg))}
    # esik ayari: alarm esigini yukselterek duyarliligi artir
    ayar = []
    for e in range(70, 101, 2):
        r = alarm(g0,yg,tp,70,e); r["esik"]=e; ayar.append(r)
    a["esik_taramasi"] = ayar
    EK[f"hipo_{dk}"] = a
    print(f"[{dk}dk] hipo LSTM duyarlilik {a['LSTM']['duyarlilik']:.0%} kesinlik {a['LSTM']['kesinlik']:.0%} | "
          f"kalicilik {a['Kalicilik']['duyarlilik']:.0%}/{a['Kalicilik']['kesinlik']:.0%} | olay {a['LSTM']['olay']}", flush=True)
json.dump(EK, open("/home/claude/azt/ek_sonuclar.json","w"), indent=1)

# ---------- C) HIPOGLISEMIYE AGIRLIKLI KAYIP ----------
for dk, ufuk in [(30,6),(60,12)]:
    X,y,g0,hid,zmn = pencereler(veri, ufuk=ufuk)
    eg,dg,te = zaman_bol(hid,zmn)
    mu = X[eg].reshape(-1,X.shape[-1]).mean(0); sd = X[eg].reshape(-1,X.shape[-1]).std(0)+1e-6
    Xn=(X-mu)/sd
    hedef = g0+y
    w = np.where(hedef < 70, 5.0, 1.0).astype(np.float32)   # dusuk glikoza 5 kat agirlik
    torch.manual_seed(0); np.random.seed(0)
    M,_ = egit(LSTMTahmin(X.shape[-1]), Xn[eg],y[eg], Xn[dg],y[dg], agirlik=w[eg])
    tp = tahmin(M, Xn[te])
    r = dict(rmse=float(np.sqrt(((tp-y[te])**2).mean())), **alarm(g0[te],y[te],tp))
    EK[f"agirlikli_{dk}"] = r
    print(f"[{dk}dk] AGIRLIKLI kayip: RMSE {r['rmse']:.2f} | duyarlilik {r['duyarlilik']:.0%} kesinlik {r['kesinlik']:.0%} ({time.time()-T0:.0f}sn)", flush=True)
json.dump(EK, open("/home/claude/azt/ek_sonuclar.json","w"), indent=1)
print(f"\nEK BITTI {time.time()-T0:.0f} sn")
