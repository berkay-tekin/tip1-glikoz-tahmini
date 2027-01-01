import sys, json, time, numpy as np, pandas as pd, torch
sys.path.insert(0,"/home/claude/kod")
from azt_veri import pencereler, zaman_bol, OZNITELIK
from modeller import LSTMTahmin, CNNTahmin, parametre, egit, tahmin
from sklearn.linear_model import Ridge

T0 = time.time()
veri = pd.read_csv("/home/claude/azt/azt1d_hazir.csv", parse_dates=["zaman"])
SONUC = {"oznitelikler": OZNITELIK, "hasta": int(veri.hasta.nunique()),
         "izgara_satir": int(len(veri)), "ufuklar": {}}
TOHUM = [0,1,2]

def olc(gercek, tah):
    h = tah-gercek
    return dict(rmse=float(np.sqrt((h**2).mean())), mae=float(np.abs(h).mean()))

def hasta_bazli(gercek, tah, hid):
    out={}
    for h in np.unique(hid):
        m = hid==h
        out[int(h)] = float(np.sqrt(((tah[m]-gercek[m])**2).mean()))
    return out

for dk, ufuk in [(30,6),(60,12)]:
    print(f"\n{'='*20} UFUK {dk} dk {'='*20}", flush=True)
    X,y,g0,hid,zmn = pencereler(veri, ufuk=ufuk)
    eg,dg,te = zaman_bol(hid,zmn)
    mu = X[eg].reshape(-1,X.shape[-1]).mean(0); sd = X[eg].reshape(-1,X.shape[-1]).std(0)+1e-6
    Xn = (X-mu)/sd
    R = {"pencere": int(X.shape[0]), "egitim": int(len(eg)), "dogrulama": int(len(dg)),
         "test": int(len(te)), "modeller": {}}
    print(f"pencere {X.shape} | eg/dg/te {len(eg)}/{len(dg)}/{len(te)}", flush=True)

    # 1) Kalicilik
    R["modeller"]["Kalicilik"] = {**olc(y[te], np.zeros_like(y[te])),
                                  "hasta": hasta_bazli(y[te], np.zeros_like(y[te]), hid[te])}
    print("Kalicilik RMSE", round(R["modeller"]["Kalicilik"]["rmse"],2), flush=True)

    # 2) Ridge
    Fe = Xn.reshape(len(Xn),-1)
    eniyi=(1e18,None,None)
    for a in [0.1,1,10,100,1000]:
        m = Ridge(alpha=a).fit(Fe[eg], y[eg])
        v = float(np.sqrt(((m.predict(Fe[dg])-y[dg])**2).mean()))
        if v<eniyi[0]: eniyi=(v,a,m)
    tp = eniyi[2].predict(Fe[te])
    R["modeller"]["Ridge"] = {**olc(y[te],tp), "alpha":eniyi[1], "hasta":hasta_bazli(y[te],tp,hid[te])}
    print("Ridge RMSE", round(R["modeller"]["Ridge"]["rmse"],2), "alpha", eniyi[1], flush=True)

    # 3-5) Sinir aglari
    kurulum = [("LSTM", LSTMTahmin, slice(None)),
               ("1D-CNN", CNNTahmin, slice(None)),
               ("LSTM (yalniz glikoz)", LSTMTahmin, slice(0,1))]
    for ad, Sinif, dlm in kurulum:
        Xs = Xn[:,:,dlm]; rm=[]; ma=[]; tahs=[]
        for s in TOHUM:
            torch.manual_seed(s); np.random.seed(s)
            M = Sinif(Xs.shape[-1])
            M,ep = egit(M, Xs[eg],y[eg], Xs[dg],y[dg])
            tp = tahmin(M, Xs[te])
            o = olc(y[te],tp); rm.append(o["rmse"]); ma.append(o["mae"]); tahs.append(tp)
            print(f"  {ad} tohum{s}: RMSE {o['rmse']:.2f} ({ep} epoch, {time.time()-T0:.0f}sn)", flush=True)
        ort = np.mean(tahs,axis=0)
        R["modeller"][ad] = dict(rmse=float(np.mean(rm)), rmse_sd=float(np.std(rm)),
                                 mae=float(np.mean(ma)), parametre=int(parametre(Sinif(Xs.shape[-1]))),
                                 hasta=hasta_bazli(y[te], tahs[0], hid[te]))
        if ad=="LSTM":
            np.savez(f"/home/claude/azt/tah_{dk}.npz", y=y[te], tah=tahs[0], g0=g0[te],
                     hid=hid[te], kalicilik=np.zeros_like(y[te]))
        print(f"{ad}: RMSE {np.mean(rm):.2f} (sd {np.std(rm):.3f})", flush=True)
    SONUC["ufuklar"][str(dk)] = R
    json.dump(SONUC, open("/home/claude/azt/sonuclar.json","w"), indent=1)

print(f"\nBITTI {time.time()-T0:.0f} sn")
