import pandas as pd, numpy as np

PENCERE = 24      # 24 x 5dk = 2 saat gecmis
UFUK    = {30: 6, 60: 12}
ADIM    = 3       # 15 dakikada bir pencere

OZNITELIK = ["glikoz","karbonhidrat_g","insulin_ogun_u","insulin_duzeltme_u"]

def pencereler(veri, oznitelikler=OZNITELIK, ufuk=6, pencere=PENCERE, adim=ADIM):
    X, y, g0, hid, zmn = [], [], [], [], []
    for h, d in veri.groupby("hasta", sort=True):
        d = d.sort_values("zaman").reset_index(drop=True)
        A = d[oznitelikler].to_numpy(np.float32)
        glk = d["glikoz"].to_numpy(np.float32)
        olc = d["olculdu"].to_numpy(bool)
        gecerli = np.isfinite(glk)
        n = len(d)
        son = n - ufuk
        idx = np.arange(pencere-1, son, adim)
        for i in idx:
            s = i - pencere + 1
            if not gecerli[s:i+1].all():      # pencerede delik olmasin
                continue
            j = i + ufuk
            if not olc[j]:                     # hedef GERCEKTEN olculmus olsun
                continue
            X.append(A[s:i+1]); y.append(glk[j]-glk[i]); g0.append(glk[i])
            hid.append(h); zmn.append(d["zaman"].iloc[i])
    return (np.asarray(X,np.float32), np.asarray(y,np.float32),
            np.asarray(g0,np.float32), np.asarray(hid), np.asarray(zmn))

def zaman_bol(hid, zmn, oran=(0.70,0.15)):
    """Her hastada zaman sirasina gore egitim/dogrulama/test."""
    eg, dg, te = [], [], []
    for h in np.unique(hid):
        m = np.where(hid==h)[0]
        m = m[np.argsort(zmn[m])]
        a = int(len(m)*oran[0]); b = int(len(m)*(oran[0]+oran[1]))
        eg.append(m[:a]); dg.append(m[a:b]); te.append(m[b:])
    return np.concatenate(eg), np.concatenate(dg), np.concatenate(te)
