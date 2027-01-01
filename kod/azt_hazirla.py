import pandas as pd, numpy as np, glob, os, re
D = "/mnt/user-data/uploads/Downloads/AZT1D_veri"
CIK = "/home/claude/azt/azt1d_hazir.csv"
os.makedirs("/home/claude/azt", exist_ok=True)
fs = sorted(glob.glob(os.path.join(D,"Subject *.csv")), key=lambda p:int(re.search(r"(\d+)",os.path.basename(p)).group(1)))

def oku(f):
    d = pd.read_csv(f).rename(columns={"Readings (CGM / BGM)":"CGM"})
    d["t"] = pd.to_datetime(d["EventDateTime"])
    for c in ["Basal","CorrectionDelivered","TotalBolusInsulinDelivered","FoodDelivered","CarbSize","CGM"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.sort_values("t").reset_index(drop=True)

parcalar = []
rapor = []
for f in fs:
    h = int(re.search(r"(\d+)",os.path.basename(f)).group(1))
    d = oku(f)
    d["basal_ff"] = d["Basal"].ffill()
    d = d.set_index("t")
    # 5 dakikalik duzenli izgaraya otur
    g = pd.DataFrame(index=pd.date_range(d.index.min().floor("5min"), d.index.max().ceil("5min"), freq="5min"))
    g["glikoz"]      = d["CGM"].resample("5min").mean().reindex(g.index)
    g["karbonhidrat_g"] = d["CarbSize"].resample("5min").sum().reindex(g.index).fillna(0)
    g["insulin_ogun_u"] = d["FoodDelivered"].resample("5min").sum().reindex(g.index).fillna(0)
    g["insulin_duzeltme_u"] = d["CorrectionDelivered"].resample("5min").sum().reindex(g.index).fillna(0)
    g["bazal_u_sa"]  = d["basal_ff"].resample("5min").last().reindex(g.index).ffill()
    g["olculdu"]     = g["glikoz"].notna().astype(int)
    # kisa bosluklari (<=20 dk) doldur, uzunlari bos birak
    g["glikoz"] = g["glikoz"].interpolate(limit=4, limit_area="inside")
    g = g.reset_index().rename(columns={"index":"zaman"})
    g.insert(0,"hasta",h)
    gun = (g.zaman.max()-g.zaman.min()).total_seconds()/86400
    rapor.append(dict(hasta=h, izgara=len(g), olculdu=int(g.olculdu.sum()),
                      kapsama=round(100*g.olculdu.mean(),1), gun=round(gun,1),
                      ogun=int((g.karbonhidrat_g>0).sum())))
    parcalar.append(g)

veri = pd.concat(parcalar, ignore_index=True)
r = pd.DataFrame(rapor)
pd.set_option("display.width",200)
print(r.to_string(index=False))
print("\nTOPLAM izgara satiri:", len(veri), "| olculmus:", int(veri.olculdu.sum()),
      "| kapsama %", round(100*veri.olculdu.mean(),1))
print("ogun kaydi:", int((veri.karbonhidrat_g>0).sum()), "| gun toplam:", round(r.gun.sum()))
# ogun kaydi olmayan hastayi dus
dus = r[r.ogun < 20].hasta.tolist()
print("\nDUSULEN hastalar (20'den az ogun):", dus)
veri = veri[~veri.hasta.isin(dus)].reset_index(drop=True)
print("kalan hasta:", veri.hasta.nunique(), "| satir:", len(veri))
veri.to_csv(CIK, index=False)
print("\nyazildi:", CIK, os.path.getsize(CIK)//1024, "KB")
print(veri.head(3).to_string(index=False))
