import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
YUZDE = FuncFormatter(lambda v, _: f"%{v:.0f}")

C1, C2, C3 = "#1184A0", "#C8452B", "#8E6FBF"          # dogrulanmis kategorik
DUSUK, HEDEF, YUKSEK = "#C0392B", "#2E9E6B", "#E08A3C"  # durum renkleri
GRI, IZGARA, YAZI = "#9AA7AE", "#E4E9EC", "#2B3A42"
D = "/home/claude/sekil"

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "text.color": YAZI,
    "axes.labelcolor": YAZI, "xtick.color": YAZI, "ytick.color": YAZI,
    "axes.edgecolor": GRI, "axes.linewidth": 0.7, "grid.color": IZGARA, "grid.linewidth": 0.7,
    "axes.grid": True, "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
def sade(ax, x=True):
    for k in ("top","right"): ax.spines[k].set_visible(False)
    ax.grid(axis="y" if x else "x"); ax.grid(axis="x" if x else "y", visible=False)

veri = pd.read_csv("/home/claude/azt/azt1d_hazir.csv", parse_dates=["zaman"])
S = json.load(open("/home/claude/azt/sonuclar.json"))
E = json.load(open("/home/claude/azt/ek_sonuclar.json"))

# ---------- Sekil 1: glikoz dagilimi ----------
g = veri.glikoz.dropna()
hipo, hedef, yuksek = (g<70).mean()*100, ((g>=70)&(g<=180)).mean()*100, (g>180).mean()*100
f, ax = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios":[1.75,1]})
ax[0].hist(g, bins=80, color=C1, edgecolor="white", linewidth=0.2)
for v, r, t in [(70, DUSUK, "70"), (180, YUKSEK, "180")]:
    ax[0].axvline(v, color=r, ls="--", lw=1.4)
    ax[0].annotate(t, (v, ax[0].get_ylim()[1]*0.95), color=r, fontsize=8, ha="center",
                   bbox=dict(fc="white", ec="none", pad=1))
ax[0].set_xlabel("Glikoz (mg/dL)"); ax[0].set_ylabel("Ölçüm sayısı"); sade(ax[0])
d = [hipo, hedef, yuksek]
b = ax[1].bar(["Düşük\n<70","Hedef\n70–180","Yüksek\n>180"], d, color=[DUSUK,HEDEF,YUKSEK], width=.62)
for r, v in zip(b, d):
    ax[1].text(r.get_x()+r.get_width()/2, v+1.6, f"%{v:.1f}".replace(".",","), ha="center", fontsize=8.5, fontweight="bold")
ax[1].set_ylim(0, 92); ax[1].set_ylabel("Ölçümlerin payı"); ax[1].yaxis.set_major_formatter(YUZDE)
sade(ax[1])
f.savefig(f"{D}/sekil1.png"); plt.close(f); print("sekil1")

# ---------- Sekil 2: bir hastanin bir gunu ----------
h = veri[veri.hasta==1].copy()
bas = h[h.karbonhidrat_g>0].zaman.iloc[3].floor("D")
d = h[(h.zaman>=bas)&(h.zaman<bas+pd.Timedelta("1D"))]
f, ax = plt.subplots(figsize=(7.4, 2.6))
ax.axhspan(70, 180, color=HEDEF, alpha=.10, lw=0)
ax.plot(d.zaman, d.glikoz, lw=2, color=C1, solid_capstyle="round")
ax.axhline(70, color=DUSUK, ls="--", lw=1)
ogun = d[d.karbonhidrat_g>0].sort_values("zaman")
for _, r in ogun.iterrows():
    ax.axvline(r.zaman, color=C2, alpha=.40, lw=1)
son = None
for _, r in ogun.iterrows():                      # etiketleri yalnizca ayrik ve kayda deger ogunlere koy
    if r.karbonhidrat_g < 15: continue
    if son is not None and (r.zaman-son).total_seconds() < 5400: continue
    ax.annotate(f"{r.karbonhidrat_g:.0f} g", (r.zaman, 322), ha="center", fontsize=7.5,
                color=C2, fontweight="bold", bbox=dict(fc="white", ec="none", pad=0.8))
    son = r.zaman
ins = d[d.insulin_ogun_u>0].sort_values("zaman")
ax.scatter(ins.zaman, [44]*len(ins), marker="^", s=26, color=C3, zorder=4, clip_on=False)
son = None
for _, r in ins.iterrows():
    if r.insulin_ogun_u < 3: continue
    if son is not None and (r.zaman-son).total_seconds() < 5400: continue
    ax.annotate(f"{r.insulin_ogun_u:.1f} Ü".replace(".",","), (r.zaman, 60), ha="center",
                fontsize=7.5, color=C3, fontweight="bold", bbox=dict(fc="white", ec="none", pad=0.8))
    son = r.zaman
ax.set_ylim(28, 345); ax.set_ylabel("Glikoz (mg/dL)")
ax.set_xlabel("Saat"); sade(ax)
import matplotlib.dates as md
ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M")); ax.xaxis.set_major_locator(md.HourLocator(interval=3))
ax.annotate("öğün karbonhidratı", (0.015,0.93), xycoords="axes fraction", color=C2, fontsize=8, fontweight="bold")
ax.annotate("öğün insülini ▲", (0.015,0.045), xycoords="axes fraction", color=C3, fontsize=8, fontweight="bold")
f.savefig(f"{D}/sekil2.png"); plt.close(f); print("sekil2")

# ---------- Sekil 3: model karsilastirmasi ----------
adlar = ["Kalıcılık","Ridge","1D-CNN","LSTM","LSTM (öğün/insülin yok)"]
anahtar = ["Kalicilik","Ridge","1D-CNN","LSTM","LSTM (yalniz glikoz)"]
v30 = [S["ufuklar"]["30"]["modeller"][k]["rmse"] for k in anahtar]
v60 = [S["ufuklar"]["60"]["modeller"][k]["rmse"] for k in anahtar]
y = np.arange(len(adlar)); yuk = 0.36
f, ax = plt.subplots(figsize=(7.4, 2.9))
b1 = ax.barh(y-yuk/2-0.012, v30, yuk, color=C1, label="30 dakika")
b2 = ax.barh(y+yuk/2+0.012, v60, yuk, color=C3, label="60 dakika")
for bars, vals in ((b1,v30),(b2,v60)):
    for r, v in zip(bars, vals):
        ax.text(v+0.45, r.get_y()+r.get_height()/2, f"{v:.2f}".replace(".",","),
                va="center", fontsize=8, color=YAZI)
ax.set_yticks(y); ax.set_yticklabels(adlar); ax.invert_yaxis()
ax.set_xlabel("Test hatası — RMSE (mg/dL), düşük olan daha iyi"); ax.set_xlim(0, 41)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2); sade(ax, x=False)
f.savefig(f"{D}/sekil3.png"); plt.close(f); print("sekil3")

# ---------- Sekil 4: veri miktarinin etkisi ----------
f, ax = plt.subplots(figsize=(4.6, 2.7))
ad = ["HUPA-UCM\n18.219 örnek","AZT1D\n65.482 örnek"]; kaz = [1.8, 3.9]
b = ax.bar(ad, kaz, color=[GRI, C1], width=.5)
for r, v in zip(b, kaz):
    ax.text(r.get_x()+r.get_width()/2, v+0.12, f"%{v}".replace(".",","),
            ha="center", fontsize=11, fontweight="bold", color=YAZI)
ax.set_ylabel("LSTM'in Ridge'e üstünlüğü"); ax.set_ylim(0, 4.7)
ax.yaxis.set_major_formatter(YUZDE); sade(ax)
f.savefig(f"{D}/sekil4.png"); plt.close(f); print("sekil4")

# ---------- Sekil 5: ornek test gunu ----------
z = np.load("/home/claude/azt/slayt_egri.npz", allow_pickle=True)
ger, tah, saat = z["gercek"], z["tah"], z["saat"]
f, ax = plt.subplots(figsize=(7.4, 2.6))
ax.axhspan(70, 180, color=HEDEF, alpha=.10, lw=0)
ax.plot(saat, ger, lw=2, color=C1, label="Ölçülen glikoz", solid_capstyle="round")
ax.plot(saat, tah, lw=2, color=C2, label="LSTM tahmini (30 dk önceden)", solid_capstyle="round")
ax.axhline(70, color=DUSUK, ls="--", lw=1)
ax.set_xlabel("Saat"); ax.set_ylabel("Glikoz (mg/dL)")
ax.set_xticks(range(0,25,3)); ax.set_xlim(saat.min(), saat.max())
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2); sade(ax)
f.savefig(f"{D}/sekil5.png"); plt.close(f); print("sekil5")

# ---------- Sekil 6: buzusme ----------
t = np.load("/home/claude/azt/tah_30.npz")
f, ax = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios":[1.15,1]})
kn = dict(bins=90, histtype="stepfilled", alpha=.55, lw=1.4)
ax[0].hist(t["y"], color=C1, edgecolor=C1, label=f"Gerçek değişim (sd {t['y'].std():.1f})".replace(".",","), **kn)
ax[0].hist(t["tah"], color=C2, edgecolor=C2, label=f"Modelin tahmini (sd {t['tah'].std():.1f})".replace(".",","), **kn)
ax[0].set_xlabel("30 dakikadaki değişim (mg/dL)"); ax[0].set_ylabel("Pencere sayısı")
ax[0].set_xlim(-110, 110); ax[0].set_ylim(0, ax[0].get_ylim()[1]*1.28)
ax[0].legend(loc="upper left"); sade(ax[0])
gx, gy = t["g0"]+t["y"], t["g0"]+t["tah"]
ax[1].scatter(gx, gy, s=2.5, alpha=.10, color=C1, linewidths=0, rasterized=True)
lim = [35, 340]
ax[1].plot(lim, lim, color=GRI, ls="--", lw=1.1)
ax[1].axvline(70, color=DUSUK, ls=":", lw=1.2); ax[1].axhline(70, color=DUSUK, ls=":", lw=1.2)
ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xlabel("Gerçek glikoz (mg/dL)"); ax[1].set_ylabel("Tahmin (mg/dL)")
ax[1].annotate("yakalanması gereken düşüşler", xy=(58, 62), xytext=(118, 92),
               fontsize=7.5, color=DUSUK, ha="left", va="center",
               arrowprops=dict(arrowstyle="->", color=DUSUK, lw=1,
                               connectionstyle="arc3,rad=-0.25"))
sade(ax[1]); ax[1].grid(axis="x")
f.savefig(f"{D}/sekil6.png"); plt.close(f); print("sekil6")

# ---------- Sekil 7: hipoglisemi yakalama ----------
f, ax = plt.subplots(figsize=(4.9, 2.7))
x = np.arange(2); w = 0.33
l = [E["hipo_30"]["LSTM"]["duyarlilik"]*100, E["hipo_60"]["LSTM"]["duyarlilik"]*100]
k = [E["hipo_30"]["Kalicilik"]["duyarlilik"]*100, E["hipo_60"]["Kalicilik"]["duyarlilik"]*100]
b1 = ax.bar(x-w/2-0.012, l, w, color=C2, label="LSTM")
b2 = ax.bar(x+w/2+0.012, k, w, color=GRI, label="Kalıcılık")
for bars, vals in ((b1,l),(b2,k)):
    for r, v in zip(bars, vals):
        ax.text(r.get_x()+r.get_width()/2, v+1.1, f"%{v:.0f}", ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(["30 dakika","60 dakika"])
ax.set_ylabel("Yakalanan düşüşler"); ax.set_ylim(0, 46)
ax.yaxis.set_major_formatter(YUZDE); ax.legend(loc="upper right"); sade(ax)
f.savefig(f"{D}/sekil7.png"); plt.close(f); print("sekil7")
print("bitti")
