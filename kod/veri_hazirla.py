"""HUPA-UCM veri setini projeye hazırlar.
Kaynak: Hidalgo ve ark. (2024), Data in Brief 55:110559, doi 10.17632/3hbcscwz44.1
Kullanım: python veri_hazirla.py Final_merged.csv
1) Her hastanın ilk 14 günü alınır.
2) Sensör 15 dakikada bir ölçer; aradaki 5 dakikalık değerler doğrusal doldurulmuştur ve bir sonraki
   ölçümü içerir. Bu yüzden yalnızca :00 :15 :30 :45 satırları tutulur; karbonhidrat ve insülin toplanır.
3) Tam sayı olmayan glikoz, uzun boşlukta doldurulmuş değerdir: olculdu = 0.
4) carb_input porsiyondur (1 porsiyon = 10 g). Dört hastada değerler zaten gram görünüyor (en büyük değer > 15).
"""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1], parse_dates=["time"]).sort_values(["patient_id", "time"])
d = d[(d.time - d.groupby("patient_id").time.transform("min")).dt.days < 14].copy()
en_buyuk = d.groupby("patient_id").carb_input.transform("max")
d["karbonhidrat_g"] = d.carb_input * np.where(en_buyuk <= 15, 10, 1)
d["insulin_u"] = d.bolus_volume_delivered + d.basal_rate
d["zaman"] = d.time.dt.ceil("15min")
top = d.groupby(["patient_id", "zaman"])[["karbonhidrat_g", "insulin_u"]].sum()
g = d[d.time == d.zaman].set_index(["patient_id", "zaman"]).glucose
o = top.join(g.rename("glikoz"), how="inner").reset_index().rename(columns={"patient_id": "hasta"})
o["olculdu"] = (o.glikoz % 1 == 0).astype(int)
oran = o.groupby("hasta").olculdu.mean()
cikan = list(oran[oran < .2].index)
print("Çıkarılan hasta (neredeyse tamamı doldurulmuş):", cikan, oran[cikan].round(2).to_dict())
o = o[~o.hasta.isin(cikan)]
o[["hasta", "zaman", "glikoz", "karbonhidrat_g", "insulin_u", "olculdu"]].round(3).to_csv("glikoz_gercek_veri.csv", index=False)
print(len(o), "satır,", o.hasta.nunique(), "hasta, ölçülmüş %", round(100 * o.olculdu.mean(), 1))
