# Tip 1 Diyabette Kısa Vadeli Kan Glikozu Tahmini

Tip 1 diyabet hastalarında sürekli glikoz ölçümü (CGM), öğün ve insülin
kayıtlarından **30 ve 60 dakika sonraki kan şekerini** tahmin eden derin
öğrenme modelleri. İki bağımsız gerçek hasta veri setinde karşılaştırma.

Gazi Üniversitesi, Teknoloji Fakültesi, Bilgisayar Mühendisliği Bölümü
BMT 448 — Derin Öğrenmeye Giriş, dönem projesi
Berkay Tekin · 23181617020

---

## Ne yapıyor

Model son 2 saatlik pencereyi (24 ölçüm × 4 öznitelik: glikoz, karbonhidrat,
öğün insülini, düzeltme insülini) alır ve glikozun **o anki değere göre
değişimini** tahmin eder. Mutlak değer yerine farkın tahmin edilmesi,
modelin son ölçümü kopyalayarak "başarılı" görünmesini engeller.

Dört model karşılaştırılır:

| Model | Açıklama |
|---|---|
| Kalıcılık | "Şeker aynı kalır" — öğrenme yok, temel çizgi |
| Ridge | Doğrusal regresyon, aynı pencereyi düzleştirip kullanır |
| 1D-CNN | Zaman ekseninde evrişim, 22.945 parametre |
| LSTM | Yinelemeli ağ, 20.033 parametre |

## Sonuçlar

AZT1D test kümesi (14.044 pencere), üç tohumun ortalaması, mg/dL:

| Model | RMSE 30 dk | MAE 30 dk | RMSE 60 dk | MAE 60 dk |
|---|---|---|---|---|
| Kalıcılık | 23,04 | 16,74 | 36,80 | 27,46 |
| Ridge | 20,18 | 14,63 | 31,93 | 24,13 |
| 1D-CNN | 19,61 | 14,06 | 31,68 | 23,80 |
| **LSTM** | **19,40** | **13,85** | **31,13** | **23,41** |

Tohumlar arası standart sapma her satırda 0,19 mg/dL'nin altındadır.

**Dört bulgu:**

1. **Derin öğrenme basit yöntemleri geçiyor.** LSTM, kalıcılığı %16 geçiyor
   ve 24 hastanın hepsinde daha iyi. Ancak doğrusal Ridge'den farkı yalnızca %4.
2. **Bu üstünlük veriyle birlikte büyüyor.** Küçük veri setinde (HUPA-UCM)
   LSTM'in Ridge'e üstünlüğü %1,8; on kat büyük AZT1D'de %3,9.
3. **Öğün ve insülin bilgisi koşullu olarak yarıyor.** Dört kurulumun yalnızca
   birinde (AZT1D, 30 dakika) ölçülebilir katkı verdi. Kayıt sıklığı ve tahmin
   ufku birlikte uygun olmalı.
4. **İyi bir RMSE güvenli bir model demek değil.** RMSE'de kalıcılığı %16 geçen
   model, 70 mg/dL altındaki düşüşleri yakalamada onun dörtte biri kadar
   başarılı (%9'a karşı %37). Sebep ölçüldü: model ortalamaya büzüşüyor.

## Veri setleri

İkisi de kamuya açık, CC BY 4.0 lisanslı:

- **AZT1D** — Mayo Clinic Arizona, 24 hasta, ~300.000 ölçüm
  <https://data.mendeley.com/datasets/gk9m674wcx/1>
- **HUPA-UCM** — Universidad Complutense de Madrid, 24 hasta, 28.607 ölçüm
  <https://data.mendeley.com/datasets/3hbcscwz44/1>

`veri/azt1d_hazir.csv.gz` hazırlanmış hâldir: 5 dakikalık düzenli zaman
ızgarası, 291.669 satır. Defterden önce açın:

```bash
gunzip veri/azt1d_hazir.csv.gz
```

Ham Mendeley kayıtlarından yeniden üretmek için `kod/azt_hazirla.py`.

## Kurulum ve çalıştırma

```bash
pip install torch scikit-learn pandas numpy matplotlib
jupyter notebook defterler/glikoz_tahmini_azt1d.ipynb
```

Defterin başındaki `HIZLI = True` ayarı tek tohumla yaklaşık 2 dakikada
çalışır. Yukarıdaki tablo `HIZLI = False` (üç tohum) ile üretilmiştir;
GPU gerekmez, iki çekirdekli bir işlemcide ana deney 26 dakika sürer.

Betikleri doğrudan çalıştırmak için:

```bash
python kod/azt_deney.py     # ana deney: 4 model × 2 ufuk × 3 tohum
python kod/azt_ek.py        # ablasyon, çapraz doğrulama, hipoglisemi
python kod/sekil_kur.py     # rapordaki şekiller
```

## Dosya düzeni

```
kod/
  azt_hazirla.py   ham AZT1D kayıtlarını 5 dakikalık ızgaraya oturtur
  azt_veri.py      pencereleme, ölçekleme, hastaya göre zaman bölme
  modeller.py      kalıcılık, Ridge, 1D-CNN, LSTM tanımları
  azt_deney.py     ana deney
  azt_ek.py        ablasyon, çapraz doğrulama, hipoglisemi, ağırlıklı kayıp
  sekil_kur.py     raporun şekillerini üretir
defterler/
  glikoz_tahmini_azt1d.ipynb   baştan sona çalışan ana defter
  cikti_azt1d.ipynb            aynı defterin çalıştırılmış hâli
veri/                          hazırlanmış veri (gz) ve sonuç JSON'ları
sekiller/                      raporda kullanılan 7 şekil
```

## Yöntem notları

- **Veri bölme zamana göre**, rastgele değil. Peş peşe gelen pencereler
  neredeyse aynıdır; rastgele bölme test bilgisini eğitime sızdırır.
  Her hasta içinde %70 / %15 / %15 zaman sırasıyla ayrılır.
- **Görülmemiş hasta doğrulaması**: 6 turda 4'er hasta eğitimden tamamen
  çıkarıldı. LSTM yeni hastalarda da 24/24 kalıcılığı geçiyor, hata yalnızca
  %4 artıyor.
- **Hipoglisemi**, 70 mg/dL eşiğiyle ayrıca ölçüldü. MSE kaybı ortalamayı
  ödüllendirdiği için model nadir uç değerlere oynamıyor. Düşük hedeflere
  5 kat ağırlık vermek yakalamayı %9'dan %25'e çıkarıyor, RMSE 19,40'tan
  19,63'e yükseliyor.

## Lisans

Kod MIT lisanslıdır (`LICENSE`). Veri setleri kendi CC BY 4.0 lisansları
altındadır; kullanırken özgün yayınlara atıf veriniz.
