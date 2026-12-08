# Ultra İşlenmiş Gıda Tahmini — Open Food Facts

**FET445 Veri Madenciliği · Final Projesi · Grup: NovaFour**

| Ekip üyesi | Öğrenci no | Sorumluluk |
|---|---|---|
| Sümeyye Nur Ünver | 23040301017 | Veri edinimi ve bellek optimizasyonu (NB1), baseline + lojistik regresyon + k-NN (NB3) |
| Hayrunnisa Akhan | 23040301107 | Temizleme, öznitelik türetme ve EDA (NB2), karar ağacı (NB4), test değerlendirmesi ve yorumlama (NB5) |

**Rapor:** `report/…_FET445_ProjectReport.pdf` · **Sunum videosu:** [YouTube bağlantısı eklenecek] · `report/…_FET445_Presentation.mp4`

## Araştırma sorusu
Bir gıda ürününün ultra işlenmiş (NOVA 4) olup olmadığı, yalnızca besin değerleri tablosu ve temel etiket bilgileri kullanılarak tahmin edilebilir mi; bu ayrımı en çok hangi özellikler belirler?

- **Rota:** sınıflandırma (ikili: NOVA 4 = 1, NOVA 1–3 = 0)
- **Yöntemler:** çoğunluk sınıfı (baseline), lojistik regresyon, k-NN, karar ağacı
- **Değerlendirme:** %20 tabakalı test kümesi (bir kez kullanılır) + eğitimde tabakalı 5 katlı çapraz doğrulama; ROC AUC, PR-AUC, makro F1, dengeli doğruluk (ortalama ± std)

## Klasör yapısı
```
├── notebooks/          # numaralı notebook'lar (sırayla çalıştırılır)
├── src/
│   ├── config.py       # yollar, sütun listeleri, random_state, örneklem boyutları
│   └── utils.py        # ön işleme Pipeline'ı, skorlayıcılar, yardımcılar
├── data/               # (Git'e yüklenmez) raw/ → interim/ → processed/
├── models/             # (Git'e yüklenmez) eğitilmiş modeller
├── results/            # rapora giren tablolar (CSV)
├── figures/            # rapora giren grafikler (PNG)
└── report/             # rapor PDF ve sunum videosu
```

## Kurulum
Python 3.10 veya üstü gerekir.
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Veri
- **Kaynak:** Open Food Facts tam ürün dökümü, https://world.openfoodfacts.org/data
- **Dosya:** `en.openfoodfacts.org.products.csv.gz` (sekmeyle ayrılmış, ~1 GB sıkıştırılmış, ~9 GB açık)
- **Lisans:** Open Database License (ODbL) 1.0; içerik: Database Contents License
- **Edinme:** Notebook 1 dosyayı otomatik indirir ve `data/raw/` klasörüne koyar. İndirme tarihi `data/raw/DOWNLOAD_DATE.txt` dosyasına yazılır. Döküm her gece güncellendiği için sonuçlar bu tarihteki sürüme aittir.
- Ham veri GitHub'a **yüklenmez** (100 MB sınırı).

## Sonuçları yeniden üretme
Notebook'ları `notebooks/` klasöründen **sırayla** çalıştırın:

| # | Notebook | Ne yapar | Yaklaşık süre* |
|---|---|---|---|
| 1 | `…_FET445_1.ipynb` | İndirme, parça parça okuma, bellek optimizasyonu → `data/interim/off_nova.parquet` | indirme + 10–20 dk |
| 2 | `…_FET445_2.ipynb` | Temizlik, öznitelik türetme, test ayrımı, EDA → `data/processed/` | 2–5 dk |
| 3 | `…_FET445_3.ipynb` | Baseline, lojistik regresyon, k-NN (CV + son model) | 15–40 dk |
| 4 | `…_FET445_4.ipynb` | Karar ağacı (CV + son model) | 5–15 dk |
| 5 | `…_FET445_5.ipynb` | CV karşılaştırması, testte tek değerlendirme, yorumlama | 10–30 dk |

\* 8 GB RAM'li sıradan bir dizüstü bilgisayar için tahmindir.

Tüm rastgele işlemler `random_state=42` kullanır. Ayarlar `src/config.py` dosyasındadır. Daha zayıf bir bilgisayarda `CV_SAMPLE_SIZE` ve `KNN_FIT_SIZE` değerleri düşürülebilir (bu durumda raporda belirtilmelidir).

## Sızıntı önlemleri
İçindekiler metni, katkı maddesi alanları, NOVA etiketleri, Nutri-Score ve Eco-Score/Green-Score alanları **ham dosyadan hiç okunmaz** (`src/config.py` → `LEAKAGE_EXCLUDED`). Tüm ön işleme Pipeline içinde, her katmanda yalnızca eğitim kısmından öğrenilir. Test kümesi en başta ayrılır ve yalnızca Notebook 5'te bir kez kullanılır.

## Atıflar
[1] Open Food Facts, "Open Food Facts product database," [Çevrimiçi]. Erişim: https://world.openfoodfacts.org/data. Lisans: ODbL 1.0.
[2] C. A. Monteiro vd., "Ultra-processed foods: what they are and how to identify them," *Public Health Nutrition*, cilt 22, sayı 5, ss. 936–941, 2019.
[3] F. Pedregosa vd., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, cilt 12, ss. 2825–2830, 2011.
