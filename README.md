# Az İşlenmiş Gıda Tahmini (NOVA 1–3) · Open Food Facts

**FET445 Veri Madenciliği · Final Projesi · Grup: NovaFour**

**Rapor:** `report/…_FET445_ProjectReport.pdf` · **Sunum videosu:** [YouTube](https://www.youtube.com/watch?v=Y71VNhxqEOs) · MP4 video ve veri seti: [Releases v1.0](https://github.com/sumeyyeunver/FET445-NovaFour/releases/tag/v1.0)

## Araştırma sorusu
Bir gıda ürününün az işlenmiş (NOVA 1–3) olup olmadığı, yalnızca besin değerleri tablosu ve temel etiket bilgileri kullanılarak tahmin edilebilir mi? Az işlenmiş ürünleri ultra işlenmişlerden en çok hangi özellikler ayırır?

- **Rota:** sınıflandırma (ikili: az işlenmiş NOVA 1–3 = 1, ultra işlenmiş NOVA 4 = 0; ilgilenilen sınıf az işlenmiş ürünler)
- **Veri:** Open Food Facts tam dökümü; temizlikten sonra 1.086.694 ürün, 21 öznitelik

## Ekip ve modelleme yolları
Ekip ortak bir veri temeli (Notebook 1–2) ve ortak bir değerlendirme protokolü kullanır, ardından her üye kendi modelleme yolunu izler. Yollar Notebook 5'te karşılaştırılır.

| Ekip üyesi | Öğrenci no | Ortak adım | Öznitelik seçimi | Temel modeller | Topluluk modelleri |
|---|---|---|---|---|---|
| Sümeyye Nur Ünver | 23040301017 | Veri edinimi ve bellek optimizasyonu (NB1) | Filtre: ANOVA F (`SelectKBest`) | Lojistik regresyon, k-NN | Rastgele orman, Extra Trees |
| Hayrunnisa Akhan | 23040301107 | Temizlik, öznitelik türetme, veri sözlüğü, EDA (NB2) | Gömülü: L1 lojistik regresyon (`SelectFromModel`) | Karar ağacı, Gaussian Naive Bayes | LightGBM, HistGradientBoosting |

Her iki üye de aynı kukla modeli (`DummyClassifier`, çoğunluk sınıfı) raporlar. Ekip karşılaştırmasını (NB5) Hayrunnisa Akhan hazırlamıştır.

## Ortak değerlendirme protokolü
- **Bölme:** tek, ortak, tabakalı %80 eğitim / %20 test bölmesi (`random_state = 42`). Test kümesi model seçimi bittikten sonra, NB3 ve NB4'ün son bölümlerinde **bir kez** kullanılır.
- **Çapraz doğrulama:** eğitimden alınan ortak 100.000 satırlık örneklemde aynı tabakalı 5 katman.
- **Ölçütler:** makro F1 (**birincil**), dengeli doğruluk, ROC AUC, azınlık sınıfı (NOVA 1–3) PR-AUC; ortalama ± standart sapma.
- **Pipeline:** ön işleme (kırpma, medyanla doldurma + eksiklik göstergesi, ölçekleme, one-hot), öznitelik seçimi ve model tek bir scikit-learn Pipeline'ında; hepsi her katmanda yalnızca eğitim kısmından öğrenilir. Sınıf dengesizliği katların içinde `class_weight` ile ele alınır.
- Ortak ayarlar `src/config.py`, ortak protokol fonksiyonları `src/utils.py` dosyasındadır.

## Klasör yapısı
```
├── notebooks/          # numaralı notebook'lar (sırayla çalıştırılır, çıktılarıyla kaydedilmiştir)
├── src/
│   ├── config.py       # yollar, sütun listeleri, random_state, ölçütler, üyelerin yolları
│   └── utils.py        # ön işleme Pipeline'ı, ortak protokol, karşılaştırma tablosu
├── data/               # (Git'e yüklenmez) raw/ → interim/ → processed/
├── models/             # (Git'e yüklenmez) eğitilmiş modeller ve Pipeline önbelleği
├── results/            # rapora giren tablolar (CSV)
├── figures/            # rapora giren grafikler (PNG)
├── dataset/            # veri seti notu (off_nova.parquet → Releases v1.0)
└── report/             # rapor PDF ve PowerPoint sunumu (MP4 video → Releases v1.0)
```

## Kurulum
Python 3.10–3.13 gerekir.
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Veri
- **Kaynak:** Open Food Facts tam ürün dökümü, https://world.openfoodfacts.org/data
- **Dosya:** `en.openfoodfacts.org.products.csv.gz` (sekmeyle ayrılmış, ~1 GB sıkıştırılmış, ~9 GB açık)
- **Lisans:** Open Database License (ODbL) 1.0; içerik: Database Contents License
- **Edinme:** Notebook 1 dosyayı otomatik indirir ve `data/raw/` klasörüne koyar. İndirme tarihi `data/raw/DOWNLOAD_DATE.txt` dosyasına yazılır. Döküm her gece güncellendiği için sonuçlar bu tarihteki sürüme aittir.
- Ham veri GitHub'a **yüklenmez** (100 MB sınırı). Onun yerine NB1'in ürettiği işlenmiş veri dosyası (`off_nova.parquet`, 43 MB) deponun [Releases v1.0](https://github.com/sumeyyeunver/FET445-NovaFour/releases/tag/v1.0) bölümünde. Notebook'ları ham veriyi indirmeden çalıştırmak için bu dosyayı `data/interim/` klasörüne kopyalayıp NB2'den başlayın.

## Sonuçları yeniden üretme
Notebook'ları `notebooks/` klasöründen **sırayla** ve her birini baştan sona (**Kernel → Restart Kernel and Run All Cells**) çalıştırın:

| # | Notebook | Yazan | Ne yapar | Yaklaşık süre* |
|---|---|---|---|---|
| 1 | `SumeyyeNurUnver_…_FET445_1.ipynb` | Sümeyye | İndirme, parça parça okuma, bellek optimizasyonu → `data/interim/` | indirme + 10–20 dk |
| 2 | `HayrunnisaAkhan_…_FET445_2.ipynb` | Hayrunnisa | Temizlik, öznitelik türetme, veri sözlüğü, test ayrımı, EDA → `data/processed/` | 2–5 dk |
| 3 | `SumeyyeNurUnver_…_FET445_3.ipynb` | Sümeyye | ANOVA F seçimi; kukla, lojistik regresyon, k-NN, rastgele orman, Extra Trees; karşılaştırma tablosu; test | 30–60 dk |
| 4 | `HayrunnisaAkhan_…_FET445_4.ipynb` | Hayrunnisa | L1 seçimi; kukla, karar ağacı, Naive Bayes, LightGBM, HistGradientBoosting; karşılaştırma tablosu; test | 30–60 dk |
| 5 | `HayrunnisaAkhan_…_FET445_5.ipynb` | Hayrunnisa | Ekip tablosu, en iyi kombinasyon, hatalar, öznitelik önemi, alt gruplar, marka sağlamlık testi | 5–15 dk |

\* Sıradan bir dizüstü bilgisayar için tahmindir. Daha zayıf bir bilgisayarda `src/config.py` içindeki `CV_SAMPLE_SIZE` düşürülebilir (bu durumda raporda belirtilmelidir).

## Sızıntı önlemleri
İçindekiler metni, katkı maddesi alanları, NOVA etiketleri, Nutri-Score, Eco-Score/Green-Score ve ayrıntılı kategori alanları **ham dosyadan hiç okunmaz** (`src/config.py` → `LEAKAGE_EXCLUDED`). Ön işleme ve öznitelik seçimi Pipeline içinde, her katmanda yalnızca eğitim kısmından öğrenilir.

## Atıflar
[1] Open Food Facts, "Open Food Facts product database," [Çevrimiçi]. Erişim: https://world.openfoodfacts.org/data. Lisans: ODbL 1.0.
[2] C. A. Monteiro vd., "Ultra-processed foods: what they are and how to identify them," *Public Health Nutrition*, cilt 22, sayı 5, ss. 936–941, 2019.
[3] F. Pedregosa vd., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, cilt 12, ss. 2825–2830, 2011.
[4] G. Ke vd., "LightGBM: A highly efficient gradient boosting decision tree," *Advances in Neural Information Processing Systems*, cilt 30, 2017.
