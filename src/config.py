"""Proje genelindeki sabitler: yollar, sütun listeleri, rastgelelik ve örneklem boyutları.

Tüm notebook'lar bu dosyayı kullanır; bir ayarı değiştirmek gerekirse yalnızca burası değişir.
"""
from pathlib import Path

# ---------------------------------------------------------------- Yollar
ROOT = Path(__file__).resolve().parents[1]
DATA_URL = (
    "https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz"
)
RAW_PATH = ROOT / "data" / "raw" / "en.openfoodfacts.org.products.csv.gz"
INTERIM_PATH = ROOT / "data" / "interim" / "off_nova.parquet"
TRAIN_PATH = ROOT / "data" / "processed" / "train.parquet"
TEST_PATH = ROOT / "data" / "processed" / "test.parquet"
CV_SAMPLE_PATH = ROOT / "data" / "processed" / "cv_sample.parquet"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"

# ---------------------------------------------------------------- Rastgelelik ve boyutlar
RANDOM_STATE = 42
TEST_SIZE = 0.20          # en başta ayrılan test kümesi
N_SPLITS = 5              # tabakalı k-katlı çapraz doğrulama
CHUNKSIZE = 200_000       # ham dosya kaç satırlık parçalarla okunacak
CV_SAMPLE_SIZE = 100_000  # tüm modellerin karşılaştırıldığı ortak CV örneklemi (eğitimden)
KNN_FIT_SIZE = 100_000    # k-NN son modeli bu kadar eğitim satırıyla kurulur (hesap maliyeti)
CACHE_DIR = ROOT / "models" / "cache"   # Pipeline önbelleği: aynı katmanda ön işleme tekrar hesaplanmaz

# ---------------------------------------------------------------- Ortak değerlendirme protokolü
# Tüm üyeler aynı 4 ölçütü kullanır; birincil ölçüt makro F1.
PRIMARY_METRIC = "f1_macro"
METRIC_LABELS = {
    "f1_macro": "Makro F1",
    "balanced_accuracy": "Dengeli doğruluk",
    "roc_auc": "ROC AUC",
    "pr_auc_minority": "PR-AUC (az işlenmiş)",
}
# Üyelerin bireysel modelleme yolları (rapordaki ekip tablosu için)
MEMBERS = {
    "Sümeyye Nur Ünver": "Filtre: ANOVA F (SelectKBest)",
    "Hayrunnisa Akhan": "Gömülü: L1 lojistik regresyon (SelectFromModel)",
}

# ---------------------------------------------------------------- Ham dosyadan okunacak sütunlar
# Sızıntı önlemi: içindekiler metni, katkı maddeleri, NOVA etiketleri, Nutri-Score ve
# Green-Score/Eco-Score alanları HİÇ okunmaz. Böylece modele yanlışlıkla girmeleri imkânsızdır.
NUTRIENTS = [
    "energy-kcal_100g",
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
]
QUANTITY_COLS = ["product_quantity", "serving_quantity"]
TEXT_COLS = [
    "code",              # barkod: yalnızca tekrar temizliği için
    "brands",
    "countries_tags",
    "labels_tags",
    "pnns_groups_1",
    "pnns_groups_2",
]
TARGET_SOURCE = "nova_group"
USECOLS = TEXT_COLS + QUANTITY_COLS + NUTRIENTS + [TARGET_SOURCE]

# Bilerek dışarıda bırakılan (sızıntı riski taşıyan) alanlar: rapor için belgelenir.
LEAKAGE_EXCLUDED = [
    "ingredients_text", "ingredients_tags", "ingredients_analysis_tags",
    "additives_n", "additives", "additives_tags", "additives_en",
    "nova_groups", "nova_groups_tags",
    "nutriscore_score", "nutriscore_grade", "nutrition-score-fr_100g",
    "ecoscore_score", "ecoscore_grade", "environmental_score_score",
    "environmental_score_grade", "nutrient_levels_tags",
    "categories", "categories_tags", "categories_en", "main_category",
    "main_category_en",
]

# ---------------------------------------------------------------- Model öznitelikleri
DERIVED_NUM = [
    "sugar_carb_ratio",      # şeker / karbonhidrat
    "satfat_fat_ratio",      # doymuş yağ / toplam yağ
    "n_missing_nutrients",   # 8 besin değerinden kaçı boş
    "n_countries",           # kaç ülkede satılıyor
    "n_labels",              # kaç etiket ibaresi var
    "is_organic",            # organik ibaresi (0/1)
    "is_vegan",              # vegan ibaresi (0/1)
]
NUM_FEATURES = NUTRIENTS + QUANTITY_COLS + DERIVED_NUM
CAT_FEATURES = ["pnns_groups_1", "pnns_groups_2", "primary_country", "brand_main"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "y"  # 1 = az işlenmiş (NOVA 1–3, ilgilenilen sınıf), 0 = ultra işlenmiş (NOVA 4)
CLASS_NAMES = ["Ultra işlenmiş (NOVA 4)", "Az işlenmiş (NOVA 1–3)"]  # sıra: y = 0, y = 1

# Ek bilgi sütunları (modele girmez, analizde kullanılır)
AUX_COLS = ["code", "nova_group"]
