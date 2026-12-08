"""Ortak yardımcılar: bellek ölçümü, ön işleme Pipeline'ı, skorlayıcılar ve CV özetleri."""
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, make_scorer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config as C


# ---------------------------------------------------------------- Bellek
def mem_mb(df: pd.DataFrame) -> float:
    """DataFrame'in gerçek (deep) bellek kullanımı, MB."""
    return df.memory_usage(deep=True).sum() / 1024**2


# ---------------------------------------------------------------- Ön işleme
class QuantileClipper(BaseEstimator, TransformerMixin):
    """Aykırı değer kırpma: alt/üst yüzdelikleri YALNIZCA fit edilen veriden öğrenir.

    Pipeline içinde kullanıldığı için her CV katmanında yeniden öğrenilir (sızıntı yok).
    """

    def __init__(self, lower=0.001, upper=0.999):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def to_object_nan(X):
    """Metin sütunlarını object tipine çevirir, pd.NA'yı np.nan yapar (SimpleImputer uyumu).
    Parquet okuma biçimine göre pandas 'string' tipi pd.NA döndürebildiği için gereklidir."""
    X = pd.DataFrame(X).astype(object)
    return X.where(X.notna(), np.nan)


def build_preprocessor(num_features=None, cat_features=None, min_frequency=500, dense=False):
    """Sayısal: kırp → medyanla doldur (+eksiklik göstergesi) → ölçekle.
    Kategorik: 'unknown' ile doldur → one-hot (seyrek düzeyler 'infrequent' altında toplanır).
    dense=True: k-NN için yoğun matris döndürür (BLAS ile çok daha hızlı mesafe hesabı).
    """
    num_features = num_features or C.NUM_FEATURES
    cat_features = cat_features or C.CAT_FEATURES
    num_pipe = Pipeline([
        ("clip", QuantileClipper()),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("as_object", FunctionTransformer(to_object_nan, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency,
                                 sparse_output=not dense)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_features),
        ("cat", cat_pipe, cat_features),
    ], sparse_threshold=0.0 if dense else 0.3)


# ---------------------------------------------------------------- Değerlendirme
def _pr_auc_minority(y_true, y_proba_pos):
    """Negatif sınıfın (ultra işlenmemiş) PR-AUC'si: azınlık sınıftaki başarıyı ölçer."""
    y_true = np.asarray(y_true)
    return average_precision_score(1 - y_true, 1 - np.asarray(y_proba_pos))


SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc_upf": "average_precision",  # pozitif sınıf (ultra işlenmiş) PR-AUC
    "pr_auc_non_upf": make_scorer(_pr_auc_minority, response_method="predict_proba"),
    "f1_macro": "f1_macro",
    "balanced_accuracy": "balanced_accuracy",
}
REFIT_METRIC = "f1_macro"


def get_cv():
    """Tüm modellerin kullandığı AYNI katmanlar (sabit random_state)."""
    return StratifiedKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.RANDOM_STATE)


def summarize_search(search, model_name):
    """GridSearchCV'nin en iyi yapılandırması için ortalama ± std tablosu."""
    res = pd.DataFrame(search.cv_results_)
    best = res.loc[search.best_index_]
    rows = {"model": model_name, "best_params": json.dumps(search.best_params_, default=str)}
    for m in SCORING:
        rows[f"{m}_mean"] = best[f"mean_test_{m}"]
        rows[f"{m}_std"] = best[f"std_test_{m}"]
    rows["fit_time_s"] = best["mean_fit_time"]
    return pd.DataFrame([rows])


def summarize_cross_validate(cv_out, model_name, params="-"):
    """cross_validate çıktısı için aynı biçimde özet."""
    rows = {"model": model_name, "best_params": params}
    for m in SCORING:
        vals = cv_out[f"test_{m}"]
        rows[f"{m}_mean"] = float(np.mean(vals))
        rows[f"{m}_std"] = float(np.std(vals))
    rows["fit_time_s"] = float(np.mean(cv_out["fit_time"]))
    return pd.DataFrame([rows])


def fmt_mean_std(df):
    """Rapor tablosu için 'ortalama ± std' metinleri."""
    out = df[["model"]].copy()
    for m in SCORING:
        out[m] = df[f"{m}_mean"].map("{:.3f}".format) + " ± " + df[f"{m}_std"].map("{:.3f}".format)
    return out
