"""Ortak yardımcılar: bellek ölçümü, ön işleme Pipeline'ı, ortak değerlendirme protokolü,
karşılaştırma tabloları ve otomatik yorum.

Bu dosya tüm üyelerin aynı protokolü kullanmasını garanti eder (aynı katmanlar, aynı ölçütler).
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             make_scorer, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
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


# ---------------------------------------------------------------- Ortak değerlendirme protokolü
def _pr_auc_minority(y_true, y_proba_pos):
    """Pozitif ve azınlık sınıf olan az işlenmiş ürünlerin (NOVA 1–3, y=1) PR-AUC'si."""
    return average_precision_score(np.asarray(y_true), np.asarray(y_proba_pos))


# Tüm üyelerin kullandığı 4 ölçüt (birincil: makro F1)
SCORING = {
    "f1_macro": "f1_macro",
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc": "roc_auc",
    "pr_auc_minority": make_scorer(_pr_auc_minority, response_method="predict_proba"),
}
METRICS = list(SCORING)
REFIT_METRIC = C.PRIMARY_METRIC


def anova_f(X, y):
    """ANOVA F puanı (f_classif); sabit sütunlarda oluşan 0/0 uyarılarını bastırır, NaN puanı 0 yapar."""
    from sklearn.feature_selection import f_classif
    with np.errstate(divide="ignore", invalid="ignore"):
        f, p = f_classif(X, y)
    return np.nan_to_num(f), np.nan_to_num(p, nan=1.0)


def get_cv():
    """Tüm üyelerin kullandığı AYNI 5 katman (sabit random_state)."""
    return StratifiedKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.RANDOM_STATE)


def make_pipe(model, selector="passthrough", dense=False, cache=True):
    """Ön işleme → öznitelik seçimi → model. Seçim de Pipeline içinde, her katmanda yeniden öğrenilir.
    cache=True: aynı katmandaki ön işleme ve seçim sonuçları diske önbelleklenir (hız için)."""
    from joblib import Memory
    memory = Memory(str(C.CACHE_DIR), verbose=0) if cache else None
    return Pipeline([("prep", build_preprocessor(dense=dense)),
                     ("select", selector),
                     ("model", model)], memory=memory)


def cv_row(member, model_name, family, subset, n_features, res, idx=None, params="-"):
    """GridSearchCV.cv_results_ (idx ile) ya da cross_validate çıktısından tek satırlık özet."""
    row = {"üye": member, "model": model_name, "aile": family, "öznitelik alt kümesi": subset,
           "öznitelik sayısı": n_features, "en iyi parametreler": params}
    for m in METRICS:
        if idx is None:
            vals = res[f"test_{m}"]
            row[f"{m}_mean"], row[f"{m}_std"] = float(np.mean(vals)), float(np.std(vals))
        else:
            row[f"{m}_mean"] = float(res[f"mean_test_{m}"][idx])
            row[f"{m}_std"] = float(res[f"std_test_{m}"][idx])
    tr = res.get(f"train_{C.PRIMARY_METRIC}") if idx is None else res.get(f"mean_train_{C.PRIMARY_METRIC}")
    row["train_f1_mean"] = (float(np.mean(tr)) if idx is None else float(tr[idx])) if tr is not None else np.nan
    ft = res["fit_time"] if idx is None else res["mean_fit_time"]
    row["cv_fit_s"] = float(np.mean(ft)) if idx is None else float(ft[idx])
    return row


def search(pipe, grid, X, y, n_jobs=-1):
    """Ortak protokolle ızgara arama: aynı katmanlar, aynı 4 ölçüt, makro F1 ile seçim."""
    from sklearn.model_selection import GridSearchCV
    t0 = time.time()
    gs = GridSearchCV(pipe, grid, cv=get_cv(), scoring=SCORING, refit=REFIT_METRIC,
                      n_jobs=n_jobs, return_train_score=True)
    gs.fit(X, y)
    gs.elapsed_ = time.time() - t0
    return gs


def cross_val(pipe, X, y, n_jobs=-1):
    """Tek yapılandırma için ortak protokolle 5 katlı çapraz doğrulama."""
    return cross_validate(pipe, X, y, cv=get_cv(), scoring=SCORING, n_jobs=n_jobs,
                          return_train_score=True)


def short_params(params):
    """{'model__C': 1, 'select__k': 20} → 'C=1, k=20' (rapor tablosu için)."""
    if not params:
        return "-"
    return ", ".join(f"{k.split('__', 1)[-1]}={v}" for k, v in params.items())


def selected_columns(fitted_pipe):
    """Seçilen dönüştürülmüş sütunlar ve bunların geldiği özgün öznitelikler."""
    names = np.array([n.replace("num__", "").replace("cat__", "")
                      for n in fitted_pipe.named_steps["prep"].get_feature_names_out()])
    sel = fitted_pipe.named_steps["select"]
    mask = np.ones(len(names), bool) if sel == "passthrough" else sel.get_support()
    cols = names[mask]
    originals = sorted({f for f in C.FEATURES for c in cols
                        if c == f or c.startswith(f + "_") or c == f"missingindicator_{f}"})
    return list(cols), originals


def test_scores(model, X_te, y_te):
    """Son modelin test kümesindeki 4 ortak ölçütü + az işlenmiş sınıfın (y=1) duyarlılığı."""
    p = model.predict_proba(X_te)[:, 1]
    yhat = (p >= 0.5).astype(int)
    y_te = np.asarray(y_te)
    return p, {"f1_macro": f1_score(y_te, yhat, average="macro"),
               "balanced_accuracy": balanced_accuracy_score(y_te, yhat),
               "roc_auc": roc_auc_score(y_te, p),
               "pr_auc_minority": _pr_auc_minority(y_te, p),
               "recall_minority": recall_score(y_te, yhat)}


def comparison_table(df):
    """Her not defterinin sonundaki karşılaştırma tablosu: ölçütler 'ort ± ss', her ölçütte en iyi ★."""
    out = df[["model", "öznitelik alt kümesi", "öznitelik sayısı"]].copy()
    for m in METRICS:
        best = df[f"{m}_mean"].max()
        out[f"ÇD {C.METRIC_LABELS[m]}"] = [
            f"{a:.3f} ± {b:.3f}" + (" ★" if np.isclose(a, best) else "")
            for a, b in zip(df[f"{m}_mean"], df[f"{m}_std"])]
    out["Eğitim makro F1"] = df["train_f1_mean"].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
    if "test_f1_macro" in df:
        tb = df["test_f1_macro"].max()
        out["Test makro F1"] = [("-" if pd.isna(v) else f"{v:.3f}" + (" ★" if np.isclose(v, tb) else ""))
                                for v in df["test_f1_macro"]]
        out["Test ROC AUC"] = df["test_roc_auc"].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
    out["Eğitim süresi (sn)"] = df.apply(
        lambda r: f"{r['cv_fit_s']:.1f}" + ("" if pd.isna(r.get("final_fit_s", np.nan))
                                             else f" / {r['final_fit_s']:.0f}"), axis=1)
    return out


def commentary(df):
    """Tablodan 3–4 cümlelik otomatik yorum: kukla modele göre kazanç, en iyi model, aşırı öğrenme farkı."""
    pm = f"{C.PRIMARY_METRIC}_mean"
    dummy = df[df["aile"] == "kukla"][pm].iloc[0]
    real = df[df["aile"] != "kukla"]
    sel_only = real[real["öznitelik alt kümesi"] != "Tüm öznitelikler (referans)"]
    best = sel_only.loc[sel_only[pm].idxmax()]
    gap = (real["train_f1_mean"] - real[pm])
    worst_gap = real.loc[gap.idxmax()]
    sel = real[real["öznitelik alt kümesi"] != "Tüm öznitelikler (referans)"]
    ref = real[real["öznitelik alt kümesi"] == "Tüm öznitelikler (referans)"]
    diff = (sel.set_index("model")[pm] - ref.set_index("model")[pm]).dropna()
    s = [f"Kukla model makro F1 = {dummy:.3f}; en iyi model {best['model']} "
         f"({best['öznitelik alt kümesi']}) {best[pm]:.3f} ile kukla modeli {best[pm]-dummy:.3f} puan geçiyor.",
         f"Topluluk modellerinin en iyisi {sel_only[sel_only['aile']=='topluluk'][pm].max():.3f}, "
         f"temel modellerin en iyisi {sel_only[sel_only['aile']=='temel'][pm].max():.3f}.",
         f"Eğitim ile ÇD makro F1 arasındaki en büyük fark {gap.max():.3f} ({worst_gap['model']}); "
         f"farkın küçük olduğu modellerde aşırı öğrenme sınırlı."]
    if len(diff):
        s.append(f"Seçilmiş alt küme, tüm özniteliklere göre ortalama {diff.mean():+.3f} puan fark yarattı "
                 f"(en olumlu: {diff.idxmax()} {diff.max():+.3f}, en olumsuz: {diff.idxmin()} {diff.min():+.3f}).")
    return " ".join(s)


def fmt_mean_std(df):
    """Rapor tablosu için 'ortalama ± std' metinleri (geriye dönük uyumluluk)."""
    out = df[["model"]].copy()
    for m in METRICS:
        out[m] = df[f"{m}_mean"].map("{:.3f}".format) + " ± " + df[f"{m}_std"].map("{:.3f}".format)
    return out


def nova_accuracy(nova, y_true, probas, threshold=0.5):
    """NOVA gruplarına göre doğruluk (%): her gruptaki ürünlerin yüzde kaçı doğru sınıflandı.
    NOVA 1–3 ürünleri 'az işlenmiş' (y=1), NOVA 4 ürünleri 'ultra işlenmiş' (y=0) dendiğinde doğrudur."""
    nova, y_true = np.asarray(nova), np.asarray(y_true)
    rows = {}
    for name, p in probas.items():
        correct = (np.asarray(p) >= threshold).astype(int) == y_true
        r = {f"NOVA {g}": 100 * correct[nova == g].mean() for g in (1, 2, 3, 4)}
        r["NOVA 1–3 (az işlenmiş)"] = 100 * correct[nova <= 3].mean()
        r["Genel doğruluk"] = 100 * correct.mean()
        rows[name] = r
    out = pd.DataFrame(rows).T.round(1)
    out.index.name = "model"
    counts = pd.Series({f"NOVA {g}": int((nova == g).sum()) for g in (1, 2, 3, 4)})
    out.attrs["counts"] = counts
    return out
