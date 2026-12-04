import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    roc_auc_score, mean_absolute_error, mean_squared_error
)


def generate_synthetic_credit_data(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Génère un jeu de données fidèle au dictionnaire du TP 05."""
    rng = np.random.default_rng(seed)
    revenu = rng.normal(4200, 1500, n_samples).clip(1200, 12000)
    ratio = rng.uniform(0.05, 0.70, n_samples)
    anciennete = rng.uniform(0.5, 25.0, n_samples)
    incidents = rng.poisson(0.4, n_samples).clip(0, 5)

    # Logit réaliste basé sur les 4 variables explicatives
    z = -2.2 - 0.00035 * revenu + 3.2 * ratio - 0.08 * anciennete + 0.95 * incidents
    prob = 1 / (1 + np.exp(-z))
    defaut = rng.binomial(1, prob)

    return pd.DataFrame({
        "revenu": revenu,
        "ratio": ratio,
        "anciennete": anciennete,
        "incidents": incidents,
        "defaut": defaut
    })


def evaluer_seuil(y_reel, probabilites, seuil: float, cout_fp: int = 20, cout_fn: int = 1000) -> dict:
    prediction = (probabilites >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_reel, prediction, labels=[0, 1]).ravel()
    return {
        "seuil": round(float(seuil), 2),
        "VN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "VP": int(tp),
        "alertes": int(fp + tp),
        "precision": round(float(precision_score(y_reel, prediction, zero_division=0)), 4),
        "rappel": round(float(recall_score(y_reel, prediction, zero_division=0)), 4),
        "cout_$": int(cout_fp * fp + cout_fn * fn)
    }


def train_credit_scoring_model(df: pd.DataFrame = None, cout_fp: int = 20, cout_fn: int = 1000):
    if df is None:
        df = generate_synthetic_credit_data(1200)

    features = ["revenu", "ratio", "anciennete", "incidents"]
    X = df[features]
    y = df["defaut"]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    # Validation interne pour le choix du seuil optimal (Section 5 du TP 05)
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.25, stratify=ytr, random_state=17)
    selection_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    selection_model.fit(Xa, ya)
    pv = selection_model.predict_proba(Xv)[:, 1]

    grille = pd.DataFrame([evaluer_seuil(yv, pv, t, cout_fp, cout_fn) for t in np.arange(0.05, 0.51, 0.05)])
    seuil_optimal = float(grille.loc[grille["cout_$"].idxmin(), "seuil"])

    # Réentraînement final sur tout l'ensemble d'entraînement
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(Xtr, ytr)
    p_test = model.predict_proba(Xte)[:, 1]

    auc_score = round(float(roc_auc_score(yte, p_test)), 4)
    eval_test = evaluer_seuil(yte, p_test, seuil_optimal, cout_fp, cout_fn)

    return {
        "model": model,
        "seuil_optimal": seuil_optimal,
        "auc": auc_score,
        "grille_validation": grille,
        "eval_test": eval_test,
        "df_sample": df.head(50)
    }


def run_flux_forecast(df_flux: pd.DataFrame = None):
    """Prévision des flux financiers par régression Ridge (TP 04)."""
    if df_flux is None:
        rng = np.random.default_rng(42)
        n = 900
        dates = pd.date_range("2022-01-01", periods=n, freq="D")
        t = np.arange(n)
        flux = 100 + 8 * np.sin(2 * np.pi * t / 7) + np.cumsum(rng.normal(0, 1.2, n)) * 0.2 + rng.normal(0, 4, n)
        df_flux = pd.DataFrame({"flux": flux}, index=dates)
        df_flux["retard_1"] = df_flux["flux"].shift(1)
        df_flux["retard_2"] = df_flux["flux"].shift(2)
        df_flux["retard_7"] = df_flux["flux"].shift(7)

    df = df_flux.copy()
    t = np.arange(len(df))
    if "sin7" not in df.columns:
        df["sin7"] = np.sin(2 * np.pi * t / 7)
    if "cos7" not in df.columns:
        df["cos7"] = np.cos(2 * np.pi * t / 7)
    df = df.dropna()

    X = df.drop(columns="flux")
    target = df["flux"]
    cut = int(0.8 * len(df))
    Xtr, Xte = X.iloc[:cut], X.iloc[cut:]
    ytr, yte = target.iloc[:cut], target.iloc[cut:]

    pipe = make_pipeline(StandardScaler(), Ridge())
    search = GridSearchCV(
        pipe,
        {"ridge__alpha": [0.1, 1, 10, 100]},
        cv=TimeSeriesSplit(n_splits=4),
        scoring="neg_mean_absolute_error"
    )
    search.fit(Xtr, ytr)
    pred = search.predict(Xte)
    naive = Xte["retard_1"].to_numpy()

    metrics = {
        "Ridge": {
            "MAE": round(float(mean_absolute_error(yte, pred)), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(yte, pred))), 3)
        },
        "Naif": {
            "MAE": round(float(mean_absolute_error(yte, naive)), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(yte, naive))), 3)
        },
        "best_alpha": search.best_params_["ridge__alpha"]
    }

    res_df = pd.DataFrame({
        "Date": yte.index,
        "Flux_Reel": yte.values,
        "Prediction_Ridge": pred,
        "Prediction_Naive": naive
    })
    return res_df, metrics


def bond_duration(cash_flows, times, ytm, frequency=1):
    """Calcul de prix, duration de Macaulay et duration modifiée."""
    if len(cash_flows) != len(times):
        raise ValueError("cash_flows et times doivent avoir la même longueur.")
    periodic_yield = ytm / frequency
    price = 0.0
    weighted_pv = 0.0
    for C, t in zip(cash_flows, times):
        n = frequency * t
        pv = C / (1 + periodic_yield) ** n
        price += pv
        weighted_pv += t * pv
    macaulay_duration = weighted_pv / price
    modified_duration = macaulay_duration / (1 + periodic_yield)
    return price, macaulay_duration, modified_duration
