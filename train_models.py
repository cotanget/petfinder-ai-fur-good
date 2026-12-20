"""
PawLeague — Step 1: End-to-End Data Science, ML Modeling & Artifact Export
Dataset: PetFinder.my Adoption Prediction (petfinder-ai-fur-good starter data)

Outputs saved to c:/Kaggle/petfinder-ai-fur-good/artifacts/:
  - model_export.json       (LightGBM trees + feature metadata for 0-cost browser inference)
  - metrics_summary.json    (5-fold StratifiedGroupKFold CV metrics, lift, abuse model, unit economics)
  - sample_pets.json        (Curated real urgent pets + state league baseline stats)
"""

import json
import math
import os
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(r"c:\Kaggle\petfinder-ai-fur-good")
DATA_DIR = BASE_DIR / "data"
ART_DIR = BASE_DIR / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

URGENT_RE = re.compile(
    r"\b(urgent|rescue|rescued|injured|injury|sick|stray|abandon|abandoned|vet|help|save|emergency|shelter|foster)\b",
    re.IGNORECASE,
)

TOP_STATES = [
    41326,  # Selangor
    41401,  # Kuala Lumpur
    41327,  # Pulau Pinang
    41336,  # Johor
    41330,  # Perak
    41332,  # Negeri Sembilan
    41324,  # Melaka
    41325,  # Kedah
]


def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    states = pd.read_csv(DATA_DIR / "state_labels.csv")
    breeds = pd.read_csv(DATA_DIR / "breed_labels.csv")
    state_map = dict(zip(states["StateID"], states["StateName"]))
    breed_map = dict(zip(breeds["BreedID"], breeds["BreedName"]))
    return train, state_map, breed_map


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build clean, interpretable features that are also 100% available
    when a rescuer or judge enters a brand-new pet in the web app.
    """
    f = pd.DataFrame(index=df.index)
    f["type_cat"] = (df["Type"] == 2).astype(float)
    age = df["Age"].fillna(0).clip(0, 240).astype(float)
    f["age_months"] = age
    f["log_age"] = np.log1p(age)
    f["is_baby"] = (age <= 3).astype(float)
    f["is_senior"] = (age >= 60).astype(float)

    f["is_mixed_breed"] = ((df["Breed1"] == 307) | (df["Breed2"] > 0)).astype(float)
    f["gender_male"] = (df["Gender"] == 1).astype(float)
    f["gender_female"] = (df["Gender"] == 2).astype(float)
    f["gender_group"] = (df["Gender"] == 3).astype(float)

    f["maturity_size"] = df["MaturitySize"].fillna(2).astype(float)
    f["fur_length"] = df["FurLength"].fillna(1).astype(float)

    # 1=Yes, 2=No, 3=Not Sure
    f["vaccinated_yes"] = (df["Vaccinated"] == 1).astype(float)
    f["vaccinated_no"] = (df["Vaccinated"] == 2).astype(float)
    f["dewormed_yes"] = (df["Dewormed"] == 1).astype(float)
    f["dewormed_no"] = (df["Dewormed"] == 2).astype(float)
    f["sterilized_yes"] = (df["Sterilized"] == 1).astype(float)
    f["sterilized_no"] = (df["Sterilized"] == 2).astype(float)
    f["care_gaps_count"] = (
        f["vaccinated_no"] + f["dewormed_no"] + f["sterilized_no"]
    )

    f["health_injured"] = (df["Health"] >= 2).astype(float)
    f["quantity"] = df["Quantity"].fillna(1).clip(1, 20).astype(float)
    fee = df["Fee"].fillna(0).clip(0, 3000).astype(float)
    f["fee_rm"] = fee
    f["log_fee"] = np.log1p(fee)
    f["has_fee"] = (fee > 0).astype(float)

    photos = df["PhotoAmt"].fillna(0).clip(0, 30).astype(float)
    f["photo_amt"] = photos
    f["has_no_photo"] = (photos == 0).astype(float)
    f["video_amt"] = df["VideoAmt"].fillna(0).clip(0, 10).astype(float)

    names = df["Name"].fillna("").astype(str).str.strip()
    f["has_name"] = ((names.str.len() >= 2) & (~names.str.lower().isin(["no name", "unnamed", "none"]))).astype(float)

    desc = df["Description"].fillna("").astype(str)
    f["desc_len"] = desc.str.len().clip(0, 5000).astype(float)
    f["log_desc_len"] = np.log1p(f["desc_len"])
    f["desc_words"] = desc.str.split().str.len().clip(0, 1000).astype(float)
    f["desc_urgent_kw"] = desc.apply(lambda s: 1.0 if URGENT_RE.search(s) else 0.0)

    # One-hot top Malaysian states so browser inference needs zero external lookups
    for sid in TOP_STATES:
        f[f"state_{sid}"] = (df["State"] == sid).astype(float)

    return f


def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def train_and_evaluate(train: pd.DataFrame):
    X = build_features(train)
    y = (train["AdoptionSpeed"] == 4).astype(int).values
    groups = train["RescuerID"].astype(str).values
    feature_names = list(X.columns)

    cv = StratifiedGroupKFold(n_splits=5)

    oof_lr = np.zeros(len(train))
    oof_rf = np.zeros(len(train))
    oof_lgb = np.zeros(len(train))

    lgb_params = dict(
        objective="binary",
        n_estimators=90,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=4,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y, groups)):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        # 1. Logistic Regression baseline
        lr = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, C=0.5)),
        ])
        lr.fit(X_tr, y_tr)
        oof_lr[va_idx] = lr.predict_proba(X_va)[:, 1]

        # 2. Random Forest
        rf = RandomForestClassifier(
            n_estimators=120, max_depth=8, min_samples_leaf=20, random_state=42, n_jobs=-1
        )
        rf.fit(X_tr, y_tr)
        oof_rf[va_idx] = rf.predict_proba(X_va)[:, 1]

        # 3. Compact LightGBM (browser-exportable)
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(X_tr, y_tr)
        oof_lgb[va_idx] = model.predict_proba(X_va)[:, 1]

    def eval_preds(probs):
        top20_thresh = np.quantile(probs, 0.80)
        top20_rate = y[probs >= top20_thresh].mean()
        base_rate = y.mean()
        return {
            "roc_auc": round(float(roc_auc_score(y, probs)), 4),
            "pr_auc": round(float(average_precision_score(y, probs)), 4),
            "brier": round(float(brier_score_loss(y, probs)), 4),
            "ece": round(compute_ece(y, probs), 4),
            "top20_capture_rate": round(float(top20_rate), 4),
            "top20_lift": round(float(top20_rate / base_rate), 3),
        }

    results = {
        "cv_scheme": "5-Fold StratifiedGroupKFold grouped by RescuerID",
        "n_rows": int(len(train)),
        "n_rescuers": int(train["RescuerID"].nunique()),
        "positive_rate_slow_100d": round(float(y.mean()), 4),
        "models": {
            "logistic_regression": eval_preds(oof_lr),
            "random_forest": eval_preds(oof_rf),
            "lightgbm_compact": eval_preds(oof_lgb),
        },
    }

    # Fit final compact LightGBM on full dataset for browser deployment
    final_lgb = lgb.LGBMClassifier(**lgb_params)
    final_lgb.fit(X, y)

    # Feature importances (gain)
    gains = final_lgb.booster_.feature_importance(importance_type="gain")
    imp_pairs = sorted(zip(feature_names, gains.tolist()), key=lambda t: t[1], reverse=True)
    results["top_features_by_gain"] = [
        {"feature": k, "gain": round(v, 1)} for k, v in imp_pairs[:12]
    ]

    # LightGBM's dump_model() already includes the base prior inside tree 0 leaves, so init_score = 0.0
    booster_dump = final_lgb.booster_.dump_model()
    trees = [simplify_tree(t["tree_structure"]) for t in booster_dump["tree_info"]]
    init_score = 0.0
    sample_X = X.iloc[:200].values
    py_probs = final_lgb.predict_proba(X.iloc[:200])[:, 1]
    json_probs = np.array([predict_json_trees(trees, row, init_score) for row in sample_X])
    max_diff = float(np.max(np.abs(py_probs - json_probs)))
    assert max_diff < 1e-4, f"Browser export parity check failed: {max_diff}"
    results["browser_export_max_prob_diff"] = round(max_diff, 8)

    model_export = {
        "model_type": "lightgbm_binary_compact",
        "target": "AdoptionSpeed == 4 (Unadopted > 100 days)",
        "init_score": init_score,
        "features": feature_names,
        "top_states": TOP_STATES,
        "trees": trees,
    }

    return results, model_export, oof_lgb


def simplify_tree(node: dict):
    """Compact tree node format for fast, tiny browser JS evaluation."""
    if "leaf_value" in node:
        return {"v": round(float(node["leaf_value"]), 6)}
    return {
        "f": int(node["split_feature"]),
        "t": round(float(node["threshold"]), 6),
        "l": simplify_tree(node["left_child"]),
        "r": simplify_tree(node["right_child"]),
    }


def eval_tree(node, row):
    while "v" not in node:
        if row[node["f"]] <= node["t"]:
            node = node["l"]
        else:
            node = node["r"]
    return node["v"]


def predict_json_trees(trees, row, init_score):
    s = init_score + sum(eval_tree(t, row) for t in trees)
    return 1.0 / (1.0 + math.exp(-s))


def train_abuse_detector():
    """
    Synthetic-validated Community Bot & Abuse Detector (Community Engagement Award).
    Features per user/session action:
      - actions_per_min: click/share velocity
      - dwell_sec: seconds spent reading pet card before clicking share/pledge
      - unique_pets_ratio: unique pets interacted / total actions
      - repeat_interval_std: std dev of seconds between clicks (bots are very regular)
      - pledge_verify_ratio: completed pledges / share claims
    """
    rng = np.random.default_rng(42)

    # Normal human donors/supporters (1,200 sessions)
    n_norm = 1200
    norm = np.column_stack([
        rng.gamma(shape=1.8, scale=0.8, size=n_norm).clip(0.1, 8.0),      # actions/min
        rng.gamma(shape=3.0, scale=18.0, size=n_norm).clip(5.0, 300.0),   # dwell sec
        rng.beta(8, 2, size=n_norm),                                      # unique ratio
        rng.gamma(shape=2.5, scale=8.0, size=n_norm).clip(2.0, 90.0),     # interval std
        rng.beta(5, 3, size=n_norm),                                      # verify ratio
    ])

    # Simulated bots / click-farms (180 sessions)
    n_bot = 180
    bot = np.column_stack([
        rng.uniform(12.0, 60.0, size=n_bot),     # rapid bursts
        rng.uniform(0.2, 3.0, size=n_bot),       # almost zero dwell
        rng.uniform(0.05, 0.35, size=n_bot),     # hammering same link
        rng.uniform(0.05, 1.2, size=n_bot),      # robotic timing
        rng.uniform(0.0, 0.08, size=n_bot),      # zero verified pledges
    ])

    X_all = np.vstack([norm, bot])
    y_all = np.concatenate([np.zeros(n_norm), np.ones(n_bot)])

    # Train unsupervised IsolationForest on normal + small contamination
    iso = IsolationForest(n_estimators=100, contamination=0.13, random_state=42)
    iso.fit(X_all)
    preds = (iso.predict(X_all) == -1).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_all, preds, average="binary")
    fpr = float(((preds == 1) & (y_all == 0)).sum() / n_norm)

    return {
        "note": "Synthetic behavioral validation (real clickstream data is not in starter CSV)",
        "normal_sessions": n_norm,
        "simulated_bot_sessions": n_bot,
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "false_positive_rate": round(fpr, 4),
    }


def compute_state_leagues_and_samples(train: pd.DataFrame, state_map: dict, breed_map: dict, oof_probs: np.ndarray):
    df = train.copy()
    df["urgency_prob"] = oof_probs
    df["StateName"] = df["State"].map(state_map).fillna("Other")
    df["BreedName"] = df["Breed1"].map(breed_map).fillna("Mixed Breed")

    # State league stats + fairness boost so smaller high-need states can compete fairly
    leagues = []
    for sid in TOP_STATES:
        sub = df[df["State"] == sid]
        cnt = int(len(sub))
        slow_rate = float((sub["AdoptionSpeed"] == 4).mean())
        avg_urg = float(sub["urgency_prob"].mean())
        # Smooth fairness multiplier: smaller states with higher slow-adoption rate get a gentle boost (1.0x to 1.85x)
        fairness_mult = round(min(1.85, max(1.0, (math.log(9000) / math.log(max(cnt, 50))) * (0.85 + slow_rate))), 2)
        leagues.append({
            "state_id": sid,
            "state_name": state_map.get(sid, str(sid)),
            "pet_count": cnt,
            "cats": int((sub["Type"] == 2).sum()),
            "dogs": int((sub["Type"] == 1).sum()),
            "slow_rate_pct": round(slow_rate * 100, 1),
            "avg_urgency_pct": round(avg_urg * 100, 1),
            "fairness_multiplier": fairness_mult,
        })

    # Curate 18 real high-urgency pets across top states (dogs & cats) with clean readable descriptions
    curated = []
    seen_rescuers = set()
    candidates = df[
        (df["Name"].fillna("").str.len() >= 2)
        & (df["Description"].fillna("").str.len() >= 60)
        & (df["State"].isin(TOP_STATES))
    ].sort_values("urgency_prob", ascending=False)

    for _, row in candidates.iterrows():
        if len(curated) >= 18:
            break
        rid = str(row["RescuerID"])
        if rid in seen_rescuers:
            continue
        seen_rescuers.add(rid)

        # Build concrete micro-donation goal from real care gaps
        goals = []
        if row["Health"] >= 2:
            goals.append({"label": "Vet Care & Medicine", "amount_rm": 150})
        if row["Vaccinated"] == 2:
            goals.append({"label": "Vaccination Shot", "amount_rm": 60})
        if row["Dewormed"] == 2:
            goals.append({"label": "Deworming Treatment", "amount_rm": 35})
        if row["Sterilized"] == 2:
            goals.append({"label": "Spay / Neuter Care", "amount_rm": 120})
        goals.append({"label": "2 Weeks Shelter Food", "amount_rm": 30})

        desc_clean = " ".join(str(row["Description"]).split())
        if len(desc_clean) > 220:
            desc_clean = desc_clean[:217].rsplit(" ", 1)[0] + "..."

        curated.append({
            "pet_id": str(row["PetID"]),
            "name": str(row["Name"]).strip()[:30],
            "type": "Cat" if row["Type"] == 2 else "Dog",
            "age_months": int(row["Age"]),
            "breed": str(row["BreedName"]),
            "state_id": int(row["State"]),
            "state_name": str(row["StateName"]),
            "vaccinated": int(row["Vaccinated"]),
            "dewormed": int(row["Dewormed"]),
            "sterilized": int(row["Sterilized"]),
            "health": int(row["Health"]),
            "photo_amt": int(row["PhotoAmt"]),
            "fee_rm": int(row["Fee"]),
            "urgency_score": round(float(row["urgency_prob"]) * 100, 1),
            "actual_slow_100d": bool(row["AdoptionSpeed"] == 4),
            "primary_goal": goals[0],
            "all_goals": goals[:3],
            "description": desc_clean,
        })

    return leagues, curated


def compute_unit_economics():
    """
    Transparent unit economics per 1,000 monthly visitors (in USD and MYR, 1 USD ~= RM 4.40).
    Static hosting (Cloudflare Pages / GitHub Pages) + client-side JS LightGBM inference = ~$0.00 inference.
    """
    fx_myr_per_usd = 4.40
    hosting_usd_per_1k = 0.02   # Static CDN bandwidth (~2MB/visit -> 2GB -> free tier / ~$0.02)
    inference_usd_per_1k = 0.00 # Runs locally in user's browser via exported LightGBM JSON

    scenarios = {}
    for name, conv_rate, avg_rm in [
        ("conservative", 0.015, 25.0),
        ("base", 0.030, 35.0),
        ("optimistic", 0.050, 45.0),
    ]:
        donors = 1000 * conv_rate
        gross_rm = donors * avg_rm
        # Malaysia FPX/DuitNow or card fee (~2.5% blended)
        payment_fee_rm = gross_rm * 0.025
        infra_rm = (hosting_usd_per_1k + inference_usd_per_1k) * fx_myr_per_usd
        net_rm = gross_rm - payment_fee_rm - infra_rm
        scenarios[name] = {
            "conversion_rate_pct": round(conv_rate * 100, 1),
            "donors_per_1k_users": round(donors, 1),
            "avg_donation_rm": avg_rm,
            "gross_raised_rm": round(gross_rm, 2),
            "gross_raised_usd": round(gross_rm / fx_myr_per_usd, 2),
            "infra_cost_usd": round(hosting_usd_per_1k + inference_usd_per_1k, 2),
            "payment_fee_rm": round(payment_fee_rm, 2),
            "net_to_shelters_rm": round(net_rm, 2),
            "net_to_shelters_usd": round(net_rm / fx_myr_per_usd, 2),
            "net_margin_to_shelters_pct": round((net_rm / gross_rm) * 100, 2),
        }
    return {
        "fx_myr_per_usd": fx_myr_per_usd,
        "hosting_usd_per_1k_users": hosting_usd_per_1k,
        "inference_usd_per_1k_users": inference_usd_per_1k,
        "scenarios_per_1000_users": scenarios,
    }


def main():
    print("Loading PetFinder data...")
    train, state_map, breed_map = load_data()

    print("Training & validating Urgency models (5-Fold StratifiedGroupKFold by RescuerID)...")
    model_results, model_export, oof_lgb = train_and_evaluate(train)

    print("Validating Community Bot/Abuse Detector...")
    abuse_results = train_abuse_detector()

    print("Computing State Leagues & Curated Urgent Pets...")
    leagues, curated_pets = compute_state_leagues_and_samples(train, state_map, breed_map, oof_lgb)

    print("Computing Unit Economics per 1,000 users...")
    unit_econ = compute_unit_economics()

    summary = {
        "urgency_model": model_results,
        "abuse_detector": abuse_results,
        "unit_economics": unit_econ,
    }

    (ART_DIR / "model_export.json").write_text(json.dumps(model_export), encoding="utf-8")
    (ART_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ART_DIR / "sample_pets.json").write_text(
        json.dumps({"state_leagues": leagues, "urgent_pets": curated_pets}, indent=2),
        encoding="utf-8",
    )

    model_kb = (ART_DIR / "model_export.json").stat().st_size / 1024
    print("\n=== DONE! KEY RESULTS ===")
    print(f"Browser LightGBM model size: {model_kb:.1f} KB (max parity diff: {model_results['browser_export_max_prob_diff']})")
    for mname, m in model_results["models"].items():
        print(f"  {mname:20s} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | Brier={m['brier']:.4f} | Top20% Lift={m['top20_lift']:.2f}x")
    print(f"Abuse Detector (synthetic): Precision={abuse_results['precision']:.3f}, Recall={abuse_results['recall']:.3f}, FPR={abuse_results['false_positive_rate']:.3f}")
    base_ec = unit_econ["scenarios_per_1000_users"]["base"]
    print(f"Unit Economics (Base, 1k users): Cost=${base_ec['infra_cost_usd']:.2f} | Net to shelters=RM {base_ec['net_to_shelters_rm']:.0f} (${base_ec['net_to_shelters_usd']:.0f}) | {base_ec['net_margin_to_shelters_pct']}% reaches shelters")


if __name__ == "__main__":
    main()
