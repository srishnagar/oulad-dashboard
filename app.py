"""
OULAD early-withdrawal prediction: results dashboard.

Run from this folder:
    pip install -r requirements.txt
    streamlit run app.py

Every number shown is read from, or computed directly from, the CSV files in ./data
(final 2014J test run, development cross-validation summaries and SHAP outputs).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

DATA = Path(__file__).parent / "data"

st.set_page_config(page_title="OULAD Early Withdrawal Prediction", layout="wide")

# ---------------------------------------------------------------- labels and colours
MODELS = {"logreg": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost"}
SETS = {"standard": "Standard", "friction": "Friction", "combined": "Combined"}
SET_COLOR = {"Standard": "#1f77b4", "Friction": "#ff7f0e", "Combined": "#2ca02c"}
BASE_COLOR = "#d62728"
NICE = {
    "code_module": "Module", "total_clicks": "Total clicks", "active_days": "Active days",
    "unique_resources": "Distinct resources", "clicks_per_observed_day": "Clicks per observed day",
    "active_day_fraction": "Active-day fraction", "days_since_last_activity": "Days since last activity",
    "max_inactivity_gap": "Longest inactive gap", "has_any_activity": "Any activity",
    "clicks_week_1": "Week-1 clicks", "clicks_week_2": "Week-2 clicks", "clicks_week_3": "Week-3 clicks",
    "clicks_week_4": "Week-4 clicks", "clicks_forumng": "Forum clicks", "clicks_oucontent": "Content clicks",
    "clicks_homepage": "Homepage clicks", "clicks_quiz": "Quiz clicks", "clicks_subpage": "Subpage clicks",
    "clicks_resource": "Resource clicks", "clicks_url": "URL clicks", "clicks_ouwiki": "Wiki clicks",
    "clicks_other": "Other-activity clicks", "weekly_click_slope": "Weekly click slope",
    "weekly_click_cv": "Weekly click variation", "late_registration_days": "Late registration (days)",
    "pre_course_clicks": "Pre-course clicks", "pre_course_active_days": "Pre-course active days",
    "resource_return_proportion": "Return proportion *", "resource_return_proportion_core": "Return proportion (core) *",
    "resource_hhi": "Resource concentration *", "resource_hhi_normalized": "Normalised concentration *",
    "burst_day_proportion": "Burst-day proportion *",
}
FRICTION_TABLE = pd.DataFrame(
    [["Return proportion", "(R − U)/R, where R = distinct (resource, day) pairs and U = distinct resources",
      "Returning to resources due to difficulty, or revision"],
     ["Return proportion (core)", "As above, excluding homepage and forum", "Revisiting learning content"],
     ["Resource concentration (HHI)", "Sum of squared shares of clicks per resource",
      "Stuck on a few resources, or focused study"],
     ["Normalised concentration", "HHI rescaled to 0–1 for the number of resources",
      "Disproportionate effort on a few resources"],
     ["Burst-day proportion", "Share of active days with clicks ≥ 45 (3 × median daily clicks)",
      "Cramming after falling behind, or block study"]],
    columns=["Feature", "Definition", "Possible meaning"])


def nice(f):
    if f.endswith(" (missing flag)"):
        return NICE.get(f.replace(" (missing flag)", ""), f).rstrip(" *") + " missing *"
    return NICE.get(f, f)


def tag_label(tag):
    s, m = tag.split("__")
    return "Dummy baseline" if s == "none" else f"{MODELS[m]} · {SETS[s]}"


plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    pred = pd.read_csv(DATA / "test_predictions.csv")
    summ = pd.read_csv(DATA / "test_summary.csv")
    boot = pd.read_csv(DATA / "bootstrap_paired.csv")
    oof = pd.concat([pd.read_csv(DATA / f"oof_day{d}.csv") for d in (14, 28, 42, 56)], ignore_index=True)
    shap = {m: pd.read_csv(DATA / f"shap_summary_{m}.csv") for m in MODELS}
    srows = pd.read_csv(DATA / "shap_rows_xgb.csv")
    svals = pd.read_csv(DATA / "shap_values_xgb.csv")
    return pred, summ, boot, oof, shap, srows, svals


pred, summ, boot, oof, shap, srows, svals = load()
y = pred["label"].to_numpy()
TAGS = [c for c in pred.columns if "__" in c]
MODEL_TAGS = [t for t in TAGS if not t.startswith("none")]
THRESH = dict(zip(summ["tag"], summ["threshold_frozen"]))
BASE_AP = float(summ.loc[summ.tag == "none__dummy", "average_precision"].iloc[0])


def results_table(df, extra_cols=()):
    out = pd.DataFrame({
        "Model": ["Dummy baseline" if m == "dummy" else MODELS[m] for m in df["model"]],
        "Feature set": ["—" if s == "none" else SETS[s] for s in df["feature_set"]],
    })
    for c, name in [("average_precision", "AP"), ("roc_auc", "ROC-AUC"), ("brier", "Brier ↓"),
                    ("recall_top20", "Recall@20%"), *extra_cols]:
        out[name] = df[c].to_numpy()
    return out.reset_index(drop=True)


def heat(df, cols, reverse=()):
    sty = df.style.format({c: "{:.4f}" for c in cols}, na_rep="—").hide(axis="index")
    for c in cols:
        sty = sty.background_gradient(cmap="Blues_r" if c in reverse else "Blues", subset=[c])
    return sty


def table(obj, hide_index=True, **kw):
    """st.dataframe with 4-decimal formatting (Streamlit ignores Styler number formats)."""
    df = obj.data if hasattr(obj, "data") else obj
    cfg = {}
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            cfg[c] = st.column_config.NumberColumn(format="%.2f" if c == "Threshold" else "%.4f")
        elif pd.api.types.is_integer_dtype(df[c]) and c not in ("Student ID",):
            cfg[c] = st.column_config.NumberColumn(format="localized")
    return st.dataframe(obj, hide_index=hide_index, column_config=cfg, **kw)


def recall_at_k(y_true, score, frac):
    k = int(round(frac * len(score)))
    top = np.argsort(-score, kind="mergesort")[:k]
    return y_true[top].sum() / y_true.sum()


# ---------------------------------------------------------------- sidebar
st.sidebar.title("OULAD early withdrawal")
st.sidebar.caption("B.Tech project · Division of Computer Science and Technology, NSUT")
page = st.sidebar.radio("Section", ["Overview", "Test results", "Curves & thresholds",
                                    "Combined vs Standard", "Early cutoffs", "Explanations (SHAP)",
                                    "Risk list"])
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Prediction unit:** student × module × presentation  \n"
    "**Target:** Withdrawn = 1 (unregistered on or after the cutoff)  \n"
    "**Main cutoff:** day 28, using activity before day 28  \n"
    "**Development:** 2013B, 2013J, 2014B  \n**Test:** 2014J (no shared students)")

# ---------------------------------------------------------------- pages
if page == "Overview":
    st.title("Early withdrawal prediction on OULAD")
    st.write("Can friction-inspired behavioural features (revisiting, concentration and burst patterns "
             "in VLE clicks) add to standard engagement features when predicting withdrawal by day 28?")
    best = summ[summ.tag != "none__dummy"].sort_values("average_precision", ascending=False).iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test enrolments (2014J)", f"{len(pred):,}")
    c2.metric("Withdrawn", f"{int(y.sum()):,}", f"{y.mean():.2%} of test set", delta_color="off")
    c3.metric("Baseline AP", f"{BASE_AP:.4f}")
    c4.metric("Best test AP", f"{best.average_precision:.4f}", tag_label(best.tag), delta_color="off")

    st.subheader("Feature sets")
    a, b, c = st.columns(3)
    a.markdown("**Standard (27)**  \nEngagement and timing: module, clicks, active days, recency, "
               "weekly clicks and trend, clicks by activity type, late registration, pre-course activity.")
    b.markdown("**Friction-inspired (5)**  \nHow activity is structured: returning to resources, "
               "concentration on a few resources, burst days.")
    c.markdown("**Combined (32)**  \nBoth groups together.")
    table(FRICTION_TABLE)

    st.subheader("Evaluation design")
    st.markdown(
        "- Settings and decision thresholds chosen by student-grouped 5-fold cross-validation on development data "
        "(average precision for settings, F1 for thresholds).\n"
        "- All settings fixed, models retrained on the full development set, then evaluated once on 2014J.\n"
        "- Feature-set differences tested with a paired, student-clustered bootstrap (2,000 resamples, 95% intervals).")
    st.info("The features are behavioural proxies built from daily click totals. This is a predictive study, "
            "not a causal one, and the models are research prototypes rather than deployment-ready tools.")

elif page == "Test results":
    st.title("Test performance on 2014J (day 28)")
    tbl = results_table(summ, extra_cols=[("threshold_frozen", "Threshold")])
    table(heat(tbl, ["AP", "ROC-AUC", "Brier ↓", "Recall@20%"], reverse=["Brier ↓"])
                 .format({"Threshold": "{:.2f}"}))
    st.caption("Darker = better (for Brier, lower is better). Recall@20% = share of withdrawals found "
               "among the 20% of enrolments with the highest predicted risk.")

    metric = st.selectbox("Metric for the chart", ["average_precision", "roc_auc", "brier", "recall_top20"],
                          format_func={"average_precision": "Average precision", "roc_auc": "ROC-AUC",
                                       "brier": "Brier score", "recall_top20": "Recall@20%"}.get)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.26
    for k, s in enumerate(SETS):
        vals = [summ.loc[summ.tag == f"{s}__{m}", metric].iloc[0] for m in MODELS]
        bars = ax.bar(np.arange(3) + (k - 1) * w, vals, w, color=SET_COLOR[SETS[s]], label=SETS[s])
        ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=2, rotation=90)
    base = summ.loc[summ.tag == "none__dummy", metric].iloc[0]
    ax.axhline(base, ls="--", color=BASE_COLOR, label=f"Baseline ({base:.4f})")
    ax.set_xticks(range(3), list(MODELS.values()))
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_ylim(0, max(summ[metric]) * 1.25)
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    st.pyplot(fig)

    with st.expander("Confusion counts at the fixed thresholds"):
        cm = summ[summ.tag != "none__dummy"][["tag", "threshold_frozen", "frozen_tp", "frozen_fp", "frozen_fn",
                                               "frozen_tn", "frozen_precision", "frozen_recall", "frozen_f1"]].copy()
        cm.insert(0, "Model", cm.pop("tag").map(tag_label))
        cm.columns = ["Model", "Threshold", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1"]
        table(heat(cm, ["Precision", "Recall", "F1"]).format({"Threshold": "{:.2f}"}),
                     use_container_width=True)

    with st.expander("Results by course module (computed from the test predictions)"):
        tag = st.selectbox("Model", MODEL_TAGS, index=MODEL_TAGS.index("combined__xgb"), format_func=tag_label,
                           key="mod_tag")
        rows = []
        for mod, g in pred.groupby("code_module"):
            yy = g["label"].to_numpy()
            rows.append([mod, len(g), int(yy.sum()), yy.mean(),
                         average_precision_score(yy, g[tag]) if 0 < yy.sum() < len(yy) else np.nan,
                         roc_auc_score(yy, g[tag]) if 0 < yy.sum() < len(yy) else np.nan])
        md = pd.DataFrame(rows, columns=["Module", "Enrolments", "Withdrawn", "Withdrawal rate", "AP", "ROC-AUC"])
        table(heat(md, ["Withdrawal rate", "AP", "ROC-AUC"]))
        st.caption("AP depends strongly on each module's withdrawal rate, so compare AP with that rate.")

elif page == "Curves & thresholds":
    st.title("Precision–recall, ROC and threshold explorer")
    chosen = st.multiselect("Models to plot", MODEL_TAGS, default=["standard__logreg", "friction__rf", "combined__xgb"],
                            format_func=tag_label)
    if chosen:
        fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12, 3.8))
        for t in chosen:
            s = t.split("__")[0]
            ls = {"logreg": "-", "rf": "--", "xgb": ":"}[t.split("__")[1]]
            p, r, _ = precision_recall_curve(y, pred[t])
            a1.plot(r, p, ls, color=SET_COLOR[SETS[s]], label=f"{tag_label(t)} ({average_precision_score(y, pred[t]):.4f})")
            fpr, tpr, _ = roc_curve(y, pred[t])
            a2.plot(fpr, tpr, ls, color=SET_COLOR[SETS[s]], label=f"{tag_label(t)} ({roc_auc_score(y, pred[t]):.4f})")
            fr = np.linspace(0.01, 1, 100)
            a3.plot(fr * 100, [recall_at_k(y, pred[t].to_numpy(), f) for f in fr], ls, color=SET_COLOR[SETS[s]],
                    label=tag_label(t))
        a1.axhline(y.mean(), ls="--", color=BASE_COLOR, lw=1)
        a1.set(xlabel="Recall", ylabel="Precision", title="Precision–recall (AP)")
        a2.plot([0, 1], [0, 1], "--", color=BASE_COLOR, lw=1)
        a2.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (AUC)")
        a3.plot([0, 100], [0, 1], "--", color=BASE_COLOR, lw=1)
        a3.axvline(20, color="grey", lw=0.8)
        a3.set(xlabel="% of enrolments flagged (highest risk first)", ylabel="Share of withdrawals found",
               title="Capture curve")
        for a in (a1, a2):
            a.legend(fontsize=7)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("Red dashed lines show a model with no information.")

    st.subheader("Threshold explorer")
    t = st.selectbox("Model", MODEL_TAGS, index=MODEL_TAGS.index("combined__xgb"), format_func=tag_label)
    thr = st.slider("Decision threshold (flag as at risk if predicted probability ≥ threshold)",
                    0.01, 0.99, float(THRESH[t]), 0.01)
    flag = pred[t].to_numpy() >= thr
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flagged", f"{tp + fp:,}", f"{(tp + fp) / len(y):.1%} of enrolments", delta_color="off")
    c2.metric("Precision", "—" if np.isnan(prec) else f"{prec:.4f}")
    c3.metric("Recall", f"{rec:.4f}")
    c4.metric("F1", f"{f1:.4f}")
    table(pd.DataFrame({"Predicted withdrawn": [tp, fp], "Predicted not withdrawn": [fn, tn]},
                              index=["Actually withdrawn", "Actually not withdrawn"]), hide_index=False)
    st.caption(f"The threshold fixed during development for this model was {THRESH[t]:.2f} "
               "(chosen to maximise F1 in cross-validation).")

elif page == "Combined vs Standard":
    st.title("Do friction features add to standard features?")
    st.write("Paired, student-clustered bootstrap on 2014J (2,000 resamples). Each row is Combined minus "
             "Standard for the same model; an interval entirely above zero means Combined was better.")
    cs = boot[boot.comparison == "combined_minus_standard"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=False)
    for ax, met, title in zip(axes, ["average_precision", "roc_auc"], ["AP (primary)", "ROC-AUC (secondary)"]):
        sub = cs[cs.metric == met].set_index("model").loc[list(MODELS)]
        for i, (m, r) in enumerate(sub.iterrows()):
            col = "#2ca02c" if r.ci_low > 0 else (BASE_COLOR if r.ci_high < 0 else "#555555")
            ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r.ci_low], [r.ci_high - r["diff"]]], fmt="o",
                        color=col, capsize=3)
            ax.annotate(f"{r['diff']:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]", xy=(1.02, i),
                        xycoords=("axes fraction", "data"), va="center", fontsize=8.5)
        ax.axvline(0, color="black", lw=0.8, ls=":")
        ax.set_yticks(range(3), [MODELS[m] for m in sub.index]); ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
    axes[-1].set_xlabel("Combined − Standard")
    fig.tight_layout()
    st.pyplot(fig)

    show = boot[["comparison", "model", "metric", "point_a", "point_b", "diff", "ci_low", "ci_high",
                 "share_diff_gt0"]].copy()
    show["comparison"] = show["comparison"].map({"combined_minus_standard": "Combined − Standard",
                                                 "standard_minus_dummy": "Standard − Baseline",
                                                 "friction_minus_dummy": "Friction − Baseline"})
    show["model"] = show["model"].map(MODELS)
    show["metric"] = show["metric"].map({"average_precision": "AP", "roc_auc": "ROC-AUC"})
    show.columns = ["Comparison", "Model", "Metric", "First", "Second", "Difference", "95% low", "95% high",
                    "Share of resamples > 0"]
    table(show.style.format({c: "{:.4f}" for c in show.columns[3:]}).hide(axis="index"),
                 use_container_width=True)
    st.caption("Both Standard and Friction features beat the baseline for every model. Combined vs Standard "
               "differences are small: XGBoost AP improves (+0.0077, interval above zero), logistic regression "
               "changes little, and random forest is slightly lower on ROC-AUC.")

elif page == "Early cutoffs":
    st.title("Prediction at days 14, 28, 42 and 56 (development cross-validation)")
    metric = st.selectbox("Metric", ["average_precision", "roc_auc", "recall_top20", "brier"],
                          format_func={"average_precision": "Average precision", "roc_auc": "ROC-AUC",
                                       "brier": "Brier score", "recall_top20": "Recall@20%"}.get)
    days = [14, 28, 42, 56]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, m in zip(axes, MODELS):
        for s in SETS:
            v = [oof[(oof.cutoff == d) & (oof.model == m) & (oof.feature_set == s)][metric].iloc[0] for d in days]
            ax.plot(days, v, "o-", color=SET_COLOR[SETS[s]], label=SETS[s])
        b = [oof[(oof.cutoff == d) & (oof.model == "dummy")][metric].iloc[0] for d in days]
        ax.plot(days, b, "s--", color=BASE_COLOR, label="Baseline")
        ax.set_title(MODELS[m]); ax.set_xticks(days); ax.set_xlabel("Cutoff day")
    axes[0].set_ylabel(metric.replace("_", " ")); axes[0].legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)

    rows = []
    for d in days:
        g = oof[oof.cutoff == d]
        dm = g[g.model == "dummy"].iloc[0]
        n = int(dm.t05_tp + dm.t05_fp + dm.t05_fn + dm.t05_tn)
        rows.append({"Cutoff": f"Day {d}", "Enrolments": n, "Withdrawal rate": (dm.t05_tp + dm.t05_fn) / n})
    table(pd.DataFrame(rows).style.format({"Withdrawal rate": "{:.4f}", "Enrolments": "{:,}"})
                 .hide(axis="index"))
    wide = oof.pivot_table(index=["model", "feature_set"], columns="cutoff", values=metric).reset_index()
    wide.insert(0, "Model", wide.pop("model").map(lambda m: "Dummy baseline" if m == "dummy" else MODELS[m]))
    wide.insert(1, "Feature set", wide.pop("feature_set").map(lambda s: SETS.get(s, "—")))
    wide.columns = ["Model", "Feature set"] + [f"Day {d}" for d in days]
    order = {"Dummy baseline": 0, **{v: i + 1 for i, v in enumerate(MODELS.values())}}
    wide = wide.sort_values(["Model", "Feature set"], key=lambda c: c.map(order) if c.name == "Model" else c)
    table(heat(wide, [f"Day {d}" for d in days], reverse=[f"Day {d}" for d in days] if metric == "brier" else ()),
                 use_container_width=True)
    st.caption("AP falls at later cutoffs mainly because fewer withdrawals remain (lower withdrawal rate); "
               "ROC-AUC stays similar across cutoffs.")

elif page == "Explanations (SHAP)":
    st.title("What drives the Combined models? (SHAP)")
    m = st.radio("Model", list(MODELS), format_func=MODELS.get, horizontal=True, index=2)
    top_n = st.slider("Number of features", 5, 25, 12)
    sv = shap[m].sort_values("mean_abs_shap", ascending=False).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * top_n + 0.8))
    ax.barh([nice(f) for f in sv.feature], sv.mean_abs_shap,
            color=[SET_COLOR["Friction"] if g.startswith("friction") else SET_COLOR["Standard"] for g in sv.group])
    ax.set_xlabel(f"mean |SHAP| ({shap[m]['scale'].iloc[0]})")
    ax.legend(handles=[Patch(color=SET_COLOR["Standard"], label="Standard feature"),
                       Patch(color=SET_COLOR["Friction"], label="Friction-inspired feature (*)")],
              fontsize=8, loc="lower right")
    st.pyplot(fig)
    tot = shap[m].mean_abs_shap.sum()
    fr = shap[m].loc[shap[m].group.str.startswith("friction"), "mean_abs_shap"].sum()
    st.caption(f"Explained on {int(shap[m]['n_explained'].iloc[0]):,} development enrolments. "
               f"Friction-inspired features (including their missing-value flags) hold {fr / tot:.2%} of the total attribution for this model.")

    if m == "xgb":
        st.subheader("Per-enrolment SHAP values (XGBoost)")
        k = st.slider("Features in the beeswarm", 5, 15, 10)
        feats = list(srows.abs().mean().sort_values(ascending=False).head(k).index)[::-1]
        cmap = LinearSegmentedColormap.from_list("shap", ["#1E88E5", "#7C52A0", "#FF0D57"])
        fig, ax = plt.subplots(figsize=(8, 0.42 * k + 1))
        rng = np.random.default_rng(0)
        for i, f in enumerate(feats):
            x = srows[f].to_numpy()
            yj = i + rng.uniform(-0.3, 0.3, len(x))
            if f in svals.columns and pd.api.types.is_numeric_dtype(svals[f]):
                c = cmap(svals[f].rank(pct=True).fillna(0.5).to_numpy())
            else:
                c = "#9e9e9e"
            ax.scatter(x, yj, s=4, c=c, alpha=0.7, linewidths=0)
        ax.set_yticks(range(k), [nice(f) for f in feats])
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("SHAP value (effect on predicted withdrawal risk, log-odds)")
        sm = plt.cm.ScalarMappable(cmap=cmap); sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, ticks=[0, 1], pad=0.01); cb.ax.set_yticklabels(["Low", "High"])
        cb.set_label("Feature value")
        st.pyplot(fig)
        st.caption("Red = high feature value, blue = low; grey = categorical (module). Points to the right "
                   "push predicted withdrawal risk up.")
    st.info("SHAP describes how the models use the features, not why students withdraw.")

elif page == "Risk list":
    st.title("Illustrative risk list for 2014J")
    st.write("Shows how a tutor-facing list could look: enrolments ranked by predicted withdrawal risk at day 28, "
             "with the actual outcome for checking. This is a demonstration on historical data, not a deployed tool.")
    t = st.selectbox("Model", MODEL_TAGS, index=MODEL_TAGS.index("combined__xgb"), format_func=tag_label)
    mods = st.multiselect("Modules", sorted(pred.code_module.unique()), default=sorted(pred.code_module.unique()))
    n = st.slider("Show top N", 10, 500, 50, 10)
    sub = pred[pred.code_module.isin(mods)].sort_values(t, ascending=False).head(n)
    out = pd.DataFrame({"Student ID": sub.id_student, "Module": sub.code_module,
                        "Predicted risk": sub[t], "At risk (fixed threshold)": np.where(sub[t] >= THRESH[t], "Yes", "No"),
                        "Actual outcome": np.where(sub.label == 1, "Withdrawn", "Not withdrawn")})
    table(out.style.format({"Predicted risk": "{:.4f}"}).background_gradient(cmap="Reds", subset=["Predicted risk"])
                 .hide(axis="index"), height=420)
    if len(sub):
        st.caption(f"{int(sub.label.sum())} of these {len(sub)} enrolments actually withdrew "
                   f"({sub.label.mean():.1%}, against {pred[pred.code_module.isin(mods)].label.mean():.1%} "
                   "in the selected modules overall).")
