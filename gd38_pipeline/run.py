"""用 GitHub 上 restructure/q1-q2 分支的 dashboard/data.js 做三步。

这份文件只有 2012/13–2015/16 的 1,520 场测试比赛，没有更早的训练集。
所以回测只能落在这四个赛季里面：

  折 1  训练 2012/13，验证 2013/14，测试 2014/15
  折 2  训练 2012/13–2013/14，验证 2014/15，测试 2015/16

1. 监督：全部比赛上比较特征，验证集不分组。
2. 无监督：只用 |净胜球差| 做 GMM，拟合时不看胜平负。
3. 集成：用隶属度把全局模型和各组模型加在一起，λ 在验证集上选。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

DATA_JS = REPO / "dashboard" / "data.js"
FOLDS = [
    {"fold": 1, "train": ["2012/13"], "val": "2013/14", "test": "2014/15"},
    {"fold": 2, "train": ["2012/13", "2013/14"], "val": "2014/15", "test": "2015/16"},
]
SEGMENTS = ["even", "middle", "lopsided"]
SEG_NAME = {"even": "势均力敌", "middle": "中等差距", "lopsided": "一边倒"}
FEATURE_SETS = {
    "评分差": ["rating_diff"],
    "近5场积分差": ["form5_diff"],
    "射正差": ["sot38_diff"],
    "净胜球差": ["gd38_diff"],
    "净胜球差+射正差": ["gd38_diff", "sot38_diff"],
    "净胜球差+评分差": ["gd38_diff", "rating_diff"],
    "四项都用": ["gd38_diff", "sot38_diff", "form5_diff", "rating_diff"],
}
CS = [0.03, 0.1, 0.3, 1, 3, 10, 30]
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
EPS = 1e-15
SEED = 0

names = {f.name for f in font_manager.fontManager.ttflist}
for cand in ["PingFang SC", "Arial Unicode MS", "Heiti TC", "Songti SC"]:
    if cand in names:
        plt.rcParams["font.sans-serif"] = [cand]
        break
plt.rcParams["axes.unicode_minus"] = False


def load() -> pd.DataFrame:
    text = DATA_JS.read_text()
    data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    m = pd.DataFrame(data["matches"])
    f = pd.DataFrame(data["team_form"])
    df = m.merge(f, on="match_id")
    df["y"] = df.result.map({"H": 0, "D": 1, "A": 2})
    df["gd38_diff"] = df.home_gd38 - df.away_gd38
    df["sot38_diff"] = df.home_sot38 - df.away_sot38
    df["form5_diff"] = df.home_pts5 - df.away_pts5
    df["rating_diff"] = df.home_rating - df.away_rating
    df["abs_gd38"] = df.gd38_diff.abs()
    df = df.dropna(subset=["y", "gd38_diff", "sot38_diff", "form5_diff", "rating_diff",
                           "market_home", "model_home"]).reset_index(drop=True)
    df.to_csv(ROOT / "matches_from_github.csv", index=False)
    return df


def log_loss(P, y):
    P = np.clip(np.asarray(P, float), EPS, 1.0)
    y = np.asarray(y, int)
    return float(-np.log(P[np.arange(len(P)), y]).mean())


def per_match_loss(P, y):
    P = np.clip(np.asarray(P, float), EPS, 1.0)
    y = np.asarray(y, int)
    return -np.log(P[np.arange(len(P)), y])


def aligned_proba(model, X):
    P = model.predict_proba(X)
    full = np.full((len(X), 3), 1e-6)
    for i, c in enumerate(model.classes_):
        full[:, int(c)] = P[:, i]
    full /= full.sum(axis=1, keepdims=True)
    return full


def fit_logit(X, y, C):
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs", random_state=SEED)
    clf.fit(scaler.transform(X), y)
    return scaler, clf


def predict_logit(pack, X):
    scaler, clf = pack
    return aligned_proba(clf, scaler.transform(X))


def tune_logit(Xtr, ytr, Xva, yva):
    best_C, best_loss = CS[0], np.inf
    for C in CS:
        loss = log_loss(predict_logit(fit_logit(Xtr, ytr, C), Xva), yva)
        if loss < best_loss:
            best_C, best_loss = C, loss
    return best_C, best_loss


def gmm_membership(abs_gd, train_mask):
    x = abs_gd.reshape(-1, 1)
    mu, sd = float(x[train_mask].mean()), float(x[train_mask].std())
    sd = sd if sd > 0 else 1.0
    z = (x - mu) / sd
    gmm = GaussianMixture(n_components=3, n_init=20, random_state=SEED).fit(z[train_mask])
    order = np.argsort(gmm.means_.ravel())
    resp = gmm.predict_proba(z)[:, order]
    hard = resp.argmax(axis=1)
    sil = float(silhouette_score(z[train_mask], gmm.predict(z[train_mask])))
    return resp, hard, sil


def run():
    df = load()
    y = df.y.to_numpy()
    print(f"loaded {len(df)} matches from dashboard/data.js")

    keys = ["frequency", "published_model", "market"] + list(FEATURE_SETS) + ["global", "hard", "soft", "blend"]
    pooled = {k: np.full((len(df), 3), np.nan) for k in keys}
    sup_rows, lam_rows, group_rows, sils = [], [], [], []
    feature_val = {k: [] for k in FEATURE_SETS}

    for fold in FOLDS:
        tr = df.season.isin(fold["train"]).to_numpy()
        va = df.season.eq(fold["val"]).to_numpy()
        te = df.season.eq(fold["test"]).to_numpy()
        freq = np.bincount(y[tr | va], minlength=3) / (tr | va).sum()
        pooled["frequency"][te] = freq
        pooled["market"][te] = df.loc[te, ["market_home", "market_draw", "market_away"]].to_numpy()
        pooled["published_model"][te] = df.loc[te, ["model_home", "model_draw", "model_away"]].to_numpy()

        for fname, cols in FEATURE_SETS.items():
            X = df[cols].to_numpy()
            C, vloss = tune_logit(X[tr], y[tr], X[va], y[va])
            feature_val[fname].append(vloss)
            P = predict_logit(fit_logit(X[tr | va], y[tr | va], C), X[te])
            pooled[fname][te] = P
            sup_rows.append({"fold": fold["fold"], "features": fname, "C": C,
                             "val_log_loss": vloss, "test_log_loss": log_loss(P, y[te]), "n_test": int(te.sum())})

        Xg = df[["gd38_diff"]].to_numpy()
        resp, hard, sil = gmm_membership(df.abs_gd38.to_numpy(), tr)
        sils.append({"fold": fold["fold"], "silhouette": sil})
        C_g, _ = tune_logit(Xg[tr], y[tr], Xg[va], y[va])
        p_global_va = predict_logit(fit_logit(Xg[tr], y[tr], C_g), Xg[va])
        p_global_te = predict_logit(fit_logit(Xg[tr | va], y[tr | va], C_g), Xg[te])

        p_seg_va = np.zeros((va.sum(), 3))
        p_seg_te = np.zeros((te.sum(), 3))
        seg_refit = {}
        for k, seg in enumerate(SEGMENTS):
            tr_k = tr & (hard == k)
            va_k = va & (hard == k)
            if tr_k.sum() >= 40 and len(np.unique(y[tr_k])) > 1 and va_k.sum() >= 15:
                C_k, _ = tune_logit(Xg[tr_k], y[tr_k], Xg[va_k], y[va_k])
            else:
                C_k = C_g
            p_seg_va += resp[va, k:k + 1] * predict_logit(fit_logit(Xg[tr_k], y[tr_k], C_k), Xg[va])
            refit = (tr | va) & (hard == k)
            seg_refit[seg] = fit_logit(Xg[refit], y[refit], C_k)
            p_seg_te += resp[te, k:k + 1] * predict_logit(seg_refit[seg], Xg[te])

        best_l, best_v = 0.0, np.inf
        for lam in LAMBDAS:
            v = log_loss((1 - lam) * p_global_va + lam * p_seg_va, y[va])
            if v < best_v:
                best_l, best_v = lam, v
        p_hard_te = np.zeros_like(p_global_te)
        for k, seg in enumerate(SEGMENTS):
            msk = hard[te] == k
            if msk.any():
                p_hard_te[msk] = predict_logit(seg_refit[seg], Xg[te][msk])
        p_blend_te = (1 - best_l) * p_global_te + best_l * p_seg_te

        pooled["global"][te] = p_global_te
        pooled["soft"][te] = p_seg_te
        pooled["hard"][te] = p_hard_te
        pooled["blend"][te] = p_blend_te
        lam_rows.append({"fold": fold["fold"], "lambda": best_l, "val_log_loss": best_v,
                         "test_global": log_loss(p_global_te, y[te]),
                         "test_blend": log_loss(p_blend_te, y[te]),
                         "test_hard": log_loss(p_hard_te, y[te]),
                         "test_soft": log_loss(p_seg_te, y[te])})
        for k, seg in enumerate(SEGMENTS):
            msk = te & (hard == k)
            sub = df.loc[msk]
            group_rows.append({
                "fold": fold["fold"], "segment": seg, "n": int(msk.sum()),
                "draw_rate": float((sub.y == 1).mean()),
                "home_rate": float((sub.y == 0).mean()),
                "away_rate": float((sub.y == 2).mean()),
                "mean_abs_gd": float(sub.abs_gd38.mean()),
            })
        print(f"fold {fold['fold']} λ={best_l} silhouette={sil:.3f}")

    te_all = ~np.isnan(pooled["market"][:, 0])
    y_te = y[te_all]

    def pooled_loss(key):
        return log_loss(pooled[key][te_all], y_te)

    labels = [
        ("frequency", "频率基准"),
        ("评分差", "逻辑回归 · 评分差"),
        ("近5场积分差", "逻辑回归 · 近 5 场积分差"),
        ("射正差", "逻辑回归 · 射正差"),
        ("净胜球差", "逻辑回归 · 净胜球差"),
        ("净胜球差+射正差", "逻辑回归 · 净胜球差 + 射正差"),
        ("净胜球差+评分差", "逻辑回归 · 净胜球差 + 评分差"),
        ("四项都用", "逻辑回归 · 四项都用"),
        ("global", "全局模型（净胜球差）"),
        ("hard", "硬分组"),
        ("soft", "按隶属度加三组模型"),
        ("blend", "集成：全局 + 分组"),
        ("published_model", "仓库里原来的模型（top-5 集成）"),
        ("market", "博彩市场"),
    ]
    freq_ll, mkt_ll = pooled_loss("frequency"), pooled_loss("market")
    summary = []
    for key, label in labels:
        ll = pooled_loss(key)
        summary.append({"key": key, "method": label, "log_loss": ll, "n": int(te_all.sum()),
                        "gap_closed": (freq_ll - ll) / (freq_ll - mkt_ll)})
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(TAB / "summary.csv", index=False)
    pd.DataFrame(sup_rows).to_csv(TAB / "supervised_folds.csv", index=False)
    lam_df = pd.DataFrame(lam_rows)
    lam_df.to_csv(TAB / "ensemble_folds.csv", index=False)
    sil_df = pd.DataFrame(sils)
    sil_df.to_csv(TAB / "silhouette.csv", index=False)
    pd.DataFrame(group_rows).to_csv(TAB / "groups_by_fold.csv", index=False)

    val_choice = (pd.DataFrame(sup_rows).groupby("features", as_index=False)
                  .agg(mean_val_log_loss=("val_log_loss", "mean"), mean_test_log_loss=("test_log_loss", "mean"))
                  .sort_values("mean_val_log_loss"))
    val_choice.to_csv(TAB / "feature_choice_on_val.csv", index=False)

    losses = {k: per_match_loss(pooled[k][te_all], y_te) for k, _ in labels}

    def boot(a, b, n=2000):
        d = losses[a] - losses[b]
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(d), size=(n, len(d)))
        means = d[idx].mean(1)
        return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

    comp = []
    for a, b, name in [
        ("净胜球差", "frequency", "净胜球 − 频率基准"),
        ("净胜球差", "评分差", "净胜球 − 评分差"),
        ("净胜球差", "近5场积分差", "净胜球 − 近况"),
        ("四项都用", "净胜球差", "四项 − 只有净胜球"),
        ("blend", "global", "集成 − 全局"),
        ("blend", "hard", "集成 − 硬分组"),
        ("blend", "market", "集成 − 市场"),
        ("global", "market", "全局 − 市场"),
        ("published_model", "market", "原模型 − 市场"),
    ]:
        diff, lo, hi = boot(a, b)
        comp.append({"contrast": name, "diff": diff, "ci_lo": lo, "ci_hi": hi, "significant": bool(lo > 0 or hi < 0)})
    comp_df = pd.DataFrame(comp)
    comp_df.to_csv(TAB / "bootstrap.csv", index=False)

    hard_all = np.full(len(df), -1)
    for fold in FOLDS:
        tr = df.season.isin(fold["train"]).to_numpy()
        te = df.season.eq(fold["test"]).to_numpy()
        _, hard, _ = gmm_membership(df.abs_gd38.to_numpy(), tr)
        hard_all[te] = hard[te]
    grp = []
    for k, seg in enumerate(SEGMENTS):
        msk = te_all & (hard_all == k)
        sub = df.loc[msk]
        grp.append({
            "name": SEG_NAME[seg], "n": int(msk.sum()),
            "mean_abs_gd": float(sub.abs_gd38.mean()),
            "home": float((sub.y == 0).mean()), "draw": float((sub.y == 1).mean()),
            "away": float((sub.y == 2).mean()),
            "market_log_loss": log_loss(pooled["market"][msk], sub.y),
            "global_log_loss": log_loss(pooled["global"][msk], sub.y),
            "blend_log_loss": log_loss(pooled["blend"][msk], sub.y),
        })
    grp_df = pd.DataFrame(grp)
    grp_df.to_csv(TAB / "groups_pooled.csv", index=False)
    make_figures(df, pooled, te_all, summary_df, grp_df)
    text = write_report(summary_df, comp_df, val_choice, grp_df, lam_df, sil_df, int(te_all.sum()))
    print(text)


def make_figures(df, pooled, te_all, summary_df, grp_df):
    show = ["frequency", "评分差", "近5场积分差", "净胜球差", "四项都用", "global", "hard", "blend", "published_model", "market"]
    sub = summary_df.set_index("key").loc[show]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    colors = []
    for k in show:
        if k in ("frequency", "market", "published_model"):
            colors.append("#9aa0a6")
        elif k == "blend":
            colors.append("#c47b00")
        else:
            colors.append("#1f4e79")
    ax.barh(np.arange(len(sub)), sub.log_loss, color=colors)
    ax.set_yticks(np.arange(len(sub)), sub.method)
    ax.invert_yaxis()
    ax.set_xlabel("对数损失（越低越好）")
    ax.set_title("测试赛季 2014/15 和 2015/16")
    for i, v in enumerate(sub.log_loss):
        ax.text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=8)
    span = sub.log_loss.max() - sub.log_loss.min()
    ax.set_xlim(sub.log_loss.min() - 0.15 * span, sub.log_loss.max() + 0.25 * span)
    fig.tight_layout()
    fig.savefig(FIG / "logloss.png", dpi=140)
    plt.close()

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(grp_df))
    w = 0.25
    for i, (col, lab, color) in enumerate([("home", "主胜", "#1f4e79"), ("draw", "平局", "#c47b00"), ("away", "客胜", "#5b8c5a")]):
        ax.bar(x + (i - 1) * w, grp_df[col], width=w, label=lab, color=color)
    ax.set_xticks(x, [f"{n}\n(n={int(nn)})" for n, nn in zip(grp_df.name, grp_df.n)])
    ax.set_ylabel("实际比例")
    ax.set_ylim(0, 0.75)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("只按净胜球差分组，分组时没看结果")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "groups.png", dpi=140)
    plt.close()

    te = df.loc[te_all].copy()
    te["p_H"] = pooled["global"][te_all, 0]
    te["p_D"] = pooled["global"][te_all, 1]
    te["p_A"] = pooled["global"][te_all, 2]
    te["bin"] = pd.qcut(te.gd38_diff, 8, duplicates="drop")
    g = te.groupby("bin", observed=True)
    mid = g.gd38_diff.mean()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for col, lab, color, actual in [
        ("p_H", "模型 · 主胜", "#1f4e79", 0),
        ("p_D", "模型 · 平", "#c47b00", 1),
        ("p_A", "模型 · 客胜", "#5b8c5a", 2),
    ]:
        ax.plot(mid, g[col].mean(), color=color, lw=2, label=lab)
        ax.scatter(mid, g.y.apply(lambda s, a=actual: (s == a).mean()), color=color, s=28, zorder=3)
    ax.axvline(0, color="#bbbbbb", lw=1)
    ax.set_xlabel("主队近 38 场场均净胜球 − 客队")
    ax.set_ylabel("概率")
    ax.set_title("线是预测，点是实际比例")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "probability_curve.png", dpi=140)
    plt.close()


def write_report(summary_df, comp_df, val_choice, grp_df, lam_df, sil_df, n):
    s = summary_df.set_index("key")
    c = comp_df.set_index("contrast")
    lines = [
        "# 用 GitHub 上的比赛做的三步",
        "",
        "数据在分支 `restructure/q1-q2` 的 `dashboard/data.js`。",
        "里面是 2012/13–2015/16 的 1,520 场，带赛前净胜球、射正、近况和评分。",
        "更早的训练集没有上传（`database.sqlite` 和 `data/` 在 .gitignore 里）。",
        "",
        "所以这次的测试集是 **2014/15 和 2015/16**，共 **%d** 场。" % n,
        "2012/13 和 2013/14 用来训练和验证。对数损失越低越好。",
        "",
        "## 1. 监督",
        "",
        "特征在验证集上比，不看测试集。",
        "",
        "| 特征 | 验证集平均 | 测试集平均 |",
        "|---|---|---|",
    ]
    for _, r in val_choice.iterrows():
        lines.append(f"| {r.features} | {r.mean_val_log_loss:.4f} | {r.mean_test_log_loss:.4f} |")
    lines += [
        "",
        "## 2. 无监督",
        "",
        "只用 `|净胜球差|` 做三个成分的高斯混合，不看胜平负。",
        f"轮廓系数：折 1 为 {sil_df.silhouette.iloc[0]:.2f}，折 2 为 {sil_df.silhouette.iloc[1]:.2f}。三组按差距能分开，靠边的比赛用隶属度，不硬切。",
        "",
        "| 组 | 场次 | 平均绝对净胜球差 | 主胜 | 平局 | 客胜 |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in grp_df.iterrows():
        lines.append(f"| {r['name']} | {int(r.n)} | {r.mean_abs_gd:.2f} | {r.home:.1%} | {r.draw:.1%} | {r.away:.1%} |")
    lines += [
        "",
        "## 3. 集成",
        "",
        "最终概率 = (1 − λ) × 全局模型 + λ × 三组模型按隶属度加权。λ 在验证集上选。",
        "",
        "| 折 | λ | 测试：全局 | 测试：集成 |",
        "|---|---|---|---|",
    ]
    for _, r in lam_df.iterrows():
        lines.append(f"| {int(r['fold'])} | {r['lambda']:.2f} | {r.test_global:.4f} | {r.test_blend:.4f} |")
    lines += [
        "",
        "## 放在一起",
        "",
        "| 方法 | 对数损失 | 补上到市场的比例 |",
        "|---|---|---|",
    ]
    for key in ["frequency", "评分差", "近5场积分差", "射正差", "净胜球差", "四项都用",
                "hard", "global", "blend", "published_model", "market"]:
        r = s.loc[key]
        lines.append(f"| {r.method} | {r.log_loss:.4f} | {r.gap_closed:.0%} |")
    lines += ["", "配对 bootstrap，95% 区间：", ""]
    for name, r in c.iterrows():
        flag = "区间不含 0" if r.significant else "区间含 0"
        lines.append(f"- {name}：{r['diff']:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]（{flag}）")
    lines.append("")
    text = "\n".join(lines) + "\n"
    (ROOT / "结果说明.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    run()
