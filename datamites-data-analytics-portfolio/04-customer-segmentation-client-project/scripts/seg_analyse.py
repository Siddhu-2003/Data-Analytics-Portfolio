"""CDACL-002 Customer Segmentation - step 1: clean, analyse (discounts, card spending, clustering), draw charts, write results.json.
Usage: python seg_analyse.py customer-segmentation.csv"""
import sys, json, os, warnings
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
RAW = sys.argv[1] if len(sys.argv) > 1 else "raw.csv"
os.makedirs("charts", exist_ok=True)
BLUE, GREY, DARK, ORANGE = "#2a78d6", "#b9c2cf", "#14233c", "#e8743b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888", "figure.dpi": 150})
d = pd.read_csv(RAW); n_raw = len(d)
need = ["CustomerID", "Age", "Gender", "ItemPurchased", "Category", "PurchaseAmountUSD", "Location", "Size", "Color", "Season", "ReviewRating", "SubscriptionStatus", "ShippingType", "DiscountApplied", "PromoCodeUsed", "PreviousPurchases", "PaymentMethod", "FrequencyOfPurchases"]
assert all(c in d.columns for c in need), "column names differ from the expected 18"
K = {"n_raw": n_raw, "missing": int(d.isna().sum().sum()), "dups": int(d.duplicated().sum()), "dup_ids": int(d.CustomerID.duplicated().sum())}
for c in d.select_dtypes(exclude="number"): d[c] = d[c].astype(str).str.strip()
# ---------- derived columns ----------
d["AgeGroup"] = pd.cut(d.Age, [17, 24, 34, 44, 54, 64, 120], labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]).astype(str)
d["PaymentType"] = d.PaymentMethod.map({"Credit Card": "Card", "Debit Card": "Card", "PayPal": "Digital wallet", "UPI": "Digital wallet", "Cash": "Cash"}).fillna("Other")
d["IsCard"] = (d.PaymentType == "Card").astype(int)
d["Discount01"] = (d.DiscountApplied == "Yes").astype(int); d["Promo01"] = (d.PromoCodeUsed == "Yes").astype(int)
d["Subscribed01"] = (d.SubscriptionStatus == "Yes").astype(int); d["Express01"] = (d.ShippingType == "Express").astype(int); d["Female01"] = (d.Gender == "Female").astype(int)
d["FrequencyScore"] = d.FrequencyOfPurchases.map({"Monthly": 1, "Fortnightly": 2, "Weekly": 3})
d["SeasonOrder"] = d.Season.map({"Spring": 1, "Summer": 2, "Fall": 3, "Winter": 4})
AGE_ORDER = [a for a in ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"] if a in set(d.AgeGroup)]
SEAS = ["Spring", "Summer", "Fall", "Winter"]; CATS = sorted(d.Category.unique()); LOCS = sorted(d.Location.unique())
Y = "PurchaseAmountUSD"; N = len(d)
K.update(n=N, age_min=int(d.Age.min()), age_max=int(d.Age.max()), amt_min=float(d[Y].min()), amt_max=float(d[Y].max()), items=int(d.ItemPurchased.nunique()),
         item_in_all_cats=bool((pd.crosstab(d.ItemPurchased, d.Category) > 0).all().all()), revenue=float(d[Y].sum()), amt_mean=float(d[Y].mean()), amt_median=float(d[Y].median()),
         rating=float(d.ReviewRating.mean()), disc=float(d.Discount01.mean()), promo=float(d.Promo01.mean()), sub=float(d.Subscribed01.mean()), card_share=float(d.IsCard.mean()),
         card_rev=float(d.loc[d.IsCard == 1, Y].sum()), prev_mean=float(d.PreviousPurchases.mean()), female=float(d.Female01.mean()), cats=len(CATS), locs=len(LOCS))
K["card_rev_share"] = K["card_rev"] / K["revenue"]
TESTS = []  # (label, test, p, effect)
def anova(df, col, y, label):
    g = [x[y].values for _, x in df.groupby(col)]; f, p = stats.f_oneway(*g); gm = df[y].mean()
    eta = sum(len(x) * (x.mean() - gm) ** 2 for x in g) / ((df[y] - gm) ** 2).sum(); TESTS.append((label, "ANOVA", float(p), float(eta), "eta-squared")); return p
def welch(a, b, label):
    t, p = stats.ttest_ind(a, b, equal_var=False); sd = np.sqrt((a.var() + b.var()) / 2); dd = (a.mean() - b.mean()) / sd; TESTS.append((label, "Welch t-test", float(p), float(dd), "Cohen d")); return p
def chi(a, b, label):
    t = pd.crosstab(a, b); c, p, _, _ = stats.chi2_contingency(t); v = np.sqrt(c / (t.values.sum() * (min(t.shape) - 1))); TESTS.append((label, "Chi-square", float(p), float(v), "Cramer's V")); return p
# ---------- general: does anything drive spend / rating? ----------
for col, lab in [("Category", "category"), ("Season", "season"), ("Location", "location"), ("PaymentMethod", "payment method"), ("AgeGroup", "age group"), ("Gender", "gender"), ("FrequencyOfPurchases", "purchase frequency")]:
    anova(d, col, Y, f"Average spend by {lab}")
r, p = stats.pearsonr(d.Age, d[Y]); TESTS.append(("Age vs spend (correlation)", "Pearson r", float(p), float(r), "r")); K["r_age_amt"] = float(r)
r2, p2 = stats.pearsonr(d.PreviousPurchases, d[Y]); K["r_prev_amt"] = float(r2)
welch(d.loc[d.Discount01 == 1, Y], d.loc[d.Discount01 == 0, Y], "Spend, discounted vs not")
welch(d.loc[d.Promo01 == 1, Y], d.loc[d.Promo01 == 0, Y], "Spend, promo code vs none")
for col, lab in [("Category", "category"), ("Season", "season"), ("Location", "location"), ("Gender", "gender")]: anova(d, col, "ReviewRating", f"Review rating by {lab}")
# ---------- TASK 1: discounts by category ----------
rows = []
for c in CATS:
    s = d[d.Category == c]; a, b = s[s.Discount01 == 1][Y], s[s.Discount01 == 0][Y]
    t, p = stats.ttest_ind(a, b, equal_var=False)
    rows.append(dict(cat=c, n=len(s), disc=float(s.Discount01.mean()), promo=float(s.Promo01.mean()), amt=float(s[Y].mean()), amt_d=float(a.mean()), amt_n=float(b.mean()), diff=float(a.mean() - b.mean()), p=float(p),
                     rating=float(s.ReviewRating.mean()), prev=float(s.PreviousPurchases.mean()), rev=float(s[Y].sum()), share=float(s[Y].sum() / d[Y].sum()), weekly=float((s.FrequencyOfPurchases == "Weekly").mean())))
T1 = pd.DataFrame(rows); chi_p = chi(d.Category, d.DiscountApplied, "Discount rate by category")
z = lambda s: (s - s.mean()) / s.std(ddof=0)
T1["weak"] = (-z(T1.amt) - z(T1.rating) - z(T1.prev)) / 3          # high = weakest on spend, rating and repeat buying
T1 = T1.sort_values("weak", ascending=False).reset_index(drop=True)
PRIORITY = list(T1.cat[:2]); PROTECT = T1.cat.iloc[-1]
K.update(disc_chi_p=float(chi_p), disc_diff_sig=int((T1.p < .05).sum()), amt_gap=float(T1.amt.max() - T1.amt.min()), amt_gap_pct=float((T1.amt.max() - T1.amt.min()) / T1.amt.mean()), rate_gap=float(T1.rating.max() - T1.rating.min()))
# ---------- TASK 2: card spending ----------
C = d[d.IsCard == 1].copy()
def card_tab(col, order):
    g = C.groupby(col).agg(card_buyers=(Y, "size"), card_spend=(Y, "sum"), avg_card=(Y, "mean")).reindex(order)
    g["all_buyers"] = d.groupby(col).size().reindex(order); g["card_share"] = g.card_buyers / g.all_buyers; g["spend_share"] = g.card_spend / g.card_spend.sum(); return g.reset_index().rename(columns={col: "group"})
T2a, T2s, T2l = card_tab("AgeGroup", AGE_ORDER), card_tab("Season", SEAS), card_tab("Location", LOCS)
pa = anova(C, "AgeGroup", Y, "Card spend by age group"); ps = anova(C, "Season", Y, "Card spend by season"); pl = anova(C, "Location", Y, "Card spend by location")
rc, pc = stats.pearsonr(C.Age, C[Y]); TESTS.append(("Age vs card spend (correlation)", "Pearson r", float(pc), float(rc), "r"))
welch(C[Y], d.loc[d.IsCard == 0, Y], "Spend, card vs other payment")
K.update(card_n=int(len(C)), card_avg=float(C[Y].mean()), noncard_avg=float(d.loc[d.IsCard == 0, Y].mean()), p_age=float(pa), p_season=float(ps), p_loc=float(pl), r_age_card=float(rc), p_age_card=float(pc))
HA = C.pivot_table(index="AgeGroup", columns="Season", values=Y, aggfunc="mean").reindex(index=AGE_ORDER, columns=SEAS)
HL = C.pivot_table(index="Location", columns="Season", values=Y, aggfunc="mean").reindex(index=LOCS, columns=SEAS)
# ---------- TASK 3: clustering ----------
F = ["Age", Y, "ReviewRating", "PreviousPurchases", "FrequencyScore", "Subscribed01", "Discount01", "Promo01", "Express01", "Female01"]   # first 5 form the clusters
FL = {"Age": "Age", Y: "Purchase amount", "ReviewRating": "Review rating", "PreviousPurchases": "Previous purchases", "FrequencyScore": "Purchase frequency", "Subscribed01": "Subscribed", "Discount01": "Discount used", "Promo01": "Promo code used", "Express01": "Express shipping", "Female01": "Female"}
FC = ["Age", Y, "ReviewRating", "PreviousPurchases", "FrequencyScore"]          # features used to form the clusters (numbers and purchase frequency)
ZALL = StandardScaler().fit_transform(d[F]); Z = StandardScaler().fit_transform(d[FC]); rng = np.random.default_rng(7)
Zs = np.column_stack([rng.permutation(Z[:, j]) for j in range(Z.shape[1])])
KS = []
for k in range(2, 9):
    km = KMeans(k, n_init=30, random_state=42).fit(Z); ks = KMeans(k, n_init=30, random_state=42).fit(Zs)
    KS.append(dict(k=k, inertia=float(km.inertia_), sil=float(silhouette_score(Z, km.labels_)), sil_shuf=float(silhouette_score(Zs, ks.labels_))))
KS = pd.DataFrame(KS); BEST = int(KS[(KS.k >= 3) & (KS.k <= 6)].sort_values("sil", ascending=False).k.iloc[0])
km = KMeans(BEST, n_init=100, random_state=42).fit(Z); lab = km.labels_
ref = lab; ari = [adjusted_rand_score(ref, KMeans(BEST, n_init=100, random_state=s).fit_predict(Z)) for s in range(1, 9)]
order = pd.Series(lab).value_counts().index.tolist(); remap = {o: i + 1 for i, o in enumerate(order)}; d["Cluster"] = [remap[x] for x in lab]
zf = pd.DataFrame(ZALL, columns=F); zf["Cluster"] = d.Cluster.values; ZM = zf.groupby("Cluster")[F].mean()
eta = {f: float(1 - sum(((zf.loc[zf.Cluster == c, f] - zf.loc[zf.Cluster == c, f].mean()) ** 2).sum() for c in ZM.index) / ((zf[f] - zf[f].mean()) ** 2).sum()) for f in F}
DOM = sorted([(f, eta[f]) for f in FC], key=lambda x: -x[1]); ETA_ALL = {FL[f]: v for f, v in eta.items()}
TAG = {"Age": ("older", "younger"), Y: ("bigger spenders", "smaller spenders"), "ReviewRating": ("higher raters", "lower raters"), "PreviousPurchases": ("repeat customers", "newer customers"), "FrequencyScore": ("frequent buyers", "occasional buyers"),
       "Subscribed01": ("subscribers", "non-subscribers"), "Discount01": ("discount users", "full-price buyers"), "Promo01": ("promo-code users", "no promo code"), "Express01": ("express shippers", "standard shippers"), "Female01": ("mostly women", "mostly men")}
CAMP = {("Subscribed01", 1): "Subscriber perks: early access and members-only bundles to keep them subscribed.", ("Subscribed01", 0): "Offer a free-trial subscription with a first-month benefit to convert them.",
        ("Discount01", 1): "Time-limited, targeted discounts; they already respond to price offers.", ("Discount01", 0): "Keep full prices; use new-arrival and quality messaging instead of discounts.",
        ("Promo01", 1): "Send personal promo codes by email or app; they use codes.", ("Promo01", 0): "Do not rely on promo codes; use loyalty points or free shipping.",
        ("FrequencyScore", 1): "Reward frequent buyers with a loyalty tier and bundle offers.", ("FrequencyScore", 0): "Re-engage with reminder emails and a 'we miss you' offer.",
        ("PreviousPurchases", 1): "Invite to a loyalty or referral programme; they know the store.", ("PreviousPurchases", 0): "Welcome journey: onboarding email series and a second-purchase incentive.",
        (Y, 1): "Upsell and cross-sell premium items and bundles.", (Y, 0): "Entry-price bundles and 'add one more item' offers to lift basket size.",
        ("ReviewRating", 1): "Ask for reviews and referrals; they are satisfied.", ("ReviewRating", 0): "Service-recovery follow-up and a short survey to find the cause of low ratings.",
        ("Express01", 1): "Highlight fast delivery and premium shipping tiers.", ("Express01", 0): "Free standard shipping thresholds to raise order value.",
        ("Age", 1): "Use channels and content suited to older shoppers (email, clear product detail).", ("Age", 0): "Use social and mobile-first content for younger shoppers.",
        ("Female01", 1): "Content and product picks tuned to women's shopping interests.", ("Female01", 0): "Content and product picks tuned to men's shopping interests."}
prof = []; CL = {}
for c in ZM.index:
    zr = ZM.loc[c]; top = zr[FC].abs().sort_values(ascending=False).index[:2].tolist(); tags = [TAG[f][0 if zr[f] > 0 else 1] for f in top]
    s = d[d.Cluster == c]
    name = f"Segment {c}: " + " & ".join(t.capitalize() if i == 0 else t for i, t in enumerate(tags))
    CL[int(c)] = dict(name=name, top=top, tags=tags, camp=[CAMP[(f, 1 if zr[f] > 0 else 0)] for f in top])
    prof.append(dict(cluster=int(c), name=name, n=len(s), share=len(s) / N, age=float(s.Age.mean()), amt=float(s[Y].mean()), rating=float(s.ReviewRating.mean()), prev=float(s.PreviousPurchases.mean()), weekly=float((s.FrequencyOfPurchases == "Weekly").mean()),
                     sub=float(s.Subscribed01.mean()), disc=float(s.Discount01.mean()), promo=float(s.Promo01.mean()), express=float(s.Express01.mean()), female=float(s.Female01.mean()), rev_share=float(s[Y].sum() / d[Y].sum()), card=float(s.IsCard.mean()),
                     z_top=[(FL[f], float(zr[f])) for f in top]))
d["ClusterName"] = d.Cluster.map({k: v["name"] for k, v in CL.items()})
CATP = {}
for col in ["Category", "Season", "Location", "PaymentMethod"]:
    t = pd.crosstab(d.Cluster, d[col]); CATP[col] = float(stats.chi2_contingency(t)[1])
K.update(k=BEST, sil=float(KS.loc[KS.k == BEST, "sil"].iloc[0]), sil_shuf=float(KS.loc[KS.k == BEST, "sil_shuf"].iloc[0]), ari_mean=float(np.mean(ari)), ari_min=float(np.min(ari)), sil_max=float(KS.sil.max()), sil_shuf_max=float(KS.sil_shuf.max()))
Kt = len(TESTS); K["n_tests"] = Kt; K["n_sig"] = int(sum(t[2] < .05 for t in TESTS)); K["bonf"] = 0.05 / Kt; K["n_bonf"] = int(sum(t[2] < 0.05 / Kt for t in TESTS)); K["exp_false"] = Kt * 0.05
K["sig_list"] = [(t[0], t[2]) for t in TESTS if t[2] < .05]
# ---------- charts ----------
def bars(ax, labels, vals, hi=None, fmt="{:.0f}", color=BLUE):
    cols = [ORANGE if (hi is not None and l == hi) else color for l in labels]; b = ax.bar(labels, vals, color=cols)
    for r, v in zip(b, vals): ax.text(r.get_x() + r.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
def save(fig, nme): fig.tight_layout(); fig.savefig(f"charts/{nme}.png"); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); bars(ax[0], T1.cat, T1.disc * 100, fmt="{:.1f}%"); ax[0].set_title("Share of purchases with a discount, by category"); ax[0].set_ylim(0, 70); ax[0].tick_params(axis="x", labelrotation=20)
x = np.arange(len(T1)); ax[1].bar(x - .2, T1.amt_d, .4, color=BLUE, label="Discount applied"); ax[1].bar(x + .2, T1.amt_n, .4, color=GREY, label="No discount"); ax[1].set_xticks(x); ax[1].set_xticklabels(T1.cat, rotation=20); ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("Average purchase (USD): discounted vs not"); ax[1].set_ylim(0, 320); save(fig, "01_discount_by_category")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); o = T1.sort_values("amt"); bars(ax[0], o.cat, o.amt, hi=PRIORITY[0] if PRIORITY[0] in list(o.cat) else None, fmt="${:.0f}"); ax[0].set_title("Average purchase by category (USD)"); ax[0].set_ylim(0, 320); ax[0].tick_params(axis="x", labelrotation=20)
o = T1.sort_values("rating"); bars(ax[1], o.cat, o.rating, fmt="{:.2f}"); ax[1].set_title("Average review rating by category (1-5)"); ax[1].set_ylim(0, 4); ax[1].tick_params(axis="x", labelrotation=20); save(fig, "02_category_spend_rating")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); bars(ax[0], T2a.group, T2a.card_spend / 1000, fmt="${:.0f}k"); ax[0].set_title("Total card spend by age group (USD thousand)"); bars(ax[1], T2a.group, T2a.avg_card, fmt="${:.0f}"); ax[1].set_title("Average card purchase by age group (USD)"); ax[1].set_ylim(0, 320); save(fig, "03_card_spend_age")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); bars(ax[0], T2s.group, T2s.avg_card, fmt="${:.0f}"); ax[0].set_title("Average card purchase by season (USD)"); ax[0].set_ylim(0, 320)
bars(ax[1], T2l.group, T2l.avg_card, fmt="${:.0f}"); ax[1].set_title("Average card purchase by location (USD)"); ax[1].set_ylim(0, 320); ax[1].tick_params(axis="x", labelrotation=20); save(fig, "04_card_spend_season_location")
def heat(Hm, title, nme):
    fig, ax = plt.subplots(figsize=(5.6, 3.8)); im = ax.imshow(Hm.values, cmap="Blues", aspect="auto"); ax.set_xticks(range(Hm.shape[1])); ax.set_xticklabels(Hm.columns); ax.set_yticks(range(Hm.shape[0])); ax.set_yticklabels(Hm.index)
    for i in range(Hm.shape[0]):
        for j in range(Hm.shape[1]): ax.text(j, i, f"${Hm.values[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if Hm.values[i, j] > np.nanmean(Hm.values) + 8 else "#14233c")
    ax.set_title(title); ax.spines[:].set_visible(False); save(fig, nme)
heat(HA, "Average card purchase: age group x season (USD)", "05_heat_age_season"); heat(HL, "Average card purchase: location x season (USD)", "06_heat_location_season")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); ax[0].plot(KS.k, KS.inertia, "o-", color=BLUE); ax[0].set_title("Elbow: total within-cluster distance"); ax[0].set_xlabel("number of clusters (k)")
ax[1].plot(KS.k, KS.sil, "o-", color=BLUE, label="real data"); ax[1].plot(KS.k, KS.sil_shuf, "o--", color=GREY, label="shuffled (no structure)"); ax[1].axvline(BEST, color=ORANGE, lw=1); ax[1].set_title("Silhouette score (higher = clearer groups)"); ax[1].set_xlabel("number of clusters (k)"); ax[1].legend(frameon=False, fontsize=8); save(fig, "07_choose_k")
pc = PCA(2, random_state=0).fit(Z); P = pc.transform(Z); fig, ax = plt.subplots(figsize=(5.8, 4.2)); pal = [BLUE, ORANGE, "#5a9e6f", "#8c6bb1", "#999", "#c9a227"]
for c in sorted(d.Cluster.unique()): m = (d.Cluster == c).values; ax.scatter(P[m, 0], P[m, 1], s=6, alpha=.45, color=pal[(c - 1) % 6], label=f"Segment {c}")
ax.legend(frameon=False, markerscale=2, fontsize=8); ax.set_title(f"Customers on the 2 main axes (explain {pc.explained_variance_ratio_.sum():.0%} of variation)"); ax.set_xlabel("component 1"); ax.set_ylabel("component 2"); save(fig, "08_cluster_pca"); K["pca_var"] = float(pc.explained_variance_ratio_.sum())
fig, ax = plt.subplots(figsize=(7.2, 3.8)); im = ax.imshow(ZM.values, cmap="RdBu_r", vmin=-1.3, vmax=1.3, aspect="auto"); ax.set_xticks(range(len(F))); ax.set_xticklabels([FL[f] for f in F], rotation=40, ha="right", fontsize=8); ax.set_yticks(range(len(ZM))); ax.set_yticklabels([f"Segment {c}" for c in ZM.index])
for i in range(ZM.shape[0]):
    for j in range(ZM.shape[1]): ax.text(j, i, f"{ZM.values[i, j]:+.1f}", ha="center", va="center", fontsize=7)
ax.axvline(4.5, color='k', lw=1); ax.set_title("How each segment differs from the average (standard deviations)\nleft of the line: used to form the segments; right: described afterwards", fontsize=9); ax.spines[:].set_visible(False); save(fig, "09_cluster_profile")
pr = pd.DataFrame(prof); fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); bars(ax[0], [f"Seg {c}" for c in pr.cluster], pr.n, fmt="{:,.0f}"); ax[0].set_title("Customers per segment")
bars(ax[1], [f"Seg {c}" for c in pr.cluster], pr.amt, fmt="${:.0f}"); ax[1].set_title("Average purchase per segment (USD)"); ax[1].set_ylim(0, 330); save(fig, "10_cluster_size_spend")
pm = d.groupby("PaymentMethod")[Y].agg(["size", "sum", "mean"]).sort_values("sum", ascending=False); fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); bars(ax[0], pm.index, pm["sum"] / 1000, fmt="${:.0f}k"); ax[0].set_title("Total spend by payment method (USD thousand)"); ax[0].tick_params(axis="x", labelrotation=20)
bars(ax[1], pm.index, pm["mean"], fmt="${:.0f}"); ax[1].set_title("Average purchase by payment method (USD)"); ax[1].set_ylim(0, 320); ax[1].tick_params(axis="x", labelrotation=20); save(fig, "11_payment_methods")
# ---------- save ----------
d.to_csv("customers_clean.csv", index=False)
exp = dict(K=K, T1=T1.to_dict("records"), T2a=T2a.to_dict("records"), T2s=T2s.to_dict("records"), T2l=T2l.to_dict("records"), KS=KS.to_dict("records"), PROF=prof, CL={str(k): v for k, v in CL.items()}, DOM=[(FL[f], v) for f, v in DOM],
           TESTS=TESTS, PRIORITY=PRIORITY, PROTECT=PROTECT, CATP=CATP, AGE_ORDER=AGE_ORDER, PAY=pm.reset_index().to_dict("records"), ETA_ALL=ETA_ALL, FC=[FL[f] for f in FC], F=[FL[f] for f in F], ZM=ZM.round(3).values.tolist())
json.dump(exp, open("results.json", "w"), indent=1, default=float)
print("n", N, "k", BEST, "sil", round(K["sil"], 3), "shuf", round(K["sil_shuf"], 3), "ARI", round(K["ari_mean"], 2), round(K["ari_min"], 2)); print("priority", PRIORITY, "protect", PROTECT)
print([p["name"] for p in prof]); print("dominant", [(a, round(b, 2)) for a, b in exp["DOM"][:4]]); print("sig", K["sig_list"], "tests", Kt)
print(pr[["cluster", "n", "age", "amt", "rating", "prev", "weekly", "sub", "disc", "promo", "express", "female"]].round(2).to_string())
