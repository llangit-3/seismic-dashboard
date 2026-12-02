import pandas as pd

from src.catalog_stats import load_stats

s = load_stats()
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

print("=== Analysis catalog ===")
print(s["analysis"])

print("\n=== Mc per era (all magnitudes >= 4.0) ===")
eras = pd.DataFrame(s["mc_eras"])
print(eras[["era", "n", "maxc", "maxc_corrected", "gft95", "gft90", "mc", "method",
            "b", "b_ci_low", "b_ci_high", "b_at_target", "b_at_target_low",
            "b_at_target_high"]].round(3).to_string(index=False))

print("\n=== b-value versus Mc (analysis years, all magnitude types) ===")
print(pd.DataFrame(s["b_vs_mc"])[["mc", "n", "b", "ci_low", "ci_high"]].round(3)
      .to_string(index=False))

print("\n=== b-value at Mc target ===")
b = s["b_value"]
rows = [{"set": k, **b[k]} for k in ("raw", "gk", "zbz")]
rows += [{"set": f"raw/{r['group']}", **{k: v for k, v in r.items() if k != "group"}}
         for r in b["by_type"]]
print(pd.DataFrame(rows)[["set", "n", "b", "se", "ci_low", "ci_high"]].round(3)
      .to_string(index=False))

print("\n=== Declustering ===")
d = s["declustering"]
print("GK  independent:", d["gk"]["n_independent"], "removed: %.1f%%" % (100 * d["gk"]["fraction_removed"]))
print("ZBZ independent:", d["zbz"]["n_independent"], "removed: %.1f%%" % (100 * d["zbz"]["fraction_removed"]),
      "clusters:", d["zbz"]["n_clusters"])
print("ZBZ mixture:", {k: round(v, 2) for k, v in d["zbz"]["threshold"].items()})

print("\n=== Event-process tests (monthly counts) ===")
rows = []
for k in ("raw", "gk", "zbz"):
    t = s["tests"][k]
    rows.append({"set": k, "events": t["n_events"],
                 "mean/month": t["dispersion"]["mean"],
                 "dispersion_idx": t["dispersion"]["dispersion_index"],
                 "p_overdisp": t["dispersion"]["p_overdispersed"],
                 "interevent_CV": t["interevent"]["cv"],
                 "KS_p": t["interevent"]["p_value"],
                 "trend_tau": t["annual_trend"]["kendall_tau"],
                 "trend_p": t["annual_trend"]["p_value"],
                 "LB12_p": t["autocorrelation"]["ljung_box_lag12_p"]})
print(pd.DataFrame(rows).round(4).to_string(index=False))