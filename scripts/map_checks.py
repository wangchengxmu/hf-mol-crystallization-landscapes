"""Recipe-grouped validation sensitivity on the supplied stock fractions."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_curve
from canonical import make_five_component_phase_atlas as atlas


def near_groups(frame, tolerance=1e-4):
    """Conservative sensitivity check, not a change to the recorded recipes."""
    f = frame.copy()
    x = f[atlas.FRACTION_COLUMNS].to_numpy()
    original = f.formulation_group_id.to_numpy()
    close = cdist(x, x, metric="chebyshev") <= tolerance
    _, cluster = connected_components(close | (original[:, None] == original), directed=False)
    key = {k: min(original[cluster == k]) for k in set(cluster)}
    f["formulation_group_id"] = [key[k] for k in cluster]
    f["formulation_weight"] = 1 / f.groupby("formulation_group_id").sample_id.transform("size")
    return f


def main():
    rows, summary, folds, curves = [], [], [], []
    systems = {l: atlas.model_audit(l) for l in atlas.SYSTEMS}
    points = atlas.ilr_transform(atlas.common_domain_samples(systems))
    for l, original in systems.items():
        merged = near_groups(original.frame)
        for group, audit in (("as_recorded", original),
                             ("near_1e-4", atlas.model_audit(l, frame=merged)),
                             ("acid_linker_only", atlas.model_audit(l, two_variable=True))):
            predicted = audit.mean_oof_probability
            observed = audit.labels
            weights = audit.weights
            tn, fp, fn, tp = confusion_matrix(observed, predicted >= .5).ravel()
            summary.append(dict(system=l, analysis=group, groups=len(set(audit.groups)),
                                weighted_auc=atlas.weighted_auc(observed, predicted, weights),
                                balanced_accuracy_at_05=balanced_accuracy_score(
                                    observed, predicted >= .5, sample_weight=weights),
                                true_neg=tn, false_pos=fp, false_neg=fn, true_pos=tp))
            fpr, tpr, thresholds = roc_curve(observed, predicted, sample_weight=weights)
            curves.append(pd.DataFrame(dict(system=l, analysis=group, false_positive_rate=fpr,
                                            true_positive_rate=tpr, cutoff=thresholds)))
            for i in range(atlas.OUTER_REPEATS):
                folds.append(pd.DataFrame(dict(system=l, analysis=group, repeat=i,
                    sample_id=audit.frame.sample_id, recipe_group=audit.groups,
                    fold=audit.frame[f"fold_{i}"], heldout_score=audit.frame[f"heldout_score_{i}"],
                    mean_heldout_score=predicted, observed=observed, weight=weights)))
            if group == "acid_linker_only":
                continue
            scores = np.vstack([m.predict_proba(points)[:, 1] for m in audit.fitted_models])
            for cutoff in (.3, .4, .5, .6, .7, .8):
                fractions = (scores >= cutoff).mean(axis=1)
                rows.append(dict(system=l, analysis=group, cutoff=cutoff, n=len(points),
                                 median_fraction=np.median(fractions),
                                 q025=np.quantile(fractions, .025), q975=np.quantile(fractions, .975)))
    for name, df in (("map_cutoffs", pd.DataFrame(rows)), ("validation_sensitivity", pd.DataFrame(summary)),
                     ("fold_assignments", pd.concat(folds)), ("roc_curves", pd.concat(curves))):
        df.to_csv(atlas.OUTPUT / f"{name}.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
