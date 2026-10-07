"""How much do the evaluation choices in Kılıç's released code inflate accuracy?

Released code (github.com/safaktotales/Sperm-Classification-with-CBAM-and-Deep-Feature-
Engineering, enhanced_cbam_model.py):
  (1) training set is class-balanced by oversampling WITH replacement to 1.2 x median count;
  (2) deep features are extracted from that (oversampled) training loader;
  (3) a supervised selector (SelectKBest f_classif / chi2) or PCA is fit on ALL features;
  (4) a fresh 70/30 split of those features is the "test" set;
  (5) the best of 64 layer x selector x classifier combinations is reported.

We cannot reproduce (2)'s fine-tuned CBAM network on a CPU, so this emulation uses our frozen
ResNet-50 GAP features and isolates the protocol effects (1), (3), (4), (5). Exact feature
copies stand in for augmented copies, so (1) is an upper bound for the duplication effect.

Usage: python scripts/kilic_protocol_emulation.py  -> results/method/v1/kilic_protocol_emulation.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from spermtriage.config import project_root
from spermtriage.data.integrity import load_manifest
from spermtriage.method.analysis import load_predictions

CLASSIFIERS = {
    "SVM_RBF": lambda: SVC(kernel="rbf", C=1.0, random_state=42),
    "SVM_Linear": lambda: SVC(kernel="linear", C=1.0, random_state=42),
    "kNN_3": lambda: KNeighborsClassifier(n_neighbors=3),
    "RF": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
}


def selectors(k: int):
    return {
        "PCA": lambda X, y: PCA(n_components=min(k, X.shape[1], len(X) // 2)).fit_transform(X),
        "FClassif": lambda X, y: SelectKBest(f_classif, k=min(k, X.shape[1])).fit_transform(X, y),
        "Variance": lambda X, y: X[:, np.argsort(X.var(0))[::-1][: min(k, X.shape[1])]],
    }


def oversample(idx: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    counts = {c: np.sum(y[idx] == c) for c in np.unique(y[idx])}
    target = int(np.median(list(counts.values())) * 1.2)
    out = [idx]
    for c, n in counts.items():
        if n < target:
            out.append(rng.choice(idx[y[idx] == c], target - n, replace=True))
    return np.concatenate(out)


def emulate(ds: str) -> list[dict]:
    root = project_root()
    X = np.load(root / "results" / "cache" / "features" / f"{ds}__resnet50__224.npy")
    y = load_manifest(ds)["label_idx"].to_numpy()
    rng = np.random.default_rng(42)
    rows = []
    # Their CNN-training set: a stratified 80% split; DFE uses only that part.
    tr80, _ = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
    for dup in (False, True):
        pool = oversample(tr80, y, rng) if dup else tr80
        Xp, yp = X[pool], y[pool]
        for sel_name, sel in selectors(256).items():
            Z = sel(Xp, yp)  # selector fit on ALL features before the split (leak 3)
            for clf_name, make in CLASSIFIERS.items():
                a, b = train_test_split(
                    np.arange(len(yp)), test_size=0.3, stratify=yp, random_state=42
                )
                clf = make().fit(Z[a], yp[a])
                rows.append(
                    {
                        "dataset": ds,
                        "oversampled_before_split": dup,
                        "selector": sel_name,
                        "classifier": clf_name,
                        "acc_70_30": float((clf.predict(Z[b]) == yp[b]).mean()),
                        "test_rows_with_copy_in_train": float(np.isin(pool[b], pool[a]).mean()),
                    }
                )
    return rows


def main() -> None:
    rows = emulate("hushem") + emulate("smids")
    df = pd.DataFrame(rows)
    out = project_root() / "results" / "method" / "v1" / "kilic_protocol_emulation.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    for ds in ("hushem", "smids"):
        d = df[df.dataset == ds]
        honest = load_predictions("v1", ds, "kilic_lite")
        nested = honest.groupby(["repeat", "fold"])["correct"].mean().mean()
        print(f"\n{ds}: nested 5x5 kilic_lite (honest) = {100 * nested:.1f}%")
        for dup in (False, True):
            dd = d[d.oversampled_before_split == dup]
            print(
                f"  oversampled={dup}: median of 12 configs {100 * dd.acc_70_30.median():.1f}%, "
                f"best-of-12 {100 * dd.acc_70_30.max():.1f}% "
                f"({dd.loc[dd.acc_70_30.idxmax(), 'selector']}+{dd.loc[dd.acc_70_30.idxmax(), 'classifier']}); "
                f"test rows with an exact copy in train: {100 * dd.test_rows_with_copy_in_train.mean():.0f}%"
            )


if __name__ == "__main__":
    main()
