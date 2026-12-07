"""Subject-independent splits. Always split by subject, never by beat."""
import numpy as np
from sklearn.model_selection import GroupKFold

from .config import DS1, DS2


def de_chazal_split(meta):
    """Boolean masks (train=DS1, test=DS2). Record-disjoint (201 in DS1, 202 in DS2)."""
    rec = meta["record"].to_numpy()
    return np.isin(rec, DS1), np.isin(rec, DS2)


def loso_splits(meta):
    """Yield (subject, train_idx, test_idx) for each of the 43 subjects."""
    subj = meta["subject"].to_numpy()
    for s in np.unique(subj):
        yield s, np.where(subj != s)[0], np.where(subj == s)[0]


def inner_group_split(meta, train_idx, n_splits=5, seed=0):
    """Split a training set into inner-train / inner-val BY SUBJECT.

    Use it for early stopping or threshold tuning, so the test subject's
    labels are never used. Returns the first fold (inner_tr, inner_val)
    as positions into the full table.
    """
    groups = meta["subject"].to_numpy()[train_idx]
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    remap = {g: i for i, g in enumerate(uniq)}
    g = np.array([remap[x] for x in groups])
    tr, va = next(GroupKFold(n_splits=n_splits).split(train_idx, groups=g))
    return train_idx[tr], train_idx[va]
