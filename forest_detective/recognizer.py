"""Open-set recognition: known species vs new lead vs noise vs needs-more-evidence.

The recogniser never has to pick a known species. Three independent signals:

1. **Biological-signal gate**: a noise-vs-biology classifier trained on the noise
   library (ESC-50-like rain, wind, vehicles, chainsaws) or empty camera crops.
2. **Closed-set classifier**: multinomial logistic regression over known species,
   giving class probabilities and an *energy score* (-logsumexp of logits).
3. **Distance-based novelty**: the larger of (a) distance to the nearest
   known-species centroid in the PCA subspace of known species, divided by that
   species' calibrated radius, and (b) the PCA reconstruction error (how much of the
   observation lies *outside* the known-species subspace), divided by its radius.
   Radii are the 95th percentile of *held-out* values from cross-validation, so
   novelty <= 1 means "looks like a typical member", > 1 means "unlike anything we know".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression as _LR
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from . import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE
from .config import OpenSetConfig
from .taxonomy import CAT_NON_BIO


def LogisticRegression(C: float = 1.0, **kw):
    """LogisticRegression with inverse regularisation C, quiet on scikit-learn >= 1.10 (which renamed C)."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        try:
            return _LR(alpha=1.0 / C, **kw) if "alpha" in _LR().get_params() else _LR(C=C, **kw)
        except TypeError:
            return _LR(C=C, **kw)


@dataclass
class Prediction:
    bio_prob: float
    probs: dict[str, float]
    top: str
    top_prob: float
    novelty: float
    nearest: str
    energy: float
    distances: dict[str, float]
    verdict: str = ""
    confidence: float = 0.0
    reasons: list[str] | None = None
    bio_category: str = ""
    category_probs: dict[str, float] | None = None
    category_confidence: float = 0.0
    species_confidence: float = 0.0
    novelty_confidence: float = 0.0
    animal_presence_confidence: float = 0.0
    raw_novelty: float = 0.0
    category_consistent: bool = True
    prediction_source: str = "reference_library"
    recognition_status: str = ""
    candidates: list[dict] | None = None
    margin: float = 0.0
    object_class: str = "animal"
    taxonomic_family: str = ""
    taxonomic_genus: str = ""
    species_status: str = ""

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["probs"] = {k: round(v, 4) for k, v in sorted(self.probs.items(), key=lambda kv: -kv[1])[:5]}
        d["distances"] = {k: round(v, 3) for k, v in sorted(self.distances.items(), key=lambda kv: kv[1])}
        if self.category_probs:
            d["category_probs"] = {k: round(v, 4) for k, v in sorted(self.category_probs.items(), key=lambda kv: -kv[1])}
        return d


class OpenSetRecognizer:
    def __init__(self, cfg: OpenSetConfig, modality: str, C: float = 0.3, **overrides):
        from dataclasses import replace

        self.cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})
        self.modality = modality
        self.C = C

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, y: np.ndarray, X_noise: np.ndarray, seed: int = 0) -> "OpenSetRecognizer":
        y = np.asarray(y)
        self.classes_ = np.array(sorted(set(y)))
        self.scaler = StandardScaler().fit(np.vstack([X, X_noise]))
        Xs, Ns = self.scaler.transform(X), self.scaler.transform(X_noise)
        self.noise_clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000).fit(
            np.vstack([Xs, Ns]), np.r_[np.ones(len(Xs)), np.zeros(len(Ns))])

        # held-out distance calibration
        ratios = {c: [] for c in self.classes_}
        resid: list[float] = []
        n_splits = int(min(4, np.bincount(np.searchsorted(self.classes_, y)).min()))
        if n_splits >= 2:
            for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(Xs, y):
                pca, cents, _ = self._fit_space(Xs[tr], y[tr])
                Z = pca.transform(Xs[te])
                resid += list(self._residual(pca, Xs[te], Z))
                for z, c in zip(Z, y[te]):
                    ratios[c].append(float(np.linalg.norm(z - cents[c])))
        self.pca, self.centroids, train_d = self._fit_space(Xs, y)
        self.radius = {}
        for c in self.classes_:
            vals = ratios[c] if len(ratios[c]) >= 3 else train_d[c]
            self.radius[c] = float(np.percentile(vals, self.cfg.radius_percentile)) + 1e-6
        self.resid_radius = float(np.percentile(resid if len(resid) >= 5 else self._residual(self.pca, Xs, self.pca.transform(Xs)),
                                                self.cfg.radius_percentile)) + 1e-6
        # L2-cosine hybrid centroids & CV 90th-pct radii in normalized embedding space (optional, for BioCLIP v2)
        if getattr(self.cfg, "use_cosine_hybrid", False):
            Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
            cos_r_cv: dict[str, list[float]] = {c: [] for c in self.classes_}
            if n_splits >= 2:
                for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(Xn, y):
                    c_tr = {c: Xn[tr][y[tr] == c].mean(0) for c in self.classes_ if np.any(y[tr] == c)}
                    for c in c_tr:
                        c_tr[c] = c_tr[c] / max(float(np.linalg.norm(c_tr[c])), 1e-8)
                    for xv, yv in zip(Xn[te], y[te]):
                        if yv in c_tr:
                            cos_r_cv[yv].append(float(1.0 - np.dot(xv, c_tr[yv])))
            self.cos_centroids_: dict[str, np.ndarray] = {}
            self.cos_radii_: dict[str, float] = {}
            for c in self.classes_:
                cent = Xn[y == c].mean(0)
                cent = cent / max(float(np.linalg.norm(cent)), 1e-8)
                self.cos_centroids_[c] = cent
                vals = cos_r_cv[c] if len(cos_r_cv[c]) >= 3 else list(1.0 - (Xn[y == c] @ cent))
                self.cos_radii_[c] = float(max(np.percentile(vals, 90), 0.08))

        self.clf = LogisticRegression(C=self.C, max_iter=5000).fit(Xs, y)
        # reference energy distribution for interpretation
        df_s = self.clf.decision_function(Xs)
        if df_s.ndim == 1:
            df_s = np.column_stack([-df_s, df_s])
        self.ref_energy = np.percentile(-logsumexp(df_s, axis=1), [5, 50, 95])
        return self

    @staticmethod
    def _residual(pca, Xs, Z):
        """Reconstruction error: how much of the observation lies outside the known-species subspace."""
        return np.linalg.norm(Xs - pca.inverse_transform(Z), axis=1)

    def _fit_space(self, Xs, y):
        k = int(min(self.cfg.pca_dims, Xs.shape[1], max(2, len(Xs) - 1)))
        pca = PCA(n_components=k, random_state=0).fit(Xs)
        Z = pca.transform(Xs)
        cents = {c: Z[y == c].mean(0) for c in np.unique(y)}
        d = {c: np.linalg.norm(Z[y == c] - cents[c], axis=1) for c in cents}
        return pca, cents, d

    # ------------------------------------------------------------------ predict
    def predict(self, X: np.ndarray) -> list[Prediction]:
        X = np.atleast_2d(X)
        Xs = self.scaler.transform(X)
        bio = self.noise_clf.predict_proba(Xs)[:, 1]
        logits = self.clf.decision_function(Xs)
        if logits.ndim == 1:
            logits = np.column_stack([-logits, logits])
        temp = float(max(getattr(self.cfg, "temperature", 1.0), 0.1))
        if abs(temp - 1.0) > 1e-3:
            z_t = (logits / temp) - (logits / temp).max(axis=1, keepdims=True)
            e_t = np.exp(z_t)
            P = e_t / e_t.sum(axis=1, keepdims=True)
        else:
            P = self.clf.predict_proba(Xs)
        Z = self.pca.transform(Xs)
        res = self._residual(self.pca, Xs, Z) / self.resid_radius
        use_cos = getattr(self.cfg, "use_cosine_hybrid", False) and hasattr(self, "cos_centroids_")
        if use_cos:
            Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        out = []
        for i in range(len(X)):
            dist = {c: float(np.linalg.norm(Z[i] - self.centroids[c])) for c in self.classes_}
            ratio = {c: dist[c] / self.radius[c] for c in self.classes_}
            p_map = {c: float(p) for c, p in zip(self.clf.classes_, P[i])}
            j = int(np.argmax(P[i]))
            top_c = str(self.clf.classes_[j])
            top_p = float(P[i, j])
            if use_cos:
                cos_ratio = {
                    c: float((1.0 - float(np.dot(Xn[i], self.cos_centroids_[c]))) / self.cos_radii_[c])
                    for c in self.classes_
                }
                nearest = min(cos_ratio, key=cos_ratio.get)
                pca_nov = float(max(ratio[nearest], res[i]))
                comb_ratio = {c: 0.4 * ratio[c] + 0.6 * cos_ratio[c] + 0.6 * (1.0 - p_map.get(c, 0.0)) for c in self.classes_}
                nov = float(0.4 * pca_nov + 0.6 * cos_ratio[nearest] + 0.6 * (1.0 - top_p))
                distances_out = comb_ratio
            else:
                nearest = min(ratio, key=ratio.get)
                nov = float(max(ratio[nearest], res[i]))
                distances_out = ratio
            out.append(Prediction(
                bio_prob=float(bio[i]),
                probs=p_map,
                top=top_c, top_prob=top_p,
                novelty=nov, nearest=str(nearest),
                energy=float(-logsumexp(logits[i])), distances=distances_out,
            ))
        return out

    def score_fn(self, target: str | None = None, mode: str = "prob"):
        """Scalar function of a feature vector, for occlusion saliency."""
        def f(x):
            p = self.predict(x[None])[0]
            if mode == "novelty":
                return -p.novelty
            return p.probs.get(target or p.top, 0.0)
        return f

    # ------------------------------------------------------------------ decide
    def decide(
        self,
        p: Prediction,
        quality: float = 1.0,
        species_categories: dict[str, str] | None = None,
        category_min_conf: float = 0.42,
    ) -> Prediction:
        c = self.cfg
        reasons = []
        p.raw_novelty = round(float(p.novelty), 4)
        p.animal_presence_confidence = float(np.clip(p.bio_prob, 0.0, 1.0))
        sorted_p = sorted(p.probs.values(), reverse=True)
        p.margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else float(sorted_p[0] if sorted_p else 0.0)

        # Stage-1 biological category override for clear empty/non-biological scenes
        if p.category_probs and p.bio_category == CAT_NON_BIO and p.category_confidence >= 0.62:
            p.verdict = VERDICT_NOISE
            p.confidence = float(np.clip(p.category_confidence, 0.55, 0.96))
            p.animal_presence_confidence = float(np.clip(1.0 - p.category_confidence, 0.02, 0.40))
            p.species_confidence = 0.0
            p.novelty_confidence = 0.0
            p.top = ""
            p.top_prob = 0.0
            p.recognition_status = "Environmental noise / non-biological object"
            p.prediction_source = "hierarchical_bioclip"
            reasons.append(
                f"Stage-1 biological classifier identified background/non-biological content ({p.category_confidence:.0%}); rejected before species naming."
            )
            p.reasons = reasons
            return p

        # Stage-1 vs reference category consistency check (prevents e.g. Bird -> Mammal errors)
        p.category_consistent = True
        category_uncertain = bool(p.category_probs and p.category_confidence < category_min_conf)
        if p.category_probs and p.bio_category and species_categories and p.top in species_categories:
            ref_cat = species_categories[p.top]
            top_cat_p = float(p.category_confidence)
            ref_cat_p = float(p.category_probs.get(ref_cat, 0.0))
            if p.bio_category != CAT_NON_BIO and ref_cat != p.bio_category and top_cat_p >= max(0.45, category_min_conf) and (top_cat_p - ref_cat_p) >= 0.10:
                p.category_consistent = False

        if category_uncertain and p.bio_category and not p.bio_category.startswith("Uncertain"):
            reasons.append(
                f"Biological category confidence is uncertain ({p.category_confidence:.0%} < {category_min_conf:.0%} threshold); avoiding rigid category filtering."
            )

        min_q = 0.48 if self.modality == "image" else 0.35
        if p.bio_prob < c.noise_max_bio_prob and (not p.category_probs or p.bio_category == CAT_NON_BIO or p.category_confidence < 0.65):
            p.verdict = VERDICT_NOISE
            p.confidence = float(np.clip(1.0 - p.bio_prob, 0.50, 0.97))
            p.species_confidence = 0.0
            p.novelty_confidence = 0.0
            p.top = ""
            p.top_prob = 0.0
            p.species_status = "None"
            p.recognition_status = "Environmental noise / non-biological object"
            reasons.append(f"Biological-signal probability is only {p.bio_prob:.2f}; pattern matches the environmental-noise library.")
        elif (
            p.category_consistent
            and not category_uncertain
            and p.distances[p.top] <= c.known_max_novelty
            and p.novelty <= c.known_max_novelty
            and p.top_prob >= c.known_min_prob
            and p.margin >= 0.08
            and quality >= min_q
        ):
            p.verdict = VERDICT_KNOWN
            p.species_confidence = float(np.clip(p.top_prob * np.clip(1.3 - 0.3 * p.novelty, 0.2, 1.0), 0.1, 0.98))
            p.novelty_confidence = float(np.clip((p.novelty - 0.4) * 0.35, 0.02, 0.30))
            p.confidence = float(p.species_confidence * (quality ** 0.3))
            p.prediction_source = "reference_library"
            p.species_status = "Confirmed"
            p.recognition_status = "Confirmed reference species"
            reasons.append(f"Inside the calibrated range of {p.top} (novelty {p.novelty:.2f} <= {c.known_max_novelty}); classifier probability {p.top_prob:.2f}.")
        elif (
            (not p.category_consistent or p.novelty >= c.new_min_novelty)
            and not category_uncertain
            and quality >= min_q
            and p.bio_prob >= c.noise_max_bio_prob
            and not (p.category_consistent and p.top_prob >= 0.65 and p.distances.get(p.top, 9.0) <= c.new_min_novelty + 0.12)
        ):
            # Outside local reference distribution or biological category mismatch against reference classes
            zs_cands = [cand for cand in (p.candidates or []) if cand.get("source") == "zero_shot_bioclip"]
            zs_top = zs_cands[0] if zs_cands else None
            zs_margin = (zs_top["prob"] - zs_cands[1]["prob"]) if len(zs_cands) >= 2 else (zs_top["prob"] if zs_top else 0.0)
            p.novelty_confidence = float(
                np.clip(0.65 + 0.25 * max(0.0, p.novelty - c.new_min_novelty), 0.65, 0.94)
                if p.category_consistent
                else np.clip(0.75 + 0.20 * p.category_confidence, 0.70, 0.95)
            )
            if not p.category_consistent:
                ref_cat = species_categories.get(p.top, "other") if species_categories else "other"
                reasons.append(
                    f"Blocked cross-category match: visual classifier predicted {p.bio_category} ({p.category_confidence:.0%}), "
                    f"incompatible with reference species {p.top} ({ref_cat})."
                )
            else:
                reasons.append(
                    f"{p.novelty:.1f}x farther than a typical member of the closest reference species ({p.nearest}); refusing to force a reference label."
                )

            if zs_top and zs_top["prob"] >= 0.42 and zs_margin >= 0.08:
                p.verdict = VERDICT_NEW
                p.prediction_source = "zero_shot_bioclip"
                p.recognition_status = "Out-of-reference known taxon (zero-shot BioCLIP candidate)"
                p.top = zs_top["species_id"]
                p.top_prob = float(zs_top["prob"])
                p.species_confidence = float(zs_top.get("calibrated_confidence") or np.clip(zs_top["prob"], 0.20, 0.85))
                cat_c = p.category_confidence if p.category_probs else 0.75
                p.confidence = float(np.clip(0.45 * p.species_confidence + 0.35 * p.novelty_confidence + 0.20 * cat_c, 0.35, 0.88) * (quality ** 0.2))
                reasons.append(
                    f"Out-of-reference BioCLIP candidate: {zs_top['common_name']} ({zs_top['scientific_name']}, "
                    f"candidate share {zs_top['prob']:.0%}, calibrated species confidence {p.species_confidence:.0%}). "
                    f"Absent from local labelled reference images — not classified as an undiscovered new species."
                )
            else:
                p.verdict = VERDICT_NEW
                p.prediction_source = "open_set_unknown"
                p.recognition_status = "Unfamiliar biological observation"
                p.species_status = "Unresolved"
                p.species_confidence = float(zs_top.get("calibrated_confidence", 0.20)) if zs_top else 0.0
                if not p.category_consistent and zs_top and zs_top["prob"] >= 0.35:
                    p.top = zs_top["species_id"]
                    p.top_prob = float(zs_top["prob"])
                elif p.category_probs:
                    p.top = ""
                    p.top_prob = 0.0
                reasons.append(
                    "Zero-shot species candidates were too weak or ambiguous to commit to a specific species name."
                )
                p.confidence = float(np.clip(p.novelty_confidence * min(1.0, max(p.bio_prob, p.category_confidence) + 0.15), 0.40, 0.90))
        else:
            p.verdict = VERDICT_UNSURE
            p.recognition_status = "Ambiguous or low-quality observation"
            p.species_status = "Tentative" if (quality >= 0.30 and p.top_prob >= 0.35) else "Unresolved"
            p.novelty_confidence = float(np.clip(0.45 + 0.35 * max(0.0, p.novelty - 1.0), 0.30, 0.80))
            if not p.category_consistent or (p.category_probs and quality < min_q):
                zs_cands = [cd for cd in (p.candidates or []) if cd.get("source") == "zero_shot_bioclip"]
                if zs_cands and zs_cands[0]["prob"] >= 0.40:
                    p.top = zs_cands[0]["species_id"]
                    p.top_prob = float(zs_cands[0]["prob"])
                    p.species_confidence = float(zs_cands[0].get("calibrated_confidence", zs_cands[0]["prob"]) * max(0.25, quality))
                    p.prediction_source = "zero_shot_bioclip"
                else:
                    p.species_confidence = float(np.clip(p.top_prob * 0.60 * max(0.25, quality), 0.08, 0.52))
            else:
                p.species_confidence = float(np.clip(p.top_prob * 0.75 * max(0.4, quality), 0.10, 0.65))
            p.confidence = float(np.clip(0.50 * (quality ** 0.4) + 0.25 * p.species_confidence, 0.20, 0.62))
            if quality < min_q:
                reasons.append(f"Subject crop quality is insufficient ({quality:.2f} < {min_q:.2f}); refusing automatic species confirmation.")
            if p.distances.get(p.top, 0.0) > c.known_max_novelty:
                reasons.append(f"Reference classifier favours {p.top} but the observation lies outside its calibrated range ({p.distances[p.top]:.2f}).")
            if c.known_max_novelty < p.novelty < c.new_min_novelty:
                reasons.append(f"Novelty {p.novelty:.2f} is in the grey zone between known ({c.known_max_novelty}) and unfamiliar ({c.new_min_novelty}).")
            if p.top_prob < c.known_min_prob:
                reasons.append(f"Top probability {p.top_prob:.2f} is below confirmation threshold {c.known_min_prob}.")
            if p.margin < 0.08:
                reasons.append(f"Narrow probability margin ({p.margin:.2f}) between top species candidates.")
        p.reasons = reasons
        return p
