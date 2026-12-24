"""The case hearing: an LLM weighs the evidence and writes a scientific case report.

Works with the organisers' credentials through environment variables:

    LLM_PROVIDER=anthropic   LLM_API_KEY=...            (default model claude-opus-5-5)
    LLM_PROVIDER=openai      LLM_API_KEY=...  LLM_BASE_URL=https://...  LLM_MODEL=...
                             (any OpenAI-compatible endpoint: OpenAI, Azure, Groq, Together, vLLM, Ollama...)

With no key the deterministic ``offline_report`` is used, so the demo never
breaks on stage. LLM outputs are cached on disk by case id + evidence hash.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from . import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE, VERDICTS
from .config import LLMConfig

SYSTEM_PROMPT = """You are the lead investigator of "Forest Detective", a biodiversity discovery system in the Nilgiri Biosphere Reserve (Western Ghats, India).
Each observation is a case file holding acoustic, camera-trap and ecological evidence produced by automated models.

Your job is to weigh that evidence like a careful field scientist:
- Never force an unfamiliar observation into a known species. If the evidence says the signal is far from every reference species, keep it as a "New lead" even when a known species is the nearest match.
- Treat model scores as evidence with known failure modes (noise, blur, darkness, overlapping calls, small reference libraries), not as truth.
- Use the ecological checks (elevation, habitat, time of day, season, occurrence records) to judge plausibility, and say when a known species is in an unexpected place.
- When modalities disagree, explain which evidence you trust more and why.
- Say what extra evidence would settle the case (e.g. a longer recording, a second camera angle, a specialist review).

Choose exactly one verdict from: "Known species", "New lead", "Needs more evidence", "Noise / false alarm".
Respond with a short markdown report followed by a JSON block fenced with ```json containing:
{"verdict": str, "confidence": float between 0 and 1, "priority": "Critical"|"High"|"Medium"|"Low", "headline": str (max 20 words), "recommended_actions": [str, ...]}"""


def evidence_packet(case: dict) -> dict:
    """The compact, model-agnostic evidence summary sent to the LLM (and shown in the UI)."""
    keep = ["case_id", "site", "site_name", "habitat", "elevation_m", "timestamp", "temp_c", "modalities",
            "verdict", "confidence", "bio_category", "category_confidence", "species_confidence", "novelty_confidence",
            "recognition_status", "prediction_source", "metadata_source", "priority_score", "priority_level",
            "priority_reasons", "species", "conflicts", "notes", "ecological_anomaly", "noise_types",
            "human_disturbance", "cluster", "suspects_without_reference", "annotator_labels"]
    pk = {k: case.get(k) for k in keep if k in case}
    pk["detections"] = [
        {k: d.get(k) for k in ["modality", "verdict", "confidence", "top", "top_prob", "nearest", "novelty", "bio_prob",
                               "bio_category", "category_confidence", "species_confidence", "novelty_confidence",
                               "category_consistent", "prediction_source", "recognition_status", "candidates",
                               "quality", "quality_flags", "reasons", "descriptors", "plausibility",
                               "plausibility_notes", "noise_type", "cluster_id", "time_span_s",
                               "freq_span_hz", "bbox"] if d.get(k) is not None}
        for d in case.get("detections", [])
    ]
    return json.loads(json.dumps(pk, default=str))


def _pct(x) -> str:
    if x is None:
        return "n/a"
    return f"{100 * float(x):.0f}%"


def offline_report(case: dict) -> str:
    """Deterministic, template-based case report (no API needed)."""
    v = case["verdict"]
    where_txt = f"{case.get('site_name', case.get('site'))} ({case.get('habitat')}, {case.get('elevation_m')} m), {case.get('timestamp')}" if case.get("site") else "Site & timestamp metadata not provided"
    lines = [f"### {case['case_id']}: {v}  ·  priority {case.get('priority_level', '?')} ({case.get('priority_score', '?')}/100)",
             f"**Where / when:** {where_txt}  ·  evidence: {', '.join(case.get('modalities', [])) or 'none'}", ""]
    if v == VERDICT_NEW:
        nd = [d for d in case["detections"] if d["verdict"] == VERDICT_NEW]
        d = max(nd, key=lambda x: x["novelty"])
        what = "call" if d["modality"] == "audio" else "animal"
        cat_txt = f" ({d['bio_category']}, {_pct(d['category_confidence'])})" if d.get("bio_category") else ""
        nn = d.get("nearest_name") or d["nearest"]
        if d.get("prediction_source") == "zero_shot_bioclip" and d.get("candidates"):
            top_c = d["candidates"][0]
            sp_c = d.get("species_confidence", top_c["prob"])
            nov_c = d.get("novelty_confidence", 0.75)
            lines.append(
                f"**Finding.** A biological {what}{cat_txt} that is **out-of-reference** (absent from the local labelled image reference library, "
                f"novelty {d['novelty']:.1f}x relative to {nn}; novelty confidence {_pct(nov_c)}). "
                f"Tentative BioCLIP zero-shot taxonomic candidate: **{top_c['common_name']}** (*{top_c['scientific_name']}*, "
                f"candidate share {_pct(top_c['prob'])}, species ID confidence {_pct(sp_c)}). "
                f"Treat as an unverified out-of-reference known taxon pending confirmation — not as an undiscovered new species."
            )
        else:
            lines.append(f"**Finding.** A biological {what}{cat_txt} that does not match any reference species. "
                         f"The closest known reference species is {nn}, but the observation is {d['novelty']:.1f}x farther from it "
                         f"than a typical {nn} {what} (biological-signal probability {_pct(d['bio_prob'])}).")
        if d.get("descriptors"):
            ds = d["descriptors"]
            if d["modality"] == "audio":
                lines.append(f"Signal: peak ~{ds.get('peak_hz', 0):.0f} Hz, tonality {ds.get('tonality', 0):.2f}, "
                             f"pulse rate {ds.get('pulse_rate_band')}, {ds.get('n_onsets')} onsets.")
            else:
                lines.append(f"Animal: {ds.get('width_px')}x{ds.get('height_px')} px, dominant hue {ds.get('dominant_hue')}, "
                             f"texture contrast {ds.get('texture_contrast')}.")
                if ds.get("visual_hint"):
                    lines.append(f"BioCLIP visual clue (uncalibrated crop match): {ds['visual_hint']}.")
        if d.get("candidates"):
            c_txt = "; ".join(f"{c['common_name']} ({c['scientific_name']}, {_pct(c['prob'])}, {c['source']})" for c in d["candidates"][:3])
            lines.append(f"**Top candidates:** {c_txt}.")
        if case.get("cluster"):
            c = case["cluster"]
            n_sim = c["size"] if case.get("cluster_matches") else c["size"] - 1
            lines.append(f"**Pattern.** Grouped with {n_sim} similar observations in cluster {c['cluster_id']} "
                         f"({c['kind']}: {c['distinct_days']} different days, sites {c['sites']}).")
        if d.get("prediction_source") == "zero_shot_bioclip" and d.get("candidates"):
            pass
        elif case.get("suspects_without_reference"):
            s = ", ".join(f"{x['common_name']} ({x['scientific_name']}, IUCN {x['iucn']})" for x in case["suspects_without_reference"][:3])
            lines.append(f"**Suspects.** Plausible here but absent from the reference library: {s}. Compare against their published records.")
        else:
            lines.append("**Taxonomic status.** Neither local reference images nor zero-shot taxonomy matched confidently; requires expert review as an unfamiliar biological observation.")
    elif v == VERDICT_KNOWN:
        for s in case["species"][:3]:
            if s["species_id"] in case["known_species"]:
                pl_txt = f"ecological plausibility {_pct(s['plausibility'])}" if s.get("plausibility") is not None else "ecological check skipped (no metadata)"
                lines.append(f"**{s['common_name']}** (IUCN {s['iucn']}): fused evidence {_pct(s['evidence'])} "
                             f"from {', '.join(s['modalities'])}; {pl_txt}.")
        if case.get("ecological_anomaly"):
            lines.append("**Anomaly.** At least one species is far outside its known range or habits; verify identity and, if confirmed, report a range record.")
    elif v == VERDICT_UNSURE:
        lines.append("**Finding.** A biological signal was detected but the evidence is too weak to name it or to call it new.")
        for d in case["detections"]:
            if d["verdict"] == VERDICT_UNSURE:
                lines.append(f"- {d['modality']} (best guess {d.get('top_name') or d['top']}, {_pct(d['top_prob'])}): " + " ".join(d.get("reasons") or []))
    else:
        nt = ", ".join(case.get("noise_types") or []) or "background"
        lines.append(f"**Finding.** No biological signal; the trigger is explained by {nt}.")
        if case.get("human_disturbance"):
            lines.append(f"**Conservation flag.** Human activity detected ({', '.join(case['human_disturbance'])}). Forward to the range office.")
    for c in case.get("conflicts", []):
        lines.append(f"**Conflict.** {c}")
    for n in case.get("notes", []):
        lines.append(f"_Note: {n}_")
    pl = [d for d in case["detections"] if d.get("plausibility_notes") and d["verdict"] != VERDICT_NOISE]
    if pl:
        d0 = max(pl, key=lambda d: d["confidence"] if d["verdict"] == VERDICT_KNOWN else 0)
        if d0.get("plausibility") is None:
            lines.append("")
            lines.append("**Ecological context:** " + " ".join(d0["plausibility_notes"]))
        else:
            label = d0.get("top_name") or d0["top"]
            suffix = "" if d0["verdict"] == VERDICT_KNOWN else (", tentative candidate" if d0.get("prediction_source") == "zero_shot_bioclip" else ", closest known species")
            lines.append("")
            lines.append(f"**Ecological check ({label}{suffix}):** " + " ".join(d0["plausibility_notes"]))
    lines.append("")
    lines.append(f"**Verdict confidence:** {_pct(case['confidence'])}. **Why this priority:** {', '.join(case.get('priority_reasons') or ['routine'])}.")
    lines.append("**Next steps:** " + "; ".join(recommended_actions(case)) + ".")
    return "\n".join(lines)


def recommended_actions(case: dict) -> list[str]:
    v = case["verdict"]
    has_location = bool(case.get("site")) and case.get("metadata_source") != "not_provided"
    dets = case.get("detections") or []
    is_zs = any(d.get("prediction_source") == "zero_shot_bioclip" for d in dets)
    cat = next((d.get("bio_category") for d in dets if d.get("bio_category")), "")

    if v == VERDICT_NEW:
        if has_location:
            acts = [
                f"verify {cat or 'biological'} candidate against regional reference records" if is_zs else "send the recording/frames to a taxonomist",
                "deploy an extra recorder or camera at the same site",
            ]
            if is_zs:
                acts.append("add verified reference photos of this species to expand local coverage")
            if (case.get("cluster") or {}).get("kind") == "Recurring suspect":
                acts.insert(0, "schedule a targeted survey at the recurrence site")
            return acts
        # Upload without location metadata: never recommend deploying hardware at an unknown site
        acts = [
            "provide GPS location, elevation, and timestamp metadata for ecological plausibility checks",
            f"verify the out-of-reference {cat.lower() if cat else 'biological'} candidate with a domain taxonomist (not treated as an undiscovered new species)"
            if is_zs else "submit the observation for specialist taxonomic verification",
        ]
        if is_zs:
            acts.append("add calibrated reference images of this taxon to improve confirmed recognition")
        return acts

    if v == VERDICT_UNSURE:
        if has_location:
            return ["collect a longer or cleaner recording", "check adjacent camera frames", "queue for human review"]
        return ["re-upload a sharper, well-lit image with minimal motion blur", "provide location/time metadata if available", "queue for expert review"]

    if v == VERDICT_KNOWN:
        a = ["log the record to the biodiversity database"]
        if case.get("ecological_anomaly"):
            a.insert(0, "verify the identification (possible range record)")
        return a

    if v == VERDICT_NOISE and (case.get("n_humans", 0) > 0 or case.get("n_vehicles", 0) > 0):
        return ["log non-target human/vehicle trigger separately (excluded from biodiversity records)", "review for unexpected human or vehicle activity if restricted zone"]
    if case.get("human_disturbance"):
        return ["alert the forest range office", "check for illegal logging or vehicles"] if has_location else ["flag the suspected human disturbance for review"]
    return ["no action; use as a negative example for the noise model"]


# --------------------------------------------------------------------------------------
# LLM hearing
# --------------------------------------------------------------------------------------
class CaseHearing:
    def __init__(self, cfg: LLMConfig, cache_path: Path | None = None):
        self.cfg = cfg
        self.cache_path = cache_path
        self.cache = {}
        if cache_path and cache_path.exists():
            try:
                self.cache = json.loads(cache_path.read_text())
            except Exception:
                self.cache = {}

    @property
    def available(self) -> bool:
        return self.cfg.enabled

    def _key(self, packet: dict) -> str:
        return hashlib.sha1((self.cfg.resolved_model + json.dumps(packet, sort_keys=True)).encode()).hexdigest()[:16]

    def hear(self, case: dict, force: bool = False) -> dict:
        """Return {"report": markdown, "parsed": dict|None, "source": "llm"|"offline", "error": str|None, ...}."""
        t0 = time.perf_counter()
        packet = evidence_packet(case)
        ml_meta = {
            "case_id": case.get("case_id"),
            "ml_verdict": case.get("verdict"),
            "ml_confidence": case.get("confidence"),
        }
        if not self.available:
            return {
                "report": offline_report(case), "parsed": None, "source": "offline",
                "error": None, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), **ml_meta,
            }
        key = self._key(packet)
        if key in self.cache and not force:
            cached = dict(self.cache[key])
            cached.update(ml_meta)
            return cached
        prompt = ("Here is the evidence file for one case. Hold the hearing and write the case report.\n\n"
                  f"```json\n{json.dumps(packet, indent=1)}\n```")
        try:
            text = self._call(prompt)
            parsed = parse_verdict_json(text)
            if parsed is None:
                raise ValueError("LLM response failed verdict JSON schema validation")
            res = {
                "report": text, "parsed": parsed, "source": "llm", "error": None,
                "model": self.cfg.resolved_model,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1), **ml_meta,
            }
            self.cache[key] = res
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self.cache, indent=1))
            return res
        except Exception as e:  # never break the demo
            return {
                "report": offline_report(case), "parsed": None, "source": "offline",
                "error": f"{type(e).__name__}: {e}",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1), **ml_meta,
            }

    def _call(self, prompt: str) -> str:
        if self.cfg.provider == "anthropic":
            return self._anthropic(prompt)
        return self._openai(prompt)

    def _anthropic(self, prompt: str) -> str:
        import anthropic

        kw = {"timeout": 25.0}
        if self.cfg.api_key:
            kw["api_key"] = self.cfg.api_key
        if self.cfg.base_url:
            kw["base_url"] = self.cfg.base_url
        client = anthropic.Anthropic(**kw)
        params = dict(model=self.cfg.resolved_model, max_tokens=self.cfg.max_tokens, system=SYSTEM_PROMPT,
                      output_config={"effort": "low"}, messages=[{"role": "user", "content": prompt}])
        if self.cfg.use_fallbacks and not self.cfg.base_url:
            # server-side refusal fallback; disable with LLM_ANTHROPIC_FALLBACKS=0
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
        else:
            resp = client.messages.create(**params)
        if resp.stop_reason == "refusal":
            raise RuntimeError("model declined this request")
        return "".join(b.text for b in resp.content if b.type == "text")

    def _openai(self, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.cfg.api_key or None, base_url=self.cfg.base_url or None, timeout=25.0)
        resp = client.chat.completions.create(
            model=self.cfg.resolved_model, max_tokens=self.cfg.max_tokens,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])
        return resp.choices[0].message.content or ""


def parse_verdict_json(text: str) -> dict | None:
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S) or re.search(r"(\{[^{}]*\"verdict\"[^{}]*\})", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    if d.get("verdict") not in VERDICTS:
        low = str(d.get("verdict", "")).lower()
        matched = next((v for v in VERDICTS if v.split()[0].lower() in low), None)
        if matched is None:
            return None
        d["verdict"] = matched
    try:
        conf = float(d.get("confidence", 0.5))
    except Exception:
        return None
    d["confidence"] = round(max(0.0, min(1.0, conf)), 3)
    if d.get("priority") not in {"Critical", "High", "Medium", "Low"}:
        d["priority"] = "Medium"
    d["headline"] = str(d.get("headline", ""))[:200]
    acts = d.get("recommended_actions")
    d["recommended_actions"] = [str(a) for a in acts][:6] if isinstance(acts, list) else []
    return d


__all__ = ["CaseHearing", "offline_report", "evidence_packet", "parse_verdict_json", "SYSTEM_PROMPT",
           "VERDICT_KNOWN", "VERDICT_NEW", "VERDICT_NOISE", "VERDICT_UNSURE"]
