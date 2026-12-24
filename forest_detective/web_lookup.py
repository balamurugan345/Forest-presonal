"""Optional online wildlife search & BioCLIP visual re-ranking fallback.

When an uploaded animal lies outside the local labelled reference dataset
(or the local catalog lacks a rare regional/global taxon), this module:
1. Infers the top broad biological Order / Taxonomic Group using offline BioCLIP.
2. Optionally queries free, open scientific search APIs (iNaturalist Taxa Search
   and Wikipedia OpenSearch/Query) for real candidate species in that group.
3. Visually re-ranks all fetched search candidates with BioCLIP text-image
   similarity so only candidates matching the animal's appearance are surfaced.
4. Remains strictly offline-safe (graceful fallback on no-network / timeout) and
   never auto-promotes unverified search candidates into `Known species`.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

from .taxonomy import CAT_AMPHIBIANS, CAT_BIRDS, CAT_INSECTS, CAT_MAMMALS, CAT_OTHER_BIO, CAT_REPTILES

# Broad taxonomic order/family search probes mapped to biological category + iNaturalist iconic taxon
BROAD_ORDER_PROBES: list[tuple[str, str, str, str]] = [
    ("frog toad tree frog burrowing frog", "frog toad Anura", CAT_AMPHIBIANS, "Amphibia"),
    ("salamander newt axolotl tailed amphibian", "salamander newt Caudata", CAT_AMPHIBIANS, "Amphibia"),
    ("caecilian limbless burrowing amphibian", "caecilian Gymnophiona", CAT_AMPHIBIANS, "Amphibia"),
    ("big cat tiger leopard lion jaguar cheetah lynx", "Felidae wild cat", CAT_MAMMALS, "Mammalia"),
    ("wolf fox coyote dhole jackal wild dog canid", "Canidae wild canid", CAT_MAMMALS, "Mammalia"),
    ("deer antelope gazelle elk moose ibex tahr goat", "deer antelope ungulate", CAT_MAMMALS, "Mammalia"),
    ("bear panda sloth bear grizzly", "Ursidae bear", CAT_MAMMALS, "Mammalia"),
    ("monkey macaque langur ape gibbon lemur primate", "primate monkey lemur", CAT_MAMMALS, "Mammalia"),
    ("elephant rhinoceros hippopotamus tapir", "elephant rhinoceros tapir", CAT_MAMMALS, "Mammalia"),
    ("civet mongoose badger otter weasel marten binturong", "viverrid mustelid mongoose", CAT_MAMMALS, "Mammalia"),
    ("pangolin armadillo anteater sloth echidna platypus", "pangolin anteater armadillo", CAT_MAMMALS, "Mammalia"),
    ("kangaroo wallaby koala wombat opossum marsupial", "marsupial kangaroo", CAT_MAMMALS, "Mammalia"),
    ("squirrel rabbit hare capybara porcupine hedgehog", "rodent lagomorph squirrel", CAT_MAMMALS, "Mammalia"),
    ("bat flying fox fruit bat microbat", "bat Chiroptera", CAT_MAMMALS, "Mammalia"),
    ("eagle hawk falcon owl vulture raptor", "raptor owl eagle hawk", CAT_BIRDS, "Aves"),
    ("crane heron stork flamingo pelican ibis waterbird", "crane stork heron", CAT_BIRDS, "Aves"),
    ("songbird flycatcher thrush robin barbet kingfisher woodpecker", "passerine kingfisher barbet", CAT_BIRDS, "Aves"),
    ("hornbill toucan parrot parakeet macaw pigeon", "hornbill parrot pigeon", CAT_BIRDS, "Aves"),
    ("pheasant peafowl quail bustard ostrich cassowary kiwi", "pheasant bustard ratite", CAT_BIRDS, "Aves"),
    ("penguin seabird puffin albatross gull", "penguin seabird", CAT_BIRDS, "Aves"),
    ("snake cobra viper python constrictor", "snake Serpentes", CAT_REPTILES, "Reptilia"),
    ("lizard monitor gecko chameleon iguana skink dragon", "lizard Lacertilia", CAT_REPTILES, "Reptilia"),
    ("crocodile alligator gharial caiman", "crocodilian", CAT_REPTILES, "Reptilia"),
    ("turtle tortoise terrapin sea turtle", "turtle tortoise Testudines", CAT_REPTILES, "Reptilia"),
    ("butterfly moth swallowtail saturniid", "butterfly moth Lepidoptera", CAT_INSECTS, "Insecta"),
    ("beetle stag beetle scarab weevil", "beetle Coleoptera", CAT_INSECTS, "Insecta"),
    ("mantis dragonfly damselfly grasshopper bee wasp", "dragonfly mantis bee insect", CAT_INSECTS, "Insecta"),
    ("spider tarantula scorpion harvestman arachnid", "spider scorpion Arachnida", CAT_OTHER_BIO, "Arachnida"),
    ("crab lobster shrimp octopus snail invertebrate", "crab snail octopus", CAT_OTHER_BIO, "Mollusca"),
]


def infer_broad_probes(
    img_emb: np.ndarray,
    embedder: Any,
    bio_category: str = "",
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Use offline BioCLIP to infer the nearest broad taxonomic order/family probes."""
    cands = [p for p in BROAD_ORDER_PROBES if (not bio_category or p[2] == bio_category)] or list(BROAD_ORDER_PROBES)
    texts = [f"a wildlife photograph of a {p[0]}" for p in cands]
    t_emb = embedder.encode_texts(texts)
    v = img_emb / (np.linalg.norm(img_emb) + 1e-8)
    sims = (v @ t_emb.T).astype(float)
    order = np.argsort(-sims)[:top_k]
    return [
        {
            "query": cands[int(i)][1],
            "category": cands[int(i)][2],
            "iconic_taxon": cands[int(i)][3],
            "sim": round(float(sims[int(i)]), 4),
        }
        for i in order
    ]


def _http_get_json(url: str, timeout: float = 4.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ForestDetective-BiodiversityAI/2.0 (research-offline-safe)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_inaturalist(query: str, iconic_taxon: str, timeout: float = 4.0) -> list[dict[str, str]]:
    params = {
        "q": query,
        "rank": "species",
        "per_page": "10",
        "is_active": "true",
    }
    if iconic_taxon:
        params["iconic_taxa"] = iconic_taxon
    url = "https://api.inaturalist.org/v1/taxa?" + urllib.parse.urlencode(params)
    data = _http_get_json(url, timeout=timeout)
    out: list[dict[str, str]] = []
    for r in data.get("results", []):
        sci = str(r.get("name") or "").strip()
        cname = str(r.get("preferred_common_name") or sci).strip()
        if not sci:
            continue
        photo = ""
        dp = r.get("default_photo") or {}
        if isinstance(dp, dict):
            photo = str(dp.get("medium_url") or dp.get("square_url") or "")
        out.append({
            "common_name": cname,
            "scientific_name": sci,
            "summary": str(r.get("wikipedia_summary") or r.get("iconic_taxon_name") or "").strip()[:220],
            "url": str(r.get("wikipedia_url") or f"https://www.inaturalist.org/taxa/{r.get('id', '')}"),
            "photo_url": photo,
            "source": "iNaturalist Taxa API",
        })
    return out


def _fetch_wikipedia(query: str, timeout: float = 4.0) -> list[dict[str, str]]:
    params = {
        "action": "query",
        "list": "search",
        "srsearch": f"{query} wildlife species",
        "srlimit": "8",
        "format": "json",
    }
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    data = _http_get_json(url, timeout=timeout)
    out: list[dict[str, str]] = []
    for r in (data.get("query") or {}).get("search", []):
        title = str(r.get("title") or "").strip()
        if not title or "list of" in title.lower():
            continue
        snip = str(r.get("snippet") or "")
        for tag in ("<span class=\"searchmatch\">", "</span>", "&quot;"):
            snip = snip.replace(tag, "")
        out.append({
            "common_name": title,
            "scientific_name": "",
            "summary": snip[:220],
            "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
            "photo_url": "",
            "source": "Wikipedia Species Search",
        })
    return out


def search_species_online(
    img_emb: np.ndarray,
    embedder: Any,
    bio_category: str = "",
    seed_candidates: list[dict[str, Any]] | None = None,
    region_hint: str = "",
    enable_network: bool = True,
    force_online: bool = False,
    timeout: float = 4.0,
) -> dict[str, Any]:
    """Identify unfamiliar wildlife via open taxonomic search + BioCLIP visual re-ranking."""
    probes = infer_broad_probes(img_emb, embedder, bio_category=bio_category, top_k=2)
    offline_env = (os.environ.get("FD_OFFLINE") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1") and not force_online
    if not enable_network or offline_env:
        return {
            "status": "offline",
            "probes": probes,
            "matches": [],
            "note": "Offline mode active — skipped live web lookup; using local 180+ taxon BioCLIP catalog only.",
        }

    queries: list[tuple[str, str]] = [(str(p["query"]), str(p["iconic_taxon"])) for p in probes]
    if seed_candidates:
        c0 = seed_candidates[0]
        sname = str(c0.get("common_name") or "").strip()
        if sname:
            queries.insert(0, (f"{sname} {region_hint}".strip(), str(probes[0]["iconic_taxon"]) if probes else ""))

    raw_hits: list[dict[str, str]] = []
    errors: list[str] = []
    for q_txt, icon_tx in queries[:2]:
        try:
            raw_hits.extend(_fetch_inaturalist(q_txt, icon_tx, timeout=timeout))
        except Exception as exc:
            errors.append(f"iNaturalist: {type(exc).__name__}")
        try:
            raw_hits.extend(_fetch_wikipedia(q_txt, timeout=timeout))
        except Exception as exc:
            errors.append(f"Wikipedia: {type(exc).__name__}")

    # Deduplicate by common_name + scientific_name
    seen: set[str] = set()
    uniq_hits: list[dict[str, str]] = []
    for h in raw_hits:
        key = (h["scientific_name"] or h["common_name"]).lower().strip()
        if not key or key in seen:
            continue
        seen.add(key)
        uniq_hits.append(h)

    if not uniq_hits:
        return {
            "status": "unavailable",
            "probes": probes,
            "matches": [],
            "note": (
                f"Live online taxonomic lookup unreachable ({', '.join(errors) or 'no matches'}). "
                "Local BioCLIP predictions remain active."
            ),
        }

    # Visually re-rank EVERY online hit against the uploaded animal embedding using BioCLIP
    prompts = [
        f"a wildlife photograph of {h['common_name']}"
        + (f" ({h['scientific_name']})" if h["scientific_name"] else "")
        + (f", {h['summary']}" if h["summary"] else "")
        for h in uniq_hits[:24]
    ]
    t_emb = embedder.encode_texts(prompts)
    v = img_emb / (np.linalg.norm(img_emb) + 1e-8)
    sims = (v @ t_emb.T).astype(float)
    top_idx = np.argsort(-sims)[:5]
    matches = []
    for idx in top_idx:
        h = uniq_hits[int(idx)]
        rsim = float(sims[int(idx)])
        vis_conf = float(np.clip((rsim - 0.16) / 0.20, 0.05, 0.92))
        matches.append({
            **h,
            "bioclip_sim": round(rsim, 4),
            "visual_confidence": round(vis_conf, 3),
            "status": "Advisory Online Search Candidate (Unconfirmed)",
        })

    return {
        "status": "ok",
        "probes": probes,
        "matches": matches,
        "note": (
            f"Queried open scientific databases (iNaturalist & Wikipedia) across {len(uniq_hits)} candidates "
            "and visually re-ranked with BioCLIP."
        ),
    }
