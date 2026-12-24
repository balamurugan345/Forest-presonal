"""Forest Detective: open-set multimodal biodiversity discovery.

Every recording or photo becomes a case file. The system collects acoustic,
visual and ecological evidence, refuses to force unfamiliar observations into
known species, groups recurring unknowns, and writes an evidence-based report.
"""

__version__ = "0.1.0"

VERDICT_KNOWN = "Known species"
VERDICT_NEW = "New lead"
VERDICT_NOISE = "Noise / false alarm"
VERDICT_UNSURE = "Needs more evidence"
VERDICTS = [VERDICT_KNOWN, VERDICT_NEW, VERDICT_UNSURE, VERDICT_NOISE]
