"""fd_ui: an animated, lag-free UI kit for Streamlit biodiversity apps.

    import fd_ui as ui
    ui.apply_theme()
    picked = ui.case_board(cases)
    ui.spectrogram_player(mel, audio="clip.wav", boxes=[...])
"""
from .components import (VERDICTS, bar_list, camera_frame, case_board, cluster_map, quantize_spectrogram,  # noqa: F401
                         report, score_groups, site_map, spectrogram_player, stat_strip, suspect_lineup, timeline,
                         to_data_url, verdict_card)
from .theme import PALETTE, VERDICT_COLORS, apply_theme  # noqa: F401

__version__ = "0.1.0"
