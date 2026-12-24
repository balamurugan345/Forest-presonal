# fd_ui: drop-in UI kit for a Streamlit Forest Detective app

Animated, low-lag components for case files, spectrograms, camera frames, patterns and sites.
Everything takes plain Python lists and dicts, so it works with whatever your backend returns.

## 1. Install (2 minutes)

1. Copy the `fd_ui/` folder next to your Streamlit app file (same level as the `.py` you run).
2. Copy `fd_ui/streamlit_config.toml` to `.streamlit/config.toml` in your project
   (or merge its `[theme]` block into the one you have). This sets Streamlit's own widgets to the same palette.
3. No new pip packages. Needs `streamlit>=1.40` (`st.fragment`, `st.segmented_control`), `numpy`, and `Pillow` only for `camera_frame`.
4. Check it works on your machine first:

```bash
streamlit run fd_ui/example_minimal.py
```

## 2. Use it

```python
import fd_ui as ui

ui.apply_theme("Forest Detective")          # first line after imports

picked = ui.case_board(cases)               # returns the clicked case id
ui.verdict_card("New lead", 0.92, headline="Does not match any species in the reference library.",
                meta=[{"label": "priority", "value": "Critical 88"}], reasons=["recurs on 6 nights"],
                key=f"verdict_{picked}")
ui.spectrogram_player(mel, audio="clip.wav", duration=5, boxes=[{"t0": 1.0, "t1": 2.3, "f0": 5100, "f1": 6600,
                      "label": "New lead", "verdict": "New lead"}], key=f"spec_{picked}")
```

`verdict` values everywhere are the four verdicts: `"Known species"`, `"New lead"`, `"Needs more evidence"`,
`"Noise / false alarm"`. They set the colours. If yours are named differently, map them first.

| Function | What it shows | Input you pass | Returns |
|---|---|---|---|
| `apply_theme()` | Fonts, palette, tabs, buttons, inputs | nothing | |
| `stat_strip(items)` | Headline numbers that count up | `[{"label", "value", "tone"?}]` | |
| `case_board(cases, height)` | Searchable, filterable queue, keyboard friendly | `[{"id", "subject", "verdict", "score"?, "level"?, "site_name"?, "time"?, "cluster"?, "tags"?}]` | clicked id |
| `verdict_card(...)` | Verdict stamp and confidence ring | verdict, confidence 0-1, headline, meta, reasons | |
| `spectrogram_player(spec, audio, ...)` | Spectrogram scans in, plays audio with a moving playhead, click to seek, Raw/Cleaned switch, detection boxes, saliency overlay | 2-D array (freq x time), audio path/bytes/URL, boxes in seconds and Hz | |
| `camera_frame(img, boxes)` | Frame with boxes that draw themselves, Enhance toggle | path / bytes / PIL image, `[{"bbox": [x0,y0,x1,y1], "label", "verdict"}]` | |
| `suspect_lineup(distances)` | Distance to each known species with known/new thresholds | `{"species": distance}` | |
| `bar_list(items, marks)` | Any animated bars (plausibility checks, scores) | `[{"label", "value", "color"?}]` | |
| `score_groups(groups)` | Grouped metric bars, e.g. audio vs camera | see docstring | |
| `cluster_map(points, clusters)` | UMAP/PCA scatter, hover labels, click a pattern | `[{"x", "y", "cluster", "verdict", "label"}]` | clicked cluster id |
| `timeline(events, start, end)` | When and where a pattern recurred | `[{"date", "lane", "verdict", "label"}]` | |
| `site_map(sites)` | Offline site map, new-lead sites pulse | `[{"name", "lat", "lon", "elevation", "habitat", "value", "highlight"}]` | |
| `report(markdown)` | LLM case report text | string | |

Every function's docstring lists the full arguments. `app/ui_demo.py` is a full working app that wires
each component to the Forest Detective pipeline outputs; copy from it.

## 3. Keep it fast (no lag)

The kit already does the heavy lifting in the browser: search, filters, hover, audio playback, the Raw/Cleaned
switch and the Enhance toggle never call Python. A component also skips re-drawing when its inputs did not change.
The lag you still see in Streamlit almost always comes from the Python side. Fix it like this:

1. **Cache loading and models.** `@st.cache_data` for anything that reads files or builds lists
   (cases, CSVs, spectrograms); `@st.cache_resource` for models (classifier, BioCLIP, BirdNET, LLM client).
   Never load a model at the top of the script without this.
2. **Render one screen at a time.** `st.tabs` runs every tab on every rerun. Use
   `st.segmented_control` (or a sidebar radio) and call only the chosen screen's function, as `ui_demo.py` does.
3. **Wrap interactive areas in `@st.fragment`.** Then clicking a case reruns only that fragment, not the whole page.
4. **Send small data.** Pass the spectrogram through `ui.quantize_spectrogram` (done automatically) and keep it
   around 64-128 rows by 300-400 columns. Downscale camera frames to about 1280 px before passing them.
5. **Use stable `key`s.** Give each component a `key` that includes the case id (e.g. `key=f"spec_{case_id}"`).
   The animation then plays once per case and not on every rerun.
6. **Put uploads in `st.form`.** The pipeline runs once on submit and not every time a widget changes.
7. **Precompute in the background.** Run the batch pipeline once and save `cases.json` and CSVs;
   the dashboard only reads them. Only the Investigate screen should run models live.

## 4. Notes

- Fonts load from Google Fonts. Offline they fall back to the system font, and everything still works.
- Motion is switched off automatically when the viewer's OS has "reduce motion" on.
- Audio and images are sent as data URLs, so no file server is needed. For files over about 10 MB pass a URL instead.
- Tested with Streamlit 1.68 and Chrome. Works in any browser that Streamlit supports.
