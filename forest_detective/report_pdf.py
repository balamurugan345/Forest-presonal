"""Publication-grade PDF forensic case report generator with annotated evidence images."""
from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE
from .reasoning import recommended_actions

VERDICT_HEX: dict[str, tuple[int, int, int]] = {
    VERDICT_KNOWN: (155, 201, 138),   # #9bc98a green
    VERDICT_NEW: (183, 166, 232),     # #b7a6e8 purple
    VERDICT_UNSURE: (244, 183, 64),   # #f4b740 yellow
    VERDICT_NOISE: (126, 145, 139),   # #7e918b grey
}


def _safe_json(val: Any, fallback: Any = None) -> Any:
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return json.loads(val)
        except Exception:
            return [] if fallback is None else fallback
    return [] if fallback is None else fallback


def _f(val: Any, fallback: float = 0.0) -> float:
    try:
        return fallback if val is None else float(val)
    except (TypeError, ValueError):
        return fallback


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _annotate_image_bytes(ip: Path, img_dets: list[dict[str, Any]], live: bool) -> tuple[bytes, list[tuple[str, bytes]]]:
    """Render crisp numbered bounding boxes + pill tags onto the image and crop individual detections."""
    with Image.open(ip) as im0:
        im_tr0 = ImageOps.exif_transpose(im0) or im0
        im = im_tr0.convert("RGB")
    iw, ih = im.size
    scale = min(1.0, 1280.0 / max(iw, ih))
    if scale < 1.0:
        im = im.resize((max(1, round(iw * scale)), max(1, round(ih * scale))), Image.Resampling.LANCZOS)
    dw, dh = im.size

    draw = ImageDraw.Draw(im, "RGBA")
    font_sz = max(13, round(dw / 48))
    font = _load_font(font_sz)
    stroke_w = max(2, round(dw / 340))
    placed: list[tuple[int, int, int, int]] = []
    crops_out: list[tuple[str, bytes]] = []

    with Image.open(ip) as im_full0:
        im_ftr0 = ImageOps.exif_transpose(im_full0) or im_full0
        im_full = im_ftr0.convert("RGB")
    fw, fh = im_full.size

    n_tag = 0
    for d in img_dets:
        if not (d.get("bbox") and (live or d.get("file") == ip.name or str(ip).endswith(str(d.get("file", ""))))):
            continue
        n_tag += 1
        bn = _safe_json(d.get("bbox_norm"), None)
        if isinstance(bn, list) and len(bn) == 4:
            x0, y0, x1, y1 = round(float(bn[0]) * dw), round(float(bn[1]) * dh), round(float(bn[2]) * dw), round(float(bn[3]) * dh)
            fx0, fy0, fx1, fy1 = round(float(bn[0]) * fw), round(float(bn[1]) * fh), round(float(bn[2]) * fw), round(float(bn[3]) * fh)
        else:
            raw_b = _safe_json(d.get("bbox"), [0, 0, dw, dh])
            x0, y0, x1, y1 = [round(float(v) * scale) for v in raw_b]
            fx0, fy0, fx1, fy1 = [round(float(v)) for v in raw_b]

        x0, y0 = max(0, min(dw - 2, x0)), max(0, min(dh - 2, y0))
        x1, y1 = max(x0 + 2, min(dw, x1)), max(y0 + 2, min(dh, y1))

        oc = str(d.get("object_class") or "animal")
        d_conf = _f(d.get("detector_confidence") if d.get("detector_confidence") is not None else d.get("bio_prob"))
        if oc in ("person", "vehicle"):
            role = "Human" if oc == "person" else "Vehicle"
            short_lbl = f"#{n_tag} {role} {d_conf:.0%}"
            full_lbl = f"#{n_tag} Non-target ({role}) · Det {d_conf:.0%}"
            rgb_col = VERDICT_HEX[VERDICT_NOISE]
        else:
            sp_nm = str(d.get("top_name") or d.get("top") or d.get("taxonomic_family") or "Unresolved").replace(" (tentative)", "")
            sp_conf = _f(d.get("species_confidence"))
            pct = sp_conf if (d.get("top") and sp_conf > 0) else d_conf
            short_name = sp_nm if len(sp_nm) <= 20 else sp_nm[:19] + "…"
            short_lbl = f"#{n_tag} {short_name} {pct:.0%}"
            full_lbl = f"#{n_tag} {d.get('bio_category') or 'Wildlife'}: {sp_nm} ({pct:.0%}) · Q {_f(d.get('quality')):.0%}"
            rgb_col = VERDICT_HEX.get(str(d.get("verdict", VERDICT_UNSURE)), (221, 232, 226))

        rgba_col: tuple[int, int, int, int] = (rgb_col[0], rgb_col[1], rgb_col[2], 255)
        draw.rectangle([x0, y0, x1, y1], outline=rgba_col, width=stroke_w)

        def _place_pill(txt: str, bx0: int = x0, by0: int = y0, bx1: int = x1, by1: int = y1) -> tuple[int, int, int, int, str] | None:
            tb = draw.textbbox((0, 0), txt, font=font)
            tw, th = int(tb[2] - tb[0]), int(tb[3] - tb[1])
            pw, ph = tw + 12, th + 8
            for cx, cy in ((bx0, by0 - ph - 3), (bx0 + 3, by0 + 3), (bx0, by1 + 3), (bx1 - pw, by0 - ph - 3)):
                px = max(4, min(dw - pw - 4, cx))
                py = max(4, min(dh - ph - 4, cy))
                if not any(px < r[2] and px + pw > r[0] and py < r[3] and py + ph > r[1] for r in placed):
                    return px, py, px + pw, py + ph, txt
            return None

        pos = _place_pill(short_lbl) or _place_pill(f"#{n_tag}")
        if pos is None:
            tb = draw.textbbox((0, 0), f"#{n_tag}", font=font)
            pw, ph = int(tb[2] - tb[0]) + 10, int(tb[3] - tb[1]) + 8
            px, py = max(4, min(dw - pw - 4, x0 + 2)), max(4, min(dh - ph - 4, y0 + 2))
            pos = (px, py, px + pw, py + ph, f"#{n_tag}")
        px0, py0, px1, py1, txt = pos
        placed.append((px0 - 2, py0 - 2, px1 + 2, py1 + 2))
        draw.rounded_rectangle([px0, py0, px1, py1], radius=4, fill=(12, 30, 33, 230), outline=rgba_col, width=max(1, stroke_w - 1))
        draw.text((px0 + 6, py0 + 3), txt, font=font, fill=rgba_col)

        # Individual zoomed crop
        pad_px = max(12, int(0.12 * max(fx1 - fx0, fy1 - fy0)))
        crop_im = im_full.crop((max(0, fx0 - pad_px), max(0, fy0 - pad_px), min(fw, fx1 + pad_px), min(fh, fy1 + pad_px)))
        cbuf = io.BytesIO()
        crop_im.save(cbuf, format="JPEG", quality=90)
        crops_out.append((full_lbl, cbuf.getvalue()))

    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), crops_out


def _clean_md_line(line: str) -> str:
    esc = escape(line.strip())
    txt = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
    txt = re.sub(r"\*(.+?)\*", r"<i>\1</i>", txt)
    try:
        ET.fromstring(f"<p>{txt}</p>")
        return txt
    except ET.ParseError:
        return esc


def build_case_pdf(case: dict[str, Any], image_paths: list[Path] | None = None, rep_md: str = "", live: bool = False) -> bytes:
    """Build a structured, offline-capable PDF forensic report with annotated images & confidence metrics."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"Forest Detective · {case.get('case_id', 'CASE')} Report",
    )

    styles = getSampleStyleSheet()
    st_title = ParagraphStyle("FDTitle", parent=styles["Heading1"], fontSize=17, textColor=colors.HexColor("#0f2a2e"), spaceAfter=3)
    st_sub = ParagraphStyle("FDSub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#334155"), spaceAfter=8)
    st_h2 = ParagraphStyle("FDH2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#0f2a2e"), spaceBefore=10, spaceAfter=4)
    st_body = ParagraphStyle("FDBody", parent=styles["Normal"], fontSize=9, leading=13, textColor=colors.HexColor("#1e293b"))
    st_small = ParagraphStyle("FDSmall", parent=styles["Normal"], fontSize=8, leading=10.5, textColor=colors.HexColor("#334155"))

    story: list[Any] = []
    verdict = str(case.get("verdict") or "Needs more evidence")
    conf_pct = round(float(case.get("confidence") or 0.0) * 100)
    pri_lvl = str(case.get("priority_level") or "")
    pri_sc = case.get("priority_score") if case.get("priority_score") is not None else case.get("priority", 0)
    dets = case.get("detections") or []
    det_info = case.get("detector_info") or case.get("detector") or {}

    story.append(Paragraph(f"Forest Detective · Case Report ({escape(str(case.get('case_id', 'CASE')))})", st_title))
    site_txt = case.get("site_name") or case.get("site") or "Not provided (visual-only)"
    time_txt = str(case.get("timestamp") or "Not provided")[:19]
    det_txt = f"{det_info.get('backend', 'MegaDetector v6')} ({det_info.get('version', 'v6b')})" if det_info else "Pipeline"
    story.append(Paragraph(
        f"<b>Verdict:</b> {escape(verdict)} ({conf_pct}% verdict confidence) &nbsp;|&nbsp; "
        f"<b>Priority:</b> {escape(pri_lvl)} {escape(str(pri_sc))}/100<br/>"
        f"<b>Site:</b> {escape(str(site_txt))} &nbsp;|&nbsp; <b>Timestamp:</b> {escape(time_txt)} &nbsp;|&nbsp; "
        f"<b>Detector:</b> {escape(det_txt)} &nbsp;|&nbsp; <b>Model:</b> {escape(str(case.get('model_version', 'v2')))}",
        st_sub,
    ))

    # Annotated image + zoomed object crops
    img_dets = [d for d in dets if d.get("modality") == "image"]
    if image_paths and img_dets:
        for ip in image_paths[:2]:
            if not ip.exists():
                continue
            try:
                ann_bytes, crops = _annotate_image_bytes(ip, img_dets, live=live)
                with Image.open(io.BytesIO(ann_bytes)) as aim:
                    aw, ah = aim.size
            except Exception:
                continue
            disp_w = float(178 * mm)
            disp_h = disp_w * (ah / max(1, aw))
            if disp_h > 105 * mm:
                disp_h = 105 * mm
                disp_w = disp_h * (aw / max(1, ah))
            story.append(Paragraph(f"Visual Evidence & Detections — {escape(ip.name)}", st_h2))
            story.append(RLImage(io.BytesIO(ann_bytes), width=disp_w, height=disp_h))
            story.append(Spacer(1, 5))

            if crops:
                crop_cells: list[list[Any]] = [[], []]
                for lbl, cb in crops[:4]:
                    with Image.open(io.BytesIO(cb)) as cim:
                        cw, ch = cim.size
                    c_w = 40 * mm
                    c_h = min(32 * mm, c_w * (ch / max(1, cw)))
                    crop_cells[0].append(RLImage(io.BytesIO(cb), width=c_w, height=c_h))
                    crop_cells[1].append(Paragraph(escape(lbl), st_small))
                ctbl = Table(crop_cells, colWidths=[44 * mm] * len(crop_cells[0]))
                ctbl.setStyle(TableStyle([
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(ctbl)

    # Identified Object & Percentage Breakdown Table
    if dets:
        story.append(Paragraph("Identified Objects & Confidence Breakdown", st_h2))
        rows: list[list[Any]] = [["#", "Class", "Detector %", "Quality %", "Category (%)", "Identified Taxon", "Species ID %", "Novelty", "Verdict"]]
        for idx, d in enumerate(dets, start=1):
            oc = str(d.get("object_class") or "animal").capitalize()
            dconf = f"{_f(d.get('detector_confidence') if d.get('detector_confidence') is not None else d.get('bio_prob')):.0%}"
            qual = f"{_f(d.get('quality')):.0%}"
            cat_s = f"{d.get('bio_category') or '—'} ({_f(d.get('category_confidence')):.0%})" if d.get("bio_category") else "—"
            sp_name = str(d.get("top_name") or d.get("top") or d.get("object_verdict") or "Unresolved")
            if d.get("scientific_name"):
                sp_name = f"{sp_name}\n({d['scientific_name']})"
            ran_sp = d.get("ran_species_classifier", True)
            sp_pct = f"{_f(d.get('species_confidence')):.0%}" if ran_sp else "Skipped"
            nov_val = d.get("raw_novelty") if d.get("raw_novelty") is not None else d.get("novelty")
            nov = f"{_f(nov_val):.2f}x" if ran_sp else "—"
            vd = str(d.get("object_verdict") or d.get("verdict") or "")
            rows.append([str(idx), oc, dconf, qual, cat_s, sp_name, sp_pct, nov, vd])

        col_w: list[float] = [8 * mm, 15 * mm, 16 * mm, 15 * mm, 29 * mm, 38 * mm, 18 * mm, 15 * mm, 26 * mm]
        dtbl = Table(rows, colWidths=col_w, repeatRows=1)
        dtbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f2a2e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(dtbl)

    # Top-3 Species Candidates
    animal_cands_det = next((d for d in dets if d.get("object_class", "animal") == "animal" and d.get("candidates")), None)
    if animal_cands_det:
        cands = _safe_json(animal_cands_det.get("candidates"), [])
        if cands:
            story.append(Paragraph("Top Plausible Species Candidates", st_h2))
            crows: list[list[Any]] = [["Rank", "Common Name", "Scientific Name", "Category", "Score (%)", "Support"]]
            for rnk, cd in enumerate(cands[:3], start=1):
                crows.append([
                    str(rnk),
                    str(cd.get("common_name") or cd.get("species_id") or ""),
                    str(cd.get("scientific_name") or "—"),
                    str(cd.get("category") or "—"),
                    f"{_f(cd.get('prob')):.1%}",
                    "Reference Library" if cd.get("source") == "reference_library" else "Zero-Shot BioCLIP (Tentative)",
                ])
            ctable = Table(crows, colWidths=[12 * mm, 38 * mm, 42 * mm, 24 * mm, 20 * mm, 44 * mm], repeatRows=1)
            ctable.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#15373b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ]))
            story.append(ctable)

    # Narrative report & Recommended actions
    report_txt = (rep_md or str(case.get("report") or "")).strip()
    if report_txt:
        story.append(Paragraph("Evidence-Based Finding & Explanation", st_h2))
        for raw_ln in report_txt.splitlines():
            clean_ln = raw_ln.strip()
            if not clean_ln or clean_ln.startswith("### "):
                continue
            story.append(Paragraph(_clean_md_line(clean_ln.lstrip("-• ")), st_body))
            story.append(Spacer(1, 2))

    acts = recommended_actions(case)
    if acts:
        story.append(Paragraph("Recommended Investigation", st_h2))
        story.append(Paragraph(escape("; ".join(acts)), st_body))

    doc.build(story)
    return buf.getvalue()
