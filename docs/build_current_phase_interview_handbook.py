from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "NSE_FNO_KRONOS_SYSTEM_DESIGN_INTERVIEW_HANDBOOK.docx"
FREEZE_ID = "c481976f42fd267e740cb99a"
PROGRESS_DB = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "historical_option_labels"
    / "frozen_progress"
    / f"progress_{FREEZE_ID}.sqlite3"
)
GPU_LOG = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "kronos_first"
    / "features_checkpoint_refresh"
    / "full_fno_checkpoint_refresh_20240701_mini_p16_gpu_20260729_081133.stdout.log"
)


NAVY = "0B2545"
BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
GOLD = "9A6B00"
INK = "202124"
MUTED = "5F6368"
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
CALLOUT = "F4F6F9"
RISK = "9B1C1C"
GREEN = "276749"
WHITE = "FFFFFF"


def current_snapshot() -> dict[str, object]:
    finalized = labels = diagnostics = 0
    if PROGRESS_DB.exists():
        with sqlite3.connect(PROGRESS_DB) as connection:
            finalized = int(
                connection.execute("select count(*) from finalized").fetchone()[0]
            )
            rows = connection.execute(
                "select completion_kind, count(*) from finalized "
                "group by completion_kind"
            ).fetchall()
            counts = {str(key): int(value) for key, value in rows}
            labels = counts.get("immutable_label", 0)
            diagnostics = counts.get("manifest_diagnostic", 0)
    gpu_batch = 0
    if GPU_LOG.exists():
        for line in reversed(
            GPU_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        ):
            match = re.match(r"(\d+)/5190\b", line.strip())
            if match:
                gpu_batch = int(match.group(1))
                break
    return {
        "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "option_finalized": finalized,
        "option_labels": labels,
        "option_diagnostics": diagnostics,
        "kronos_batch": gpu_batch,
    }


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for edge, value in (
        ("top", top),
        ("start", start),
        ("bottom", bottom),
        ("end", end),
    ):
        node = tc_mar.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths: list[int], indent: int = 120) -> None:
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.first_child_found_in("w:tblInd")
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent))
    tbl_ind.set(qn("w:type"), "dxa")

    old_grid = table._tbl.tblGrid
    if old_grid is not None:
        table._tbl.remove(old_grid)
    grid = OxmlElement("w:tblGrid")
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    table._tbl.insert(1, grid)

    for row in table.rows:
        for index, cell in enumerate(row.cells):
            width = widths[index]
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
            cell.width = Inches(width / 1440)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def set_font(run, name="Calibri", size=11, color=INK, bold=None, italic=None):
    run.font.name = name
    run._element.get_or_add_rPr()
    run._element.rPr.rFonts.set(qn("w:ascii"), name)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def add_inline_runs(paragraph, text: str, *, size=11, color=INK) -> None:
    pattern = re.compile(r"(\*\*.*?\*\*|`.*?`)")
    cursor = 0
    for match in pattern.finditer(text):
        if match.start() > cursor:
            run = paragraph.add_run(text[cursor : match.start()])
            set_font(run, size=size, color=color)
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_font(run, size=size, color=color, bold=True)
        else:
            run = paragraph.add_run(token[1:-1])
            set_font(run, name="Consolas", size=max(8.5, size - 1), color=DARK_BLUE)
        cursor = match.end()
    if cursor < len(text):
        run = paragraph.add_run(text[cursor:])
        set_font(run, size=size, color=color)


def paragraph_border_left(paragraph, color=BLUE, size=18, space=8) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    borders = p_pr.find(qn("w:pBdr"))
    if borders is None:
        borders = OxmlElement("w:pBdr")
        p_pr.append(borders)
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), str(size))
    left.set(qn("w:space"), str(space))
    left.set(qn("w:color"), color)
    borders.append(left)


def shade_paragraph(paragraph, fill=CALLOUT) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


def add_callout(doc, text: str, kind: str = "key") -> None:
    colors = {
        "key": (BLUE, CALLOUT),
        "risk": (RISK, "FDECEC"),
        "interview": (GOLD, "FFF8E8"),
        "success": (GREEN, "EAF6EF"),
    }
    line, fill = colors.get(kind, colors["key"])
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.16)
    p.paragraph_format.right_indent = Inches(0.08)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.18
    shade_paragraph(p, fill)
    paragraph_border_left(p, line)
    label = {
        "key": "KEY POINT",
        "risk": "FAIL-CLOSED CONSTRAINT",
        "interview": "INTERVIEW LENS",
        "success": "VERIFIED EVIDENCE",
    }.get(kind, "KEY POINT")
    run = p.add_run(label + "  ")
    set_font(run, size=9.5, color=line, bold=True)
    add_inline_runs(p, text, size=10.5, color=INK)


def add_code_block(doc, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.18)
    p.paragraph_format.right_indent = Inches(0.08)
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.0
    shade_paragraph(p, "F7F8FA")
    for index, line in enumerate(text.strip("\n").splitlines()):
        run = p.add_run(line)
        set_font(run, name="Consolas", size=8.5, color="263238")
        if index < len(text.strip("\n").splitlines()) - 1:
            run.add_break()


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    set_font(run, size=9, color=MUTED)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])


def configure_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.right_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor.from_string(INK)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    for name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 18, 10),
        ("Heading 2", 13, BLUE, 14, 7),
        ("Heading 3", 12, DARK_BLUE, 10, 5),
    ):
        style = doc.styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for header in (section.header, section.first_page_header):
        p = header.paragraphs[0]
        p.text = ""
    hp = section.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hr = hp.add_run("KRONOS x DHAN  |  HISTORICAL NSE F&O RESEARCH HANDBOOK")
    set_font(hr, size=8.5, color=MUTED, bold=True)
    fp = section.footer.paragraphs[0]
    add_page_number(fp)


def add_custom_numbering(doc: Document) -> tuple[int, int, int]:
    numbering = doc.part.numbering_part.element
    abstract_ids = [
        int(node.get(qn("w:abstractNumId")))
        for node in numbering.findall(qn("w:abstractNum"))
    ]
    num_ids = [
        int(node.get(qn("w:numId"))) for node in numbering.findall(qn("w:num"))
    ]
    next_abstract = max(abstract_ids, default=0) + 1
    next_num = max(num_ids, default=0) + 1

    def make(fmt: str, text: str, abstract_id: int, num_id: int) -> int:
        abstract = OxmlElement("w:abstractNum")
        abstract.set(qn("w:abstractNumId"), str(abstract_id))
        multi = OxmlElement("w:multiLevelType")
        multi.set(qn("w:val"), "singleLevel")
        abstract.append(multi)
        level = OxmlElement("w:lvl")
        level.set(qn("w:ilvl"), "0")
        start = OxmlElement("w:start")
        start.set(qn("w:val"), "1")
        level.append(start)
        num_fmt = OxmlElement("w:numFmt")
        num_fmt.set(qn("w:val"), fmt)
        level.append(num_fmt)
        lvl_text = OxmlElement("w:lvlText")
        lvl_text.set(qn("w:val"), text)
        level.append(lvl_text)
        suff = OxmlElement("w:suff")
        suff.set(qn("w:val"), "tab")
        level.append(suff)
        p_pr = OxmlElement("w:pPr")
        tabs = OxmlElement("w:tabs")
        tab = OxmlElement("w:tab")
        tab.set(qn("w:val"), "num")
        tab.set(qn("w:pos"), "540")
        tabs.append(tab)
        p_pr.append(tabs)
        ind = OxmlElement("w:ind")
        ind.set(qn("w:left"), "540")
        ind.set(qn("w:hanging"), "270")
        p_pr.append(ind)
        spacing = OxmlElement("w:spacing")
        spacing.set(qn("w:after"), "80")
        spacing.set(qn("w:line"), "300")
        spacing.set(qn("w:lineRule"), "auto")
        p_pr.append(spacing)
        level.append(p_pr)
        abstract.append(level)
        numbering.append(abstract)
        num = OxmlElement("w:num")
        num.set(qn("w:numId"), str(num_id))
        ref = OxmlElement("w:abstractNumId")
        ref.set(qn("w:val"), str(abstract_id))
        num.append(ref)
        numbering.append(num)
        return num_id

    bullet_id = make("bullet", "\u2022", next_abstract, next_num)
    decimal_id = make("decimal", "%1.", next_abstract + 1, next_num + 1)
    return bullet_id, decimal_id, next_abstract + 1


def add_numbering_instance(doc: Document, abstract_id: int) -> int:
    """Create a fresh concrete numbering instance so a new list restarts at 1."""
    numbering = doc.part.numbering_part.element
    num_ids = [
        int(node.get(qn("w:numId"))) for node in numbering.findall(qn("w:num"))
    ]
    num_id = max(num_ids, default=0) + 1
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    ref = OxmlElement("w:abstractNumId")
    ref.set(qn("w:val"), str(abstract_id))
    num.append(ref)
    level_override = OxmlElement("w:lvlOverride")
    level_override.set(qn("w:ilvl"), "0")
    start_override = OxmlElement("w:startOverride")
    start_override.set(qn("w:val"), "1")
    level_override.append(start_override)
    num.append(level_override)
    numbering.append(num)
    return num_id


def apply_numbering(paragraph, num_id: int) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    num_pr = p_pr.find(qn("w:numPr"))
    if num_pr is None:
        num_pr = OxmlElement("w:numPr")
        p_pr.append(num_pr)
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    num = OxmlElement("w:numId")
    num.set(qn("w:val"), str(num_id))
    num_pr.extend([ilvl, num])


TABLES: dict[str, tuple[list[str], list[list[str]], list[int]]] = {
    "scope": (
        ["Concern", "Frozen design"],
        [
            ["Market", "NSE historical F&O stocks plus index research context"],
            ["Sessions", "2023-01-01 through 2026-07-27; 877 fully valid ranking sessions"],
            ["Checkpoints", "09:45, 10:45, 11:45, 12:45, 13:45 IST"],
            ["Ranking", "Five largest gainers and five largest losers versus previous close"],
            ["Price gate", "At least 95% of that session's point-in-time F&O universe must have valid prices"],
            ["Candidate lifetime", "Earlier selections remain eligible; later checkpoints only add candidates"],
            ["Signal data", "Completed 5-minute bars; 1-minute bars for exact entry and option-path labels"],
            ["Instrument", "Long call for bullish direction; long put for bearish direction; no short option opening"],
            ["Holding", "From one minute to at most two validated sessions"],
            ["Current mode", "Historical research only; no live or order endpoint"],
        ],
        [2300, 7060],
    ),
    "numbers": (
        ["Artifact", "Count / evidence", "Meaning"],
        [
            ["Point-in-time universe", "285 symbols across period", "Historical membership, not today's list projected backward"],
            ["Fully valid sessions", "877", "All five checkpoints passed the price-coverage gate"],
            ["Accepted checkpoints", "4,385", "877 sessions x five checkpoints; older draft count 4,389 included partial context"],
            ["Exact rank selections", "43,850", "Top five plus bottom five at every accepted checkpoint"],
            ["Unique stock-session candidates", "17,644", "Authoritative hash-bound first-entry episodes across 877 fully valid sessions"],
            ["Setup events", "79,380", "Every causal setup event, aligned or diagnostic"],
            ["Direction-aligned events", "52,918", "Eligible for the primary directional thesis before data gates"],
            ["Fair Kronos rows", "40,631", "Checkpoint-candidate rows from 2024-07-01 onward"],
            ["Frozen option plan", "158,760 rows", "79,380 setups x ATM and ITM1 variants"],
            ["Planned network labels", "94,486 rows", "Rows requiring historical option acquisition"],
            ["Diagnostics/no fetch", "64,274 rows", "Explicit non-network outcomes; never silently dropped"],
        ],
        [2500, 1900, 4960],
    ),
    "setups": (
        ["Setup family", "Functional idea", "Causal stop reference"],
        [
            ["Higher low", "Bullish pullback retains structure and resumes", "Most recent confirmed swing low"],
            ["Lower high", "Bearish bounce fails below prior structure", "Most recent confirmed swing high"],
            ["Opening retest", "Opening displacement retests and holds/rejects", "Retest candle extreme"],
            ["Opening drive", "Strong early directional range plus participation", "Drive candle extreme"],
            ["VWAP continuation", "Trend remains on correct side of VWAP after pullback", "Prior bar extreme"],
            ["VWAP reclaim", "Bullish return above VWAP after trading below", "Prior low"],
            ["VWAP rejection", "Bearish rejection below VWAP after testing above", "Prior high"],
            ["Exhaustion reversal", "Extended mover loses momentum and reverses", "Prior extreme against reversal"],
            ["Direct mover continuation", "Baseline event at first eligibility checkpoint", "Structure supplied by ledger where valid"],
        ],
        [1900, 5000, 2460],
    ),
    "models": (
        ["Layer", "Question", "Method"],
        [
            ["Kronos scenario features", "What distribution of near-term OHLCV paths does the frozen foundation model produce?", "Pinned Kronos-mini, deterministic seeds, 16 sampled paths, 1m and 5m contexts"],
            ["Directional label", "Did the underlying move far enough in the screened direction?", "Exact-clock 15-minute and 60-minute outcomes rebuilt from one-minute history"],
            ["Probability model", "How likely is directional success, out of sample?", "Logistic and HistGradientBoosting challengers; nested session walk-forward"],
            ["Calibration", "Can a raw score be treated as a probability?", "Calibration-only reliability bins and conservative lower bounds"],
            ["Policy", "Which candidates are admitted and which target is chosen?", "Validation-only probability, EV, top-k, target and capacity thresholds"],
            ["Option label", "What happened to one fixed long option contract after a reproducible entry?", "ATM and ITM1 fixed-strike 1-minute path with 1R-4R targets and trailing"],
            ["Portfolio replay", "Can the strategy coexist under capital and overlap limits?", "Pure chronological replay; future P&L read only after admission"],
        ],
        [2000, 3000, 4360],
    ),
    "safety": (
        ["Control", "How it fails closed"],
        [
            ["Completed candles", "Any incomplete context candle makes that context ineligible"],
            ["Calendar", "Unreviewed session/calendar state is rejected"],
            ["Universe coverage", "Checkpoint rejected below 95% valid-price coverage"],
            ["Point-in-time membership", "A symbol not in that day's F&O membership cannot enter"],
            ["Direction alignment", "Opposite-direction events remain diagnostics, not promoted examples"],
            ["Kronos context", "Missing, malformed, duplicated or noncausal contexts are ineligible; no imputation"],
            ["Option fixed path", "Anything below 100% required fixed-contract coverage is model-ineligible"],
            ["Authentication/rate limits", "Supervisor pauses; it does not manufacture empty data"],
            ["Recent archive", "Rows newer than archive maturity are deferred, never force-fetched or finalized"],
            ["Portfolio capacity", "Excess simultaneous, per-symbol, daily, risk or cooldown candidates are rejected with reason"],
            ["Orders", "Historical adapter exposes only rolling-option history; option order route does not exist"],
        ],
        [2500, 6860],
    ),
    "promotion": (
        ["Gate", "Frozen requirement"],
        [
            ["Base expectancy", "Positive base mean net R and positive rupee P&L"],
            ["Stress expectancy", "Positive tick-stressed net R"],
            ["Uncertainty", "Session-block bootstrap 95% lower confidence bound above zero"],
            ["Coverage", "Signal label coverage at least 95%"],
            ["Scope", "Full frozen data scope and exact provenance verification"],
            ["Split integrity", "No fold/session overlap; embargoed chronological splits"],
            ["Policy selection", "Option calibration and policy choice occur before each test fold"],
            ["Fold selection", "Every required fold must select a policy under its validation rules"],
            ["Multiplicity", "Global Deflated Sharpe confidence at least 95% across the registered trial inventory"],
            ["Risk", "Maximum drawdown no worse than 10%"],
            ["Sample", "At least 100 test trades, 30 traded sessions and 30 total test sessions"],
            ["Daily breadth", "At least three accepted trades per evaluated session as a promotion gate, never a forced quota"],
        ],
        [2500, 6860],
    ),
    "constraints": (
        ["Constraint", "Consequence", "Current response"],
        [
            ["Kronos maximum context", "Cannot feed 6,000 raw candles into one model call", "Use the maximum causal 512 K-lines per timeframe; retain full history for labels and engineered context"],
            ["One-minute OHLC", "Cannot establish a 30-second fill or intrabar event order", "Earliest defensible granularity is one minute; stop wins ties"],
            ["Dhan relative strikes", "ATM buckets change contract as spot moves", "Freeze actual strike at entry and locate that strike in every later minute"],
            ["Stock rolling window ATM +/-3", "Large moves can push fixed strike outside archive", "Require 100% path coverage; quantify failure instead of switching contract"],
            ["No historical bid/ask queue", "Cannot validate market impact or queue position", "Use slippage/tick stress historically; require later no-order forward shadow"],
            ["Archive maturity", "Latest sessions are unavailable for several calendar days", "Stable-partition only recent rows to the tail; keep maturity gate unchanged"],
            ["Dhan request limits", "Acquisition spans batches and days", "Immutable cache, 5,000-request reservations, SQLite cursor and daily cap"],
            ["GPU throughput", "Full 16-path checkpoint generation takes many hours", "Atomic per-batch shards, resumability and pinned deterministic inputs"],
        ],
        [2000, 3000, 4360],
    ),
    "interview_matrix": (
        ["Interview dimension", "Evidence from this system", "What to articulate"],
        [
            ["Requirements", "Top/bottom mover selection, long-option-only, no live orders", "Separate product requirements, research requirements and safety constraints"],
            ["Data correctness", "Point-in-time membership, exact previous close, completed candles", "Information-set discipline is a first-class architecture concern"],
            ["Scale", "66.9M minute rows; 158,760 option-plan rows", "Estimate throughput, I/O locality, API budget and GPU batch time"],
            ["Reliability", "Atomic shards, immutable archives, SQLite cursor, OS lock", "At-least-once fetch plus idempotent finalization approximates exactly-once outcomes"],
            ["ML design", "Nested walk-forward, calibration, conservative probability lower bounds", "Prediction quality is not decision quality; calibration and policy are separate"],
            ["Statistics", "HAC, block bootstrap, Deflated Sharpe, trial inventory", "Control dependence, uncertainty and multiple testing"],
            ["Observability", "Every rejection and failure is a row with provenance", "Missing decisions are data; silent dropping is unacceptable"],
            ["Security/safety", "No order adapter, live gates disabled, token never written to artifacts", "Reduce capability, not merely configuration"],
            ["Trade-offs", "Layered monolith plus research sidecar", "Prefer reproducibility and operator simplicity before distributed services"],
        ],
        [2100, 3500, 3760],
    ),
    "glossary": (
        ["Term", "Interview-ready definition"],
        [
            ["Point-in-time universe", "The exact set of instruments eligible at a historical timestamp; prevents survivorship bias."],
            ["Checkpoint candidate", "One symbol that belongs to the accumulated watchlist at one hourly decision time."],
            ["Episode", "A symbol-session watchlist membership beginning at its first eligible checkpoint."],
            ["Causal feature", "A value computable using only information available by the decision timestamp."],
            ["Label leakage", "Future outcome information entering features, preprocessing, calibration or policy selection."],
            ["Embargo", "A time gap around validation/test boundaries that reduces overlap leakage."],
            ["Purging", "Removing training examples whose label windows overlap a later evaluation window."],
            ["Calibration", "Mapping model scores to empirical outcome frequencies using held-out data."],
            ["Reliability lower bound", "A conservative estimate of success probability for a calibrated score bin."],
            ["Expected value (EV)", "Probability-weighted outcome after costs; admission requires positive conservative EV."],
            ["R multiple", "Profit or loss divided by predefined initial risk."],
            ["Fixed-strike reconstruction", "Tracking the exact option strike selected at entry rather than a moving ATM bucket."],
            ["Immutable archive", "Content-addressed historical response that cannot be overwritten without detection."],
            ["Idempotency", "Repeating a fetch/finalize operation yields the same state rather than duplicate outcomes."],
            ["HAC t-statistic", "A significance statistic robust to heteroskedasticity and autocorrelation."],
            ["Block bootstrap", "Resampling dependent groups such as sessions or weeks instead of independent rows."],
            ["Deflated Sharpe Ratio", "A Sharpe significance adjustment for non-normality and the number of strategies tried."],
            ["Promotion gate", "A predeclared requirement that must pass before a strategy may advance."],
            ["Shadow trading", "Recording decisions and executable quotes without placing orders."],
            ["Fail closed", "Reject or pause when a required component is missing or uncertain."],
        ],
        [2500, 6860],
    ),
}


CONTENT = r"""
# Part I - Executive orientation

## 1. What this project is doing now

The active project is a **historical, research-only evaluation of an NSE F&O stock-mover option-buying strategy**. It is not a live trading system being tuned in production. The research question is deliberately narrower and harder: after reconstructing the information available at each decision time, can a rule that watches the largest F&O gainers and losers, adds completed-candle price structure, uses Kronos as one scenario feature source, and buys a fixed option contract produce positive out-of-sample expectancy after realistic costs and conservative data treatment?

The workflow begins with every historical NSE F&O session from 2023 through 27 July 2026. It reconstructs that day's actual derivatives membership, calculates each member's return from the previous close at five hourly checkpoints, selects the five largest gainers and five largest losers, and accumulates candidates for the rest of the day. Once a symbol is eligible, completed five-minute bars are scanned for a fixed family of price-action setups. One-minute bars are then used to define exact signal completion, entry latency, underlying invalidation, and the option path.

Kronos does not directly authorize a trade. It produces deterministic, checkpoint-grain distribution features from causal one-minute and five-minute contexts. A separate leakage-safe probability study tests whether those features add directional information beyond non-Kronos baselines. Only after out-of-sample probabilities exist does a policy rank candidates, choose a target, and replay a capacity-limited portfolio using independently acquired fixed-strike option labels.

[CALLOUT:key]The correct final answer may be **REJECT**. A profitable point estimate is not enough. The requested outcome is an evidence-based decision, not a promise to manufacture profitability.

[TABLE:scope]

## 2. Why this phase exists

Earlier research in this repository tested breakouts, broad daily momentum, index direction rules, long-premium NIFTY rules, and a smaller Kronos screen. Those programmes generated useful negative evidence. The prior Kronos screen produced a positive point estimate across 89 out-of-sample option trades, but failed sample size, fold stability, statistical significance, and weekly confidence-bound gates. Its verdict remains REJECT.

The current phase is a new strategy version. It corrects the modeling grain from "one Kronos forecast at a stock's first daily watchlist entry" to "one causal Kronos feature row for every checkpoint-candidate decision." That distinction is fundamental. At 11:45 the model must see only data available at 11:45, not a stale 09:45 forecast and not any later setup or outcome. The strategy can therefore be evaluated exactly as it would run: rank at the checkpoint, observe a setup after eligibility, map the setup to the latest still-valid checkpoint prediction, and enter only after the signal candle is complete.

Historical testing comes before live shadow because most strategy defects are cheaper and clearer to discover offline: survivorship bias, look-ahead, moving-contract option data, missing exits, label overlap, cost sensitivity, and multiple testing. Forward shadow is needed later for bid/ask quality and queue realism, but it cannot rescue a historical rule whose expected value is not demonstrated.

## 3. Snapshot at document build time

This document is generated while the frozen, resumable research pipeline continues in the background. The snapshot is a point in time, not the final result.

[TABLE:numbers]

[CALLOUT:success]At snapshot **{captured_at}**, the frozen option acquisition cursor had finalized **{option_finalized}** of 158,760 rows: **{option_labels}** immutable option labels and **{option_diagnostics}** explicit diagnostics. The checkpoint Kronos build had completed **{kronos_batch}** of 5,190 fixed batches. Neither count is a profitability result.

## 4. How to use this handbook for interviews

Read Parts I-III if the interview is product or system-design heavy. Read Parts IV-VI for ML system design, applied statistics, and quantitative engineering. Read Part VII for failure handling and safety. Parts VIII-IX turn the project into reusable interview stories, whiteboard structures, and questions with model answers.

When presenting the project, do not begin with "I built a trading bot." Begin with the engineering claim: **I built a point-in-time, leakage-controlled decision-research pipeline that converts tens of millions of market observations into immutable, auditable candidate decisions and refuses promotion unless the complete out-of-sample option portfolio passes predeclared uncertainty and risk gates.** This framing demonstrates requirements analysis, distributed-state thinking, ML evaluation discipline, and safety engineering.

---PAGE---
# Part II - Functional strategy design

## 5. Historical universe reconstruction

The first functional requirement is to know which stocks were actually eligible for NSE F&O trading on each historical session. Applying today's F&O list to 2023 would introduce survivorship bias and would silently include instruments that were not then available. The project therefore parses official NSE derivatives archives across both legacy and UDiFF schemas, resolves symbol renames and retirements, derives or validates lot sizes and strike intervals, and emits daily membership records with provenance.

The full period contains 285 distinct historical symbols but not 285 on every day. Membership is a slowly changing dimension keyed by session and symbol. Each watchlist checkpoint joins to that historical membership before any return is ranked. This is the same system-design pattern used for temporal customer entitlements or historical product catalogs: the query must use the state effective at event time, not the latest state.

Previous closes are anchored to an official cash-market reference and cross-checked for corporate-action scale changes. The one-minute store is not trusted merely because it exists; entry and holding sessions are validated against official daily OHLC references, and incomplete or structurally inconsistent sessions receive explicit reason codes.

## 6. Ranking checkpoints and accumulated watchlists

At 09:45, 10:45, 11:45, 12:45, and 13:45 IST, each eligible stock's percentage change from the prior close is calculated using the last completed five-minute candle. At least 95% of that day's F&O universe must have a valid price. The five largest positive changes and five largest negative changes form that checkpoint's exact ranking selection.

Earlier selections remain eligible for the entire session. Later checkpoints add new candidates; they do not remove a stock merely because its rank later falls outside the top five. This reflects the user's intended functional behavior: the first 09:45 set remains under observation, while hourly scans broaden the opportunity set. The stored checkpoint ledger distinguishes three concepts:

- `in_exact_current_ten`: selected in that checkpoint's exact five-plus-five.
- `in_accumulated_pool`: selected now or at any earlier checkpoint that day.
- `new_this_checkpoint`: first appearance in the accumulated pool.

This design supports two different questions without conflating them. The exact-current set measures fresh cross-sectional extremeness. The accumulated set controls which symbols remain eligible for setups. Every candidate row has a canonical ID of session, checkpoint, and symbol, so reruns can prove one-to-one identity.

[CALLOUT:interview]This is a temporal-state problem. Explain it as an append-only event stream plus a materialized accumulated view. The exact ranking event is immutable; "eligible for the rest of the day" is derived state.

## 7. Setup detection after eligibility

A ranking extreme is not itself an entry. After eligibility, completed five-minute bars are scanned for a preregistered family of continuation and reversal structures. The detector is causal: a swing pivot with a two-bar wing cannot be used until two later bars have completed. A fast single-pass session scanner has regression tests against the slower prefix-by-prefix implementation so performance optimization cannot change information timing.

[TABLE:setups]

The event ledger records all setup events, not only attractive ones. Direction-aligned events are eligible for the primary thesis; opposite-direction examples remain diagnostics. Data eligibility is a separate Boolean derived from official entry and holding validation. This separation avoids a common ML mistake: treating "not selected" as "missing" and allowing model choice to alter the label universe.

The same symbol is subject to a frozen 60-minute accepted-entry cooldown during portfolio replay. Setup generation can record more frequent diagnostic events, but the portfolio cannot churn repeatedly into the same name merely because many five-minute patterns fire.

## 8. Directional thesis and option instrument

For the primary strategy, bullish conditions map to a long call and bearish conditions map to a long put. The option position is always bought to open. There is no naked short option route and no historical assumption that premium selling is allowed.

Two moneyness variants are preregistered for every setup:

- ATM, which selects the at-the-money contract at the reproducible selection minute.
- ITM1, implemented as one strike below ATM for a call and one strike above ATM for a put.

Both variants are planned before results. The system does not inspect future P&L and then decide which strike would have worked. It also does not continuously hold "ATM." One actual strike is frozen at entry and must be found at every later timestamp.

## 9. Entry, holding, targets, and trailing

The signal candle must finish before entry. The base historical entry occurs exactly one minute after `signal_complete_time`; a second label stresses one additional minute of latency. The one-minute entry window must exist, the underlying structure stop must not have been breached during the delay, and the fixed option strike must have a valid entry candle.

Initial option risk is 30% of entry premium. Four target paths are labeled: 1R, 2R, 3R, and 4R. The hard premium stop begins at entry minus 0.30 times entry premium. Underlying structure invalidation can also close the trade. If a stop and target are both touched inside the same one-minute candle, the stop wins because intrabar order cannot be known.

Trailing is mandatory in all target paths. For a 1R target, reaching 0.75R moves the stop to break-even and further strength trails more tightly. For larger targets, reaching 1R moves the stop to break-even and later peaks use a wider trailing distance. The simulator exits at the target, active stop, underlying structure stop, or the time exit at the close of the 15:15 minute bar. No path may span more than two validated sessions.

[CALLOUT:risk]A 30-second trade cannot be honestly reconstructed from one-minute OHLC. The implementation explicitly refuses to claim 30-second precision. Historical decisions are conservative at one-minute granularity; sub-minute execution belongs to later forward shadow data.

## 10. Probability-dependent reward-to-risk

The user's idea that low-probability trades should demand higher reward-to-risk, while high-probability trades may accept 1:1, is implemented as **validation-only adaptive target selection**, not an arbitrary formula. Probabilities for hitting 1R through 4R are forced to be monotone: P(hit 1R) must be at least P(hit 2R), and so on. Each target has a minimum probability floor and a conservative probability lower bound.

For target `T`, the policy estimates conservative expected value:

[CODE]
EV(T) =
    probability_lower(T) * T
  + (1 - probability_lower(T)) * non_hit_R_lower(T)
  - 1.5 * modeled_cost_R
[/CODE]

Only targets with positive preregistered minimum EV are eligible. The selected target maximizes conservative EV; when EVs are nearly tied, the smaller target wins. This naturally allows 1R when success probability is strong and the non-hit loss distribution is tolerable, while a lower-probability opportunity must compensate with a larger target and still pass the lower-bound test.

## 11. "At least three trades per day" without forced bad trades

The user requested at least three trades per day. The implementation preserves the business objective but refuses to create a dangerous execution quota. The portfolio replay has **no minimum-trade admission rule**. It may accept zero trades when probability, EV, rank, risk, capacity, or data gates reject every candidate.

Instead, three trades per evaluated session is a promotion gate. A policy that cannot naturally generate the requested daily breadth fails promotion. It is not repaired by forcing the third-best or negative-EV candidate into the portfolio. This distinction is crucial in interviews: product requirements can become evaluation constraints without becoming unsafe runtime behavior.

---PAGE---
# Part III - Data and system architecture

## 12. Architectural shape

The repository is a layered monolith with a research sidecar. It does not use microservices, a remote feature store, or a message bus. For a single-operator research environment this is intentional: local immutable files, explicit manifests, and deterministic scripts reduce operational complexity and make provenance easier to audit.

[CODE]
Official NSE archives + Dhan historical data
                    |
                    v
Point-in-time membership + one-minute underlying store
                    |
                    v
Hourly checkpoint ledger + accumulated watchlists
                    |
                    v
Causal five-minute setup event ledger
          |                         |
          v                         v
Checkpoint Kronos features     Frozen option plan
          |                         |
          v                         v
Nested directional OOS model   Immutable fixed-strike labels
          \                         /
           \                       /
            v                     v
             Validation-only policy
                       |
                       v
              Capacity portfolio replay
                       |
                       v
               PROMOTE or REJECT
[/CODE]

The design separates **planning**, **acquisition**, **labeling**, **modeling**, and **policy replay**. A function that plans an option request cannot place an order. A pure labeler accepts already-fetched data and has no network or credential import. The historical supervisor exposes only `rolling_option_history` through a narrow adapter. This is capability security: unsafe operations are absent rather than merely disabled by convention.

## 13. Storage model

Parquet stores large tabular ledgers and model features. CSV is used where user portability and per-security yearly compression matter. JSON stores small immutable summaries, request metadata, hashes, and frozen policies. SQLite stores the resumable contiguous acquisition cursor because transactional updates and exact uniqueness matter more than analytical scan speed.

The one-minute underlying store contains about 66.9 million rows across 277 Dhan security IDs and 178,837 security-session combinations. Each security is stored independently so a worker can load one history, process a locality-preserving block, and release it. Large monolithic reads are avoided.

Every important artifact carries:

- a canonical row key;
- source path and SHA-256 hash;
- engine or schema version;
- exact model and tokenizer revision where relevant;
- a row count and unique-key count;
- live/order endpoint declarations;
- status and explicit reason codes.

The project treats a manifest as an API contract between phases. Downstream code checks the contract rather than assuming the upstream script ran correctly.

## 14. Idempotency and resumability

Kronos features are written as atomic Parquet batches plus JSON sidecars. A completed batch is reusable only if its experiment fingerprint, candidate IDs, row count, source fingerprints, and Parquet hash all match. An interrupted run restarts from the first missing or invalid shard.

Historical option responses are immutable and content-hashed. Empty responses require repeated confirmation before they can become durable evidence. Each finalized label is stored independently and tied to its input fingerprint. The frozen supervisor maintains a SQLite table keyed by `work_index`; on restart it verifies the entire contiguous prefix and the hash of every label before advancing.

An operating-system lock permits exactly one supervisor per freeze. Request reservations are written before a batch begins. If a process dies, the reservation remains visible, making the accounting conservative rather than silently reusable.

[CALLOUT:interview]This is not globally exactly-once networking. It is **at-least-once acquisition plus idempotent, immutable finalization**, producing exactly one accepted outcome per frozen work item. That is the honest distributed-systems description.

## 15. Frozen plan and provenance

The full zero-network planner expanded 79,380 setup events into 158,760 moneyness rows. It classified 94,486 rows as requiring acquisition and 64,274 as explicit diagnostic or unavailable outcomes. Planning made zero network requests.

A freeze audit binds the exact 38.6 MB plan manifest, plan summary, source setup ledger, membership history, minute-store manifest, official validation files, code sources, environment versions, and all row-level invariants. The current freeze ID is `c481976f42fd267e740cb99a`.

Before full acquisition, three real historical smokes were required:

1. A complete CALL case with ATM and ITM1 data.
2. A complete PUT case with ATM and ITM1 data.
3. A non-empty front-expiry roll proving code 2 to code 1 stitching.

The selected smoke rows and their input fingerprints had to match the frozen full manifest exactly. A smoke generated from "similar" code or a different ledger was not accepted.

## 16. Acquisition ordering and the recent-archive tail

The original security-local plan order encountered a 27 July 2026 ABB request after only 1,326 rows. Dhan's archive correctly rejected that request because its last requested session was less than three calendar days old. Stopping there would have left more than 150,000 older and already-mature rows unprocessed.

The maturity gate was not relaxed. Instead, the supervisor was changed and re-frozen to perform a deterministic stable partition. Planned rows whose request end lies in the newest two request-end dates are moved to the tail; every other row preserves its original relative order. The change preserves all 158,760 candidate identities and defers only 224 recent rows. Older work can consume the current request budget, while recent rows remain blocked until genuinely mature.

This is a strong system-design example: distinguish **scheduling policy** from **data-validity policy**. Reordering safe work improves throughput without changing the meaning of any result.

## 17. Data-quality state machine

Every candidate ends in an explicit state. Examples include planned, diagnostic no-fetch, complete, unavailable after confirmed empty archive, authentication pause, rate-limit pause, request-configuration pause, recent-window pause, path-coverage failure, liquidity failure, or risk failure. There is no "row disappeared" state.

[TABLE:safety]

The benefit is analytical as well as operational. Coverage statistics can distinguish:

- no setup;
- setup but thesis mismatch;
- setup and thesis alignment but invalid underlying data;
- valid underlying event but unavailable option archive;
- available archive but incomplete fixed contract;
- complete path but insufficient liquidity;
- eligible label rejected by the model or portfolio.

Without those distinctions, model performance and execution coverage would be confounded.

---PAGE---
# Part IV - Kronos and ML system design

## 18. What Kronos contributes

Kronos is a financial foundation model trained to forecast candlestick sequences. In this project it is a scenario generator and challenger feature source, not an oracle. The active run uses the pinned `NeoQuasar/Kronos-mini` model and tokenizer revisions, deterministic seed 20260728, 16 independent paths, and exact causal one-minute and five-minute contexts.

Kronos has a maximum context of 512 K-lines. The original desire to provide roughly 6,000 candles is therefore constrained by model architecture. The system uses the maximum 512 raw candles per timeframe for each call and retains the full multi-year one-minute history outside the model for regime features, outcomes, validation, and reproducibility. Truncating 6,000 to 512 silently would be poor design; explicitly documenting the architectural limit and assigning older history to other layers is correct.

At each checkpoint candidate, the one-minute context ends at decision time minus one minute. The five-minute context ends at decision time minus five minutes. Forecast targets begin strictly after context. The builder validates target timestamps, source row fingerprints, and exact candidate ordering.

## 19. Why checkpoint grain matters

An early implementation produced one Kronos row per first-entry episode. That was insufficient because a symbol could enter at 09:45 and remain eligible at 13:45, while the setup and market state changed materially. Reusing the first forecast would mismatch the decision information set.

The corrected builder produces exactly one row per `checkpoint_candidate_id` over the fair period beginning 1 July 2024. The fair cutoff follows the Kronos paper's disclosed pretraining end; earlier NSE data is allowed for baselines and context but not for claiming an untouched Kronos evaluation.

The full fair evaluation contains 40,631 checkpoint-candidate rows across 512 sessions and 269 securities. The cadence audit verifies that each row has the correct one-minute and five-minute context cutoffs, reviewed checkpoint schedule, canonical key, and no future setup or option information.

## 20. Forecast features and baselines

The sampled paths are summarized into directional, return, range, and volatility features at preregistered horizons:

- one-minute forecasts: 5 and 15 minutes;
- five-minute forecasts: 3 and 12 bars, corresponding to 15 and 60 minutes.

The model evaluation includes baseline features and baseline-plus-Kronos challengers. This is important because a complex foundation model must demonstrate incremental information over rank return, time of day, volatility, volume, VWAP distance, setup family, and other causal features. A high standalone AUC is not enough if the same performance comes from a simple baseline.

[TABLE:models]

## 21. Labels and exact clocks

Directional labels are rebuilt from the one-minute underlying store at exact timestamps. The short horizon asks whether the screened direction succeeds over 15 minutes; the medium horizon asks the same over 60 minutes. The outcome threshold is set in basis points before evaluation.

Setup events are mapped to the latest checkpoint prediction whose decision time is not after signal completion. A checkpoint is valid until the earlier of the next checkpoint or 60 minutes. Exact boundary timestamps are accepted; later mappings fail closed. This prevents a 09:45 prediction from labeling a 12:30 setup.

The model never reads option P&L while learning underlying directional probability. Option labels are acquired independently and joined later. This separation helps diagnose whether failure comes from direction selection, option premium, contract coverage, costs, or portfolio capacity.

## 22. Nested chronological evaluation

Random k-fold cross-validation is invalid for overlapping financial events. The evaluator uses session-based chronological folds with an embargo. Within each outer fold:

1. fit candidate model definitions on earlier sessions;
2. fit probability calibration on a later but still pre-test block;
3. compare definitions and thresholds on validation data;
4. lock the chosen definition and reliability map;
5. score the untouched test block once;
6. append out-of-sample predictions to the global ledger.

Both logistic regression and histogram gradient boosting are registered challengers. A constant-probability fallback exists for degenerate folds, but it is recorded rather than mistaken for a trained model. Any row whose feature context failed is not imputed into eligibility.

## 23. Calibration and conservative probabilities

Raw classifier scores are not probabilities. Calibration compares predicted score bins with empirical session outcomes using only calibration data. For each bin, the policy stores both the observed rate and a lower confidence bound. Portfolio admission uses `probability_lower`, not an optimistic point estimate.

Calibration is evaluated with Brier score, calibration error, discrimination metrics, top-decile lift, and session-weighted diagnostics. A model can rank candidates well but be poorly calibrated; conversely, a calibrated constant predictor has no ranking value. Both properties are examined.

## 24. Multiple testing and research overfitting

Every model definition, label horizon, top-k, probability threshold, EV threshold, target, moneyness variant, and cost scenario belongs to a global trial inventory. The final report computes a Deflated Sharpe statistic that accounts for the number of tried configurations and non-normality. The test set is not used to choose which horizon to publish.

This responds directly to the Bailey and Lopez de Prado literature on backtest overfitting. Iterating after seeing a test result creates a new strategy version; it does not retroactively improve the evidence for the old one.

## 25. Why training quality means more than model complexity

"Very good training" in this system means:

- correct point-in-time examples;
- causal features and exact labels;
- enough sessions and class counts in each stage;
- chronological purging and embargo;
- calibration separated from fitting;
- baseline comparison;
- trial accounting;
- deterministic data and code provenance;
- performance measured on decisions and P&L, not only classification accuracy.

It does not mean increasing network depth, paths, hyperparameter search, or training epochs until a positive backtest appears. At this data scale, tabular learners are deliberately competitive with the foundation-model features.

---PAGE---
# Part V - Option data, execution labels, and costs

## 26. Dhan expired-option endpoint

The only broker capability used in this historical phase is `POST /v2/charts/rollingoption`. Current endpoint behavior is one-based: 1 means near expiry, 2 next expiry, and 3 far expiry. A legacy annexure suggested zero-based values, but a read-only probe showed that code 0 is rejected as missing and code 1 returns the near series. Client validation, request planning, expiry stitching, tests, and freeze provenance now use the endpoint-specific one-based mapping.

The access token is loaded from the local environment and is never written into manifests, logs, or the document. Historical acquisition respects a five-request-per-second envelope and a conservative daily reservation cap. Tokens expire; authentication failure pauses the supervisor rather than converting missing data into an empty history.

## 27. Why rolling ATM data is dangerous

Dhan returns relative moneyness buckets such as ATM, ATM+1, and ATM-2. These buckets change actual strike as spot moves. A naive backtest that buys "ATM" and later exits "ATM" has switched contracts. It may systematically move to a more favorable strike and manufacture performance.

The correct algorithm uses the relative bucket only at entry to select one actual strike. Every later minute searches all downloaded relative buckets for that exact strike. If adjacent buckets duplicate a strike and disagree beyond one tick, the timestamp is rejected. If they agree, the most liquid observation wins.

Stock option history exposes a narrower relative window than index history, typically ATM plus or minus three. Large moves can push the fixed strike outside that window. The current label requires 100% coverage of the required path. It does not roll to a new strike, interpolate a price, or declare success because the target happened before the missing tail.

## 28. Expiry selection and stitching

Contract metadata is chosen point in time from the historical F&O schedule. The selected expiry must survive the planned holding window. A position that crosses the front expiry boundary may need code 2 before expiry and code 1 after the front contract rolls. The non-empty INFY smoke proved this exact code-2-to-code-1 stitch with immutable response hashes.

Expired or renamed securities can legitimately return empty data. Empty IBULHSGFIN and ACC smokes were preserved as evidence, not treated as API success. A replacement executable PUT and a non-empty roll were required before full acquisition.

## 29. Liquidity, risk, and path eligibility

Before entry, the option must show minimum volume 1,000 and open interest 5,000. Maximum risk per lot is INR 10,000. Lot size, tick size, strike interval, expiry, selection age, entry delay, fixed-path coverage, underlying-path coverage, and structure stop are independently audited.

Data-quality and trading-quality gates are separate. A path may be completely labeled but still model-ineligible because liquidity or risk failed. Conversely, an illiquid outcome remains useful as a coverage diagnostic but cannot influence the promoted policy.

## 30. Cost model and stress

Long-option labels separate gross path behavior from transaction-cost scenarios. The cost model applies brokerage and date-aware NSE statutory charges to entry and exit legs, plus premium slippage. Base labels are supplemented with an adverse-tick scenario and an additional-minute latency scenario.

Portfolio replay can increase transaction-cost and slippage multipliers above one by subtracting only the incremental stress from the already-net base outcome. This avoids charging base costs twice.

## 31. Missing data is not free optionality

Dropping trades with missing exits would censor large underlying moves that push a strike outside the archive window. The system therefore requires complete fixed-path coverage for model eligibility and records every failure. Earlier option studies used a conservative maximum-loss penalty where a trade had entered but its exit was unavailable. The current fixed-path labeler is even stricter: incomplete rows do not enter model selection, and aggregate coverage itself must exceed the promotion threshold.

[CALLOUT:risk]Never infer option profitability from underlying directional accuracy. Premium paid, implied volatility, theta, spread, slippage, fixed-contract availability, and path-dependent stops can turn a correct direction into a losing option trade.

---PAGE---
# Part VI - Portfolio replay and statistical verdict

## 32. Admission ordering and capacity

Portfolio replay consumes frozen candidates and never fetches data or chooses contracts. At a shared entry timestamp candidates are prioritized by:

1. higher calibrated expected value;
2. higher calibrated probability;
3. lower selection rank;
4. lexical candidate ID as a deterministic final tie-break.

The frozen capacity defaults allow at most five simultaneous positions, one position per symbol, ten trades per day, and a 60-minute same-symbol re-entry cooldown. Risk can also be capped in rupees. A position exiting exactly at a new entry timestamp is considered closed.

Future `net_r` is read only after a candidate has been admitted using fields known at entry. Rejection reasons include probability, EV, rank, concurrent capacity, per-symbol capacity, daily count, daily risk, and cooldown. This produces an auditable counterfactual: which candidate would have traded under the locked policy and why others did not.

## 33. Policy search without test leakage

The preregistered portfolio grid includes probability thresholds 0.50 and 0.60, top-k values 2, 3, 5, and 10, moneyness variants, target choices, and cost scenarios. Target outcome distributions are estimated on an early calibration fraction with minimum rows, sessions, and class counts plus shrinkage.

Each outer test fold receives a policy selected from preceding calibration and validation data. Short 15-minute and medium 60-minute directional horizons are replayed separately; the final strategy may not choose the better horizon after opening both test outcomes.

## 34. Statistical framework

Simple average return is insufficient because trades from the same day are dependent, strategy variants were tried, and option outcomes are skewed. The framework therefore combines:

- session-weighted performance so one busy day cannot dominate;
- heteroskedasticity-and-autocorrelation robust statistics where relevant;
- session-block bootstrap confidence intervals;
- chronological fold stability;
- a global trial inventory and Deflated Sharpe confidence;
- base and adverse-tick cost stress;
- maximum drawdown;
- label coverage and data-failure attribution.

[TABLE:promotion]

Any failed gate yields REJECT. Passing historical gates would authorize only a no-order forward shadow, not live trading.

## 35. Winner and loser attribution

All ten exact checkpoint selections are tracked even when the model admits only a subset. The evaluator measures:

- model-selected candidates that underperform;
- excluded candidates that later become winners;
- which setup, checkpoint, rank side, volume, volatility, or data failure explains the miss;
- whether Kronos probability was wrong, calibration was overconfident, or option premium destroyed a correct underlying thesis;
- whether exhaustion reversals behave differently from continuation.

This answers the user's diagnostic question: if a winning stock was not selected, what failed in the selection logic; if the "best" stock underperformed, what feature or calibration assumption was wrong? These are out-of-sample attribution reports, not reasons to retroactively change a test fold.

## 36. Interpreting the eventual verdict

PROMOTE would mean the frozen policy passed every gate on the full out-of-sample fixed-strike option portfolio. It would not mean future profitability is guaranteed. REJECT would mean the evidence is insufficient or negative under the registered assumptions. A reject can identify a useful failure mode: weak direction, option premium, coverage, liquidity, costs, capacity, instability, or multiplicity.

The current verdict is **REJECT PENDING COMPLETE BACKTEST**, not PROMOTE. The historical option dataset and checkpoint Kronos features are still being built. No claim about this strategy's return should be made before evaluation and replay finish.

---PAGE---
# Part VII - Assumptions, changes, restraints, and lessons

## 37. Explicit assumptions

The implementation made the following assumptions to convert the user's strategy description into a reproducible experiment:

- The comparison price is the official previous cash close, adjusted only through auditable corporate-action scale handling.
- The checkpoint price is the close of the last completed five-minute candle.
- A 95% universe-price gate is required for a ranking to represent the cross-section.
- Top five gainers and top five losers are exact ranking events; earlier names remain eligible all day.
- The main thesis follows screened direction; opposite setup directions are diagnostics unless a separately registered reversal policy is tested.
- A signal completes at the end of its five-minute candle; historical entry cannot occur before the next one-minute open.
- Kronos may consume at most 512 K-lines per timeframe; older data belongs to baseline and regime layers.
- July 2024 onward is the fair Kronos evaluation period because earlier dates may overlap disclosed pretraining.
- ATM and ITM1 are both planned for every event; moneyness cannot be chosen after seeing P&L.
- A fixed actual strike must be maintained.
- One-minute OHLC cannot prove 30-second execution.
- Up to two sessions is a hard maximum holding period.
- The three-trades-per-day requirement is a promotion breadth gate, not an instruction to force negative-EV trades.
- Live trading is outside this phase.

## 38. Major changes made during this phase

### 38.1 From breakout-first to mover-and-structure research

Earlier breakout and broad momentum programmes failed locked gates. The current strategy starts from point-in-time cross-sectional movers and allows multiple causal setup families. Breakout is not privileged simply because it was the first idea.

### 38.2 From current membership to historical membership

The universe was rebuilt from official daily NSE F&O membership across the full period. Historical renames, retirements, lot sizes, strike intervals, holidays, and partial sessions are explicit.

### 38.3 From broker-dependent minute retrieval to durable local history

The full one-minute underlying corpus was stored locally by security and validated against official NSE daily references. This decouples repeated research from access-token expiry and broker latency.

### 38.4 From first-entry Kronos grain to checkpoint-candidate grain

The initial feature design did not match hourly decision cadence. A new builder, canonical IDs, reviewed schedule, context audit, deterministic GPU batches, and focused tests corrected the grain to 40,631 fair-period checkpoint rows.

### 38.5 From ambiguous option history to endpoint-verified expiry semantics

The rolling-option endpoint was corrected to one-based expiry codes. A failed code-0 probe, complete CALL/PUT smokes, and a non-empty expiry-roll smoke established actual behavior.

### 38.6 From same-minute entry to latency-safe labels

Option label engine v7 requires entry exactly one minute after signal completion and produces an additional-minute stress path. It also validates the underlying during the delay.

### 38.7 From overwrite-prone bulk runs to frozen, resumable acquisition

The option plan is zero-network, full-scope, hashed, and frozen. Acquisition uses immutable archives, an OS lock, request reservations, a SQLite cursor, and terminal deep verification.

### 38.8 From blocking on recent rows to maturity-aware scheduling

The first frozen run stopped at a recent ABB row. The fix did not loosen archive maturity; it stable-partitioned 224 recent rows to the tail and re-froze all code provenance.

### 38.9 Audit bugs found and fixed

The freeze audit exposed two real implementation defects before network scale-up. Pandas compared an expected variant tuple as a vector, raising a length error; the fix compares each setup tuple as one scalar. A NumPy Boolean then failed strict JSON serialization; the fix normalizes every audit result to a native Boolean. Focused regression tests cover both behaviors.

## 39. What the system prevents us from claiming

[TABLE:constraints]

The biggest restraint is epistemic, not computational. A GPU can generate more paths, but more paths do not create an edge. A larger parameter search can find a better backtest, but it also increases selection bias. Historical OHLC can approximate fills, but it cannot reveal queue position. Good research makes these limits visible.

## 40. Dirty worktree and concurrent-edit discipline

The repository contains pre-existing modified and untracked files. They are treated as user work and preserved. No destructive Git reset, checkout, or commit is performed. The active frozen acquisition binds exact source hashes, so code sources in its provenance are not edited while that freeze runs. New documentation is outside the frozen acquisition source list.

## 41. Failure stories worth telling in interviews

### Story A: moving ATM manufactured a false strategy

Problem: broker history expresses strikes relative to spot. Naively exiting the later ATM bucket changes contract. Action: separate entry strike selection from fixed-strike lookup and reject inconsistent duplicate buckets. Result: the backtest measures a tradable contract rather than a synthetic rolling series.

### Story B: correct safety gate caused throughput starvation

Problem: archive maturity correctly rejected a recent row, but security-local ordering placed it near the start of 158,760 items. Action: preserve the gate and stable-partition only the newest request-end tail. Result: 158,536 safe rows became processable immediately while 224 remained deferred.

### Story C: an audit failed before expensive acquisition

Problem: tuple comparison and NumPy Boolean serialization bugs broke freeze creation. Action: keep freeze strict, add scalar comparison and native-Boolean normalization, write regression tests, and preserve the partial failed artifact separately. Result: bad provenance could not reach network scale.

### Story D: model output was not decision-ready

Problem: Kronos path frequencies looked like probabilities but were not calibrated. Action: treat them as features, fit a separate chronological probability model, calibrate on held-out sessions, and use conservative lower bounds. Result: the policy can reject attractive but unreliable scores.

---PAGE---
# Part VIII - Google-style system design framing

## 42. Requirements decomposition

In an interview, split requirements into four groups.

### Functional requirements

- Reconstruct historical eligible instruments.
- Rank movers at exact checkpoints.
- Accumulate watchlists.
- Detect causal setups.
- Generate model features.
- Acquire fixed-strike option history.
- Estimate out-of-sample probabilities.
- Replay a constrained portfolio.
- Produce a reproducible verdict and attribution report.

### Data correctness requirements

- No look-ahead or survivorship bias.
- Exact timestamp and timezone semantics.
- Immutable source provenance.
- No silent row drops.
- Fixed actual option contract.
- Complete path coverage.

### Safety requirements

- No option order capability.
- Fail closed on stale, missing, unreviewed, unauthenticated, rate-limited, or immature data.
- No promotion after a failed gate.
- Secrets never enter artifacts.

### Non-functional requirements

- Resume after interruption.
- Stay within API daily/rate limits.
- Support tens of millions of minute rows on one workstation.
- Deterministic model reruns.
- Auditable reasons for every decision.
- Allow multi-day completion without corrupting state.

[TABLE:interview_matrix]

## 43. Capacity estimation

A strong answer quantifies scale before architecture:

- approximately 66.9 million one-minute underlying rows;
- 277 stored security histories;
- 877 fully valid ranking sessions;
- 40,631 fair-period Kronos checkpoint candidates;
- 5,190 GPU batches at eight rows per fixed batch;
- 158,760 option-plan rows;
- 94,486 rows requiring option acquisition;
- historical endpoint limited to about five calls per second and a conservative 90,000-request daily reservation cap.

At five requests per second, 90,000 requests require at least five hours before retries and processing. The process therefore must be resumable and token renewal must be expected. A distributed cluster would not bypass a broker account's request limit; local concurrency beyond the limit would only create rate-limit failures.

## 44. API and component boundaries

Good boundaries follow side effects:

- `UniverseRepository`: immutable membership and instrument metadata queries.
- `MinuteStore`: read-only causal bars by security and timestamp.
- `RankingEngine`: pure checkpoint ranking.
- `SetupEngine`: pure prefix-causal pattern detection.
- `KronosFeatureService`: deterministic batch inference with content-addressed shards.
- `OptionPlanner`: pure request and contract planning.
- `HistoricalOptionSource`: narrow external fetch interface.
- `ImmutableArchive`: idempotent request storage.
- `OptionLabeler`: pure path labeling.
- `DirectionEvaluator`: nested model and calibration.
- `PolicySelector`: validation-only threshold and target choice.
- `PortfolioReplay`: pure chronological admission and outcome accounting.
- `PromotionAdjudicator`: pure gate evaluation.

This decomposition can later become services, but keeping them modules initially reduces operational burden. Extract a service only when scaling, ownership, isolation, or deployment cadence justifies it.

## 45. Consistency and failure semantics

The system chooses strong consistency for local finalization and eventual progress for external acquisition. SQLite transactions guarantee one cursor prefix. Immutable files guarantee previously acquired content cannot silently change. Broker requests may be retried; a response is accepted only when it matches the exact request and passes schema checks.

If the system crashes after writing an archive but before recording a label, restart sees the archive and labels without another network call. If it crashes after a label file but before the SQLite commit, restart verifies the label hash and records it once. If the request was reserved but never used, the daily budget remains conservative.

## 46. Observability

Metrics should be organized by phase:

- universe sessions accepted/rejected and coverage percentage;
- setup counts by family, side, checkpoint, and reason;
- Kronos batches completed, reused, failed, elapsed seconds, GPU health;
- option requests, cache hits, empty confirmations, auth/rate pauses;
- label coverage, liquidity/risk failures, fixed-strike misses;
- model fold counts, calibration error, AUC, Brier score, lift;
- portfolio admissions, rejection reasons, capacity utilization;
- P&L, net R, drawdown, bootstrap confidence, Deflated Sharpe;
- promotion gate state.

Logs alone are not enough. Every high-level summary must point to row-level immutable evidence and hashes.

Long-running research is coordinated by three narrow, restart-safe workers rather than one opaque process. A continuation watcher waits for the frozen checkpoint-Kronos feature summary, then runs directional evaluation and the 15-minute and 60-minute portfolio replays. A daily option-history resumer acquires only frozen historical requests when the prior supervisor is inactive and a new conservative daily request budget is available. A finalizer waits for both replay artifacts, invokes the strict completion auditor, and writes the evidence-based promotion verdict. These workers do not change the registered strategy, call live-market APIs, or expose order capabilities; they only advance already frozen dependencies and record explicit state.

## 47. Security and privacy

The Dhan token is a short-lived secret loaded from `.env`. It must not appear in process output, frozen provenance, cached response metadata, source control, or documentation. The historical adapter is designed with least privilege at the code level: it exposes no order, position, live quote, or funds method.

For a multi-user production system, add a secret manager, short-lived workload identity, encrypted storage, role-based access, append-only audit logs, network egress restrictions, and separate research and execution accounts. In this single-user local environment, capability removal and secret-output discipline provide the highest-value controls.

## 48. Evolution to a larger production platform

If scale or team size grows, preserve contracts while changing deployment:

1. Put immutable raw and curated datasets in object storage with a catalog.
2. Use a workflow orchestrator for dependency and retry state.
3. Register dataset and model versions in a metadata service.
4. Move CPU transformations to partitioned distributed jobs.
5. Keep GPU inference as deterministic batch jobs with content hashes.
6. Use a queue with idempotency keys for broker historical requests.
7. Keep portfolio replay and promotion adjudication offline and pure.
8. Build a separate no-order shadow service before any execution service.

Do not begin with microservices. The broker request budget, not CPU scale, is the acquisition bottleneck. The first production investment should be data contracts and observability.

---PAGE---
# Part IX - AI/ML interview preparation

## 49. A 90-second project explanation

"I built a research-only ML and data platform to evaluate whether hourly top and bottom NSE F&O movers can be traded through long options. The hard part was not the classifier; it was reconstructing the historical information set. I built point-in-time F&O membership, validated about 66.9 million one-minute rows, created exact hourly checkpoint candidates, and generated causal price-action events. Kronos produces deterministic scenario features at every checkpoint, but a separate nested walk-forward model calibrates directional probabilities. Historical option data is relative-moneyness, so I reconstruct and hold one actual strike, enforce one-minute entry latency, and label 1R through 4R trailing paths over at most two sessions. Every plan and response is immutable and hashed, acquisition resumes from a SQLite cursor, and live/order capability is absent. The final portfolio must pass cost stress, block-bootstrap confidence, Deflated Sharpe, drawdown, coverage, and breadth gates. The system is still running, so the honest verdict is reject pending complete evidence."

## 50. A 10-minute whiteboard structure

1. State the research question and non-goal: historical evidence, not live execution.
2. Draw sources, point-in-time universe, candidate ledger, setup ledger.
3. Split into Kronos features and fixed-strike option labels.
4. Show nested fit/calibrate/validate/test blocks.
5. Join only out-of-sample predictions to option labels.
6. Replay capacity chronologically.
7. End with promotion gates and fail-closed behavior.
8. Discuss bottlenecks: GPU batches and broker request limits.
9. Discuss one failure and why the fix preserved semantics.
10. State what evidence remains missing.

## 51. Common AI system-design questions with model answers

### Q1. Why not train one end-to-end deep network on price and option P&L?

Because the data has heterogeneous missingness, limited independent sessions, moving-contract option semantics, and severe leakage risk. Separating scenario features, directional labels, option labels, and policy makes failures attributable and allows simple baselines. End-to-end complexity would make provenance and counterfactual diagnosis harder without guaranteeing more signal.

### Q2. Why use Kronos if earlier tests were weak?

It is a registered challenger because checkpoint-grain usage differs from the earlier daily or first-entry screens. It must prove incremental out-of-sample value beyond baselines. The architecture makes it removable: if baseline-plus-Kronos does not beat baseline under the global trial accounting, the final policy excludes it.

### Q3. How do you prevent data leakage?

Use point-in-time membership, completed bars, exact context cutoffs, future target timestamps strictly after context, setup-to-checkpoint validity windows, chronological session splits, purging/embargo, calibration before validation, policy selection before test, and option P&L joined only to out-of-sample predictions.

### Q4. How do you know probabilities are calibrated?

Raw model scores are evaluated on a separate calibration block. Reliability bins compare predicted and realized session outcomes and produce conservative lower confidence bounds. Brier score and calibration error complement AUC. The policy consumes the lower bound, not raw path frequency.

### Q5. What is the feature store?

There is no online feature store because this phase is offline. The equivalent is an immutable checkpoint-feature ledger keyed by canonical decision ID, with source hashes and exact timestamps. If shadow operation begins, online/offline parity would be enforced by reusing the same pure feature functions and recording the online input snapshot.

### Q6. How do you handle concept drift?

This historical phase measures fold-by-fold stability across time and regimes. A later shadow system would monitor feature distribution PSI, calibration drift, acceptance rate, realized expectancy, and data coverage. Drift would halt or require retraining; it would not silently relax thresholds.

### Q7. Why not random cross-validation?

Adjacent financial labels overlap in time and share market shocks. Random folds leak both outcomes and regimes. Session-based chronological folds with purge and embargo better approximate deployment and preserve dependency for uncertainty estimates.

### Q8. What is your baseline?

Causal rank, setup, time, volume, volatility, VWAP, and price-structure features without Kronos. A constant-probability model is also a calibration baseline. Kronos must add value over these, not merely beat chance.

### Q9. How do you evaluate rare high-return events?

Use the full return distribution, target-specific hit probabilities, conservative non-hit outcomes, session-block bootstrap, drawdown, cost stress, and minimum sample/session gates. Accuracy alone would undervalue magnitude and ignore option premium.

### Q10. How do you avoid overfitting the policy?

Pre-register the grid, use chronological calibration and validation, open each test fold once, count every tried variant in a global inventory, compute Deflated Sharpe, and require consistency across folds and block-bootstrap confidence.

### Q11. How is reproducibility enforced for a stochastic model?

Pin repository, model and tokenizer revisions; use deterministic global and row-level seeds; record framework versions; preserve each sampled-path summary; hash every batch; and refuse cache reuse when candidate order or experiment fingerprint differs.

### Q12. Why 16 paths?

It is a compute-quality trade-off registered before the full run. More paths reduce Monte Carlo noise but increase GPU time linearly and do not fix model bias. Reproducibility tests and calibration matter more than maximizing path count.

### Q13. What happens when data is missing?

The row receives a deterministic failure reason and remains in coverage statistics. Required model features are not imputed across a failed context. Entered option outcomes are not dropped because future data is inconvenient. Authentication, rate, and maturity issues pause acquisition.

### Q14. How would you serve this model online?

First build a no-order shadow decision service. At each checkpoint it would snapshot membership and completed candles, compute canonical features, call a pinned local inference worker, apply a frozen calibrated model and policy, and persist the decision plus executable quote observations. Serving and research would share feature code and schema fingerprints.

### Q15. What latency is required?

This strategy makes hourly checkpoint decisions and scans completed five-minute setups. Millisecond latency is unnecessary. Correctness within the next one-minute entry window is more important. GPU inference should be precomputed or batched at checkpoints; order execution is outside the current system.

### Q16. What is the most important SLO?

For research, 100% decision provenance and zero silent row loss are more important than wall-clock latency. For a later shadow system, checkpoint completion before the next entry minute, data freshness, and durable decision recording would be primary SLOs.

### Q17. Why a layered monolith?

The workload is operated by one user on one machine, and the external API is the bottleneck. A layered monolith minimizes deployment and consistency complexity while pure module boundaries preserve future extraction options. Microservices would add failure modes without improving the request cap.

### Q18. Where would distributed processing help?

CPU normalization and independent GPU inference shards can scale horizontally, and object storage can centralize immutable artifacts. Historical broker acquisition cannot exceed account-level limits, so more workers should coordinate through one request budget rather than fan out.

### Q19. How do you make API calls idempotent?

Canonicalize the complete request into an ID, store the raw response immutably with metadata and hash, verify on reuse, and make downstream finalization keyed by frozen work index and input fingerprint. Retrying then reuses evidence rather than duplicating state.

### Q20. Why use SQLite?

The cursor needs transactions, uniqueness, durability, and local simplicity. The analytical ledgers remain Parquet. A server database would be justified for multi-worker coordination across machines, not for one locked supervisor.

### Q21. What would trigger a rollback?

Provenance mismatch, unexpected schema, calibration degradation, option coverage below gate, drawdown breach, negative rolling expectancy, stale data, broker reconciliation failure, or any use of an unreviewed calendar. In research, rollback means reject the artifact and rerun from the last immutable boundary.

### Q22. How do you measure model value separately from trading value?

Directional AUC, Brier score, calibration, and lift measure prediction. Fixed-strike net R, P&L, drawdown, and stress measure trading. Baseline-versus-Kronos comparison attributes model increment. Coverage and rejection reports explain execution feasibility.

### Q23. What is the biggest unresolved risk?

Historical one-minute candles lack bid/ask spread, queue position, and sub-minute ordering. Even a historical pass would require long no-order shadow observation before paper or live consideration.

### Q24. How would you explain a negative result to stakeholders?

Show which gate failed, confidence intervals, coverage, costs, and counterfactual attribution. A negative result prevents capital loss and narrows future hypotheses. Do not present the best point estimate without its uncertainty and trial count.

### Q25. What would you improve next?

Finish the frozen run first. If rejected, inspect preregistered attribution rather than retuning the same test. If promoted, build no-order shadow with executable bid/ask capture, online/offline feature parity, drift monitoring, and decision SLOs. Live order reconciliation remains a separate project.

## 52. Behavioral interview stories

### Ownership

Use the expiry-code incident. You found conflicting documentation, ran a read-only probe, preserved the failed code-0 evidence, corrected endpoint semantics across planning, stitching, and tests, and required non-empty CALL/PUT/roll smokes before scale-up.

### Debugging

Use the freeze failures. Explain how strict provenance surfaced tuple-vector semantics and JSON type incompatibility before expensive work. Emphasize small focused tests and preserving the failed partial artifact rather than deleting evidence.

### Trade-off

Use the layered monolith decision. Explain why reproducibility, one-operator simplicity, local data gravity, and broker rate limits outweighed microservice fashion, while pure boundaries keep future extraction possible.

### Disagreement with a requirement

Use the three-trades-per-day rule. You preserved it as a promotion breadth requirement but refused to force runtime trades when all candidates had negative conservative EV. This demonstrates respectful challenge grounded in risk.

### Learning from failure

Use the prior 89-trade positive point estimate that remained REJECT. Explain why sample, fold stability, HAC statistic, and weekly lower bound mattered more than headline profit.

## 53. Questions to ask the interviewer

- How does your team define point-in-time correctness for training datasets?
- What are the boundaries between model evaluation and product policy selection?
- How are calibration and uncertainty monitored after deployment?
- Which failures are designed to fail closed?
- How does the organization count experiments and prevent silent test-set reuse?
- What is the contract between offline and online feature computation?
- How are model and data provenance represented across retraining?
- Which bottleneck is genuinely scale-bound versus externally rate-limited?
- What evidence is required to promote a model from shadow to customer impact?

---PAGE---
# Part X - Reference material

## 54. Research framework

The local research corpus includes the Kronos paper, APAC intraday momentum evidence, AQR's "Being Right Is Not Enough" options work, Garleanu and Pedersen on dynamic trading with costs, and Bailey/Lopez de Prado work on Deflated Sharpe and backtest overfitting. These papers motivate hypotheses and controls; they are not evidence that this NSE strategy is profitable.

The non-negotiable evidence order is:

[CODE]
data audit
  -> causal candidates
  -> baseline and Kronos out-of-sample probabilities
  -> fixed-strike option labels
  -> validation-only policy choice
  -> untouched test portfolio replay
  -> cost, uncertainty, drawdown, and multiplicity stress
  -> PROMOTE or REJECT
[/CODE]

## 55. File and module map

The most important implementation surfaces are:

- `experiments/build_true_mover_watchlists.py`: point-in-time rankings and accumulated watchlists.
- `experiments/build_kronos_first_setups.py`: causal setup event ledger.
- `experiments/build_mover_checkpoint_kronos_features.py`: corrected checkpoint-grain GPU features.
- `experiments/audit_mover_kronos_contexts.py`: cadence and information-set audit.
- `kronos_dhan/ml/mover_direction_model.py`: nested directional probability evaluation and reliability lower bounds.
- `experiments/evaluate_mover_direction.py`: full trial inventory and out-of-sample artifacts.
- `kronos_dhan/historical_option_dataset.py`: contract planning, immutable acquisition, fixed-strike data quality.
- `kronos_dhan/option_counterfactual.py`: pure selection-neutral long-option labels.
- `experiments/freeze_mover_option_plan.py`: full-scope provenance freeze.
- `experiments/supervise_frozen_mover_option_history.py`: locked resumable acquisition.
- `kronos_dhan/portfolio_replay.py`: pure capacity-aware chronological replay.
- `experiments/historical_mover_portfolio_replay.py`: target calibration, policy selection, statistics, and promotion gates.

## 56. Final glossary

[TABLE:glossary]

## 57. Final interview checklist

- Can I explain the product requirement without discussing code?
- Can I draw the information boundary at every timestamp?
- Can I distinguish event generation, prediction, calibration, policy, and execution labels?
- Can I explain why rolling ATM is not a tradable contract?
- Can I estimate throughput and identify the actual bottleneck?
- Can I describe idempotency and crash recovery precisely?
- Can I explain why random CV leaks?
- Can I explain calibration versus discrimination?
- Can I state the promotion gates without moving them?
- Can I discuss one technical failure and one methodological failure?
- Can I say "the result is not finished" without overselling?
- Can I explain why no live/order capability is a feature, not a missing demo?

[CALLOUT:key]The strongest interview signal is not that this system predicts markets. It is that the design makes it difficult to fool itself: point-in-time data, immutable evidence, causal timing, conservative contract reconstruction, chronological evaluation, explicit uncertainty, capability restriction, and an honest willingness to return REJECT.

## 58. Sources retained in the workspace

Primary local references include `docs/TECHNICAL_ANALYSIS.md`, `docs/FUNCTIONAL_ANALYSIS.md`, `docs/OPTION_MOVER_EXACT_RESULTS_20260728.md`, `docs/OPTION_MOVER_LIVE_READINESS.md`, `ML_DESIGN.md`, `STRATEGY_RESEARCH.md`, and `research_papers/README.md`. Downloaded paper files and SHA-256 hashes are recorded under `research_papers/`.

This handbook describes software research, not financial advice. Historical results do not guarantee future returns. No live option order path was used or enabled during its creation.
"""


def add_table(doc: Document, key: str) -> None:
    headers, rows, widths = TABLES[key]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_table_geometry(table, widths)
    set_repeat_table_header(table.rows[0])
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        set_cell_shading(cell, LIGHT_BLUE)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(header)
        set_font(run, size=9.5, color=NAVY, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cell = cells[index]
            if len(table.rows) % 2 == 1:
                set_cell_shading(cell, "FAFBFC")
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            add_inline_runs(p, value, size=9.2, color=INK)
    set_table_geometry(table, widths)
    after = doc.add_paragraph()
    after.paragraph_format.space_after = Pt(2)


def add_cover(doc: Document, snapshot: dict[str, object]) -> None:
    for _ in range(5):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(16)
    kicker = doc.add_paragraph()
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = kicker.add_run("SYSTEM DESIGN + AI/ML INTERVIEW HANDBOOK")
    set_font(r, size=10.5, color=GOLD, bold=True)
    kicker.paragraph_format.space_after = Pt(18)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(10)
    r = title.add_run("NSE F&O Top-Mover\nKronos Research Platform")
    set_font(r, size=29, color=NAVY, bold=True)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(24)
    r = subtitle.add_run(
        "Functional strategy, technical architecture, ML evaluation,\n"
        "fixed-strike option research, safety, and interview preparation"
    )
    set_font(r, size=14, color=DARK_BLUE)

    rule = doc.add_paragraph()
    rule.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = rule.add_run("HISTORICAL RESEARCH ONLY  |  LIVE AND ORDER ENDPOINTS DISABLED")
    set_font(r, size=9.5, color=RISK, bold=True)
    rule.paragraph_format.space_after = Pt(70)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.paragraph_format.space_after = Pt(4)
    r = meta.add_run("Prepared from the active workspace and frozen artifacts")
    set_font(r, size=10.5, color=MUTED, italic=True)
    meta2 = doc.add_paragraph()
    meta2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = meta2.add_run(f"Snapshot: {snapshot['captured_at']}")
    set_font(r, size=10, color=MUTED)
    doc.add_page_break()


def add_contents(doc: Document) -> None:
    h = doc.add_heading("How this handbook is organized", level=1)
    h.paragraph_format.space_before = Pt(0)
    entries = [
        ("Part I", "Executive orientation and current status"),
        ("Part II", "Functional mover and option-buying strategy"),
        ("Part III", "Data architecture, provenance, and resumability"),
        ("Part IV", "Kronos and leakage-safe ML system design"),
        ("Part V", "Fixed-strike option data, labels, and costs"),
        ("Part VI", "Portfolio replay and statistical promotion gates"),
        ("Part VII", "Assumptions, changes, constraints, and failure lessons"),
        ("Part VIII", "Google-style system design framing"),
        ("Part IX", "AI/ML interview questions and behavioral stories"),
        ("Part X", "Research framework, file map, glossary, and checklist"),
    ]
    for part, description in entries:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        r = p.add_run(part + "  ")
        set_font(r, size=11, color=BLUE, bold=True)
        r = p.add_run(description)
        set_font(r, size=11, color=INK)
    add_callout(
        doc,
        "Recommended interview sequence: memorize the 90-second explanation, "
        "practice the 10-minute whiteboard, then use the detailed parts to "
        "answer follow-up questions.",
        "interview",
    )
    doc.add_page_break()


def parse_content(
    doc: Document,
    content: str,
    *,
    bullet_num_id: int,
    decimal_num_id: int,
    decimal_abstract_id: int,
) -> None:
    lines = content.strip().splitlines()
    index = 0
    code_lines: list[str] | None = None
    while index < len(lines):
        raw = lines[index]
        line = raw.rstrip()
        stripped = line.strip()
        if code_lines is not None:
            if stripped == "[/CODE]":
                add_code_block(doc, "\n".join(code_lines))
                code_lines = None
            else:
                code_lines.append(line)
            index += 1
            continue
        if stripped == "[CODE]":
            code_lines = []
        elif stripped == "---PAGE---":
            doc.add_page_break()
        elif stripped.startswith("[TABLE:") and stripped.endswith("]"):
            add_table(doc, stripped[7:-1])
        elif stripped.startswith("[CALLOUT:") and "]" in stripped:
            close = stripped.index("]")
            kind = stripped[9:close]
            add_callout(doc, stripped[close + 1 :].strip(), kind)
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:], level=3)
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:], level=2)
        elif stripped.startswith("# "):
            doc.add_heading(stripped[2:], level=1)
        elif stripped.startswith("- "):
            p = doc.add_paragraph()
            apply_numbering(p, bullet_num_id)
            add_inline_runs(p, stripped[2:])
        elif re.match(r"^\d+\.\s", stripped):
            if stripped.startswith("1. "):
                decimal_num_id = add_numbering_instance(doc, decimal_abstract_id)
            p = doc.add_paragraph()
            apply_numbering(p, decimal_num_id)
            add_inline_runs(p, re.sub(r"^\d+\.\s+", "", stripped))
        elif stripped:
            p = doc.add_paragraph()
            add_inline_runs(p, stripped)
        index += 1


def build() -> Path:
    snapshot = current_snapshot()
    rendered_content = CONTENT.format(**snapshot)
    doc = Document()
    configure_styles(doc)
    bullet_id, decimal_id, decimal_abstract_id = add_custom_numbering(doc)
    add_cover(doc, snapshot)
    add_contents(doc)
    parse_content(
        doc,
        rendered_content,
        bullet_num_id=bullet_id,
        decimal_num_id=decimal_id,
        decimal_abstract_id=decimal_abstract_id,
    )

    core = doc.core_properties
    core.title = "NSE F&O Top-Mover Kronos Research Platform"
    core.subject = "System design and AI/ML interview handbook"
    core.author = "Kronos-Dhan Research Project"
    core.keywords = (
        "NSE, F&O, options, Kronos, system design, ML, backtesting, "
        "point-in-time data, fixed strike"
    )
    core.comments = "Generated from the active historical-research workspace."
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
