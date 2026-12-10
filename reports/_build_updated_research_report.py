from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUT = r"C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\reports\updated_research_questions_results_outcomes.docx"
DOC_DATE = "10 December 2026"
NAVY = "25445B"
PALE = "EAF0F4"
ALT = "F4F7F9"
GRID = "D5DDE3"
GRAY = "59656D"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=75, start=80, bottom=75, end=80):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn("w:" + m))
        if node is None:
            node = OxmlElement("w:" + m)
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "5")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), GRID)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def keep_row_together(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def format_run(run, size=10.5, bold=False, color="111111", italic=False):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)
    return run


def set_cell(cell, text, *, bold=False, color="111111", size=8.4, align=WD_ALIGN_PARAGRAPH.LEFT):
    cell.text = ""
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    set_cell_margins(cell)
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    format_run(p.add_run(str(text)), size=size, bold=bold, color=color)


def make_table(doc, headers, rows, widths, *, font_size=8.4, numeric_cols=()):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.style = "Table Grid"
    for j, (head, width) in enumerate(zip(headers, widths)):
        cell = table.rows[0].cells[j]
        cell.width = Inches(width)
        set_cell(cell, head, bold=True, color="FFFFFF", size=font_size, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_cell_shading(cell, NAVY)
    set_repeat_table_header(table.rows[0])
    keep_row_together(table.rows[0])
    for idx, values in enumerate(rows):
        cells = table.add_row().cells
        for j, (cell, val, width) in enumerate(zip(cells, values, widths)):
            cell.width = Inches(width)
            align = WD_ALIGN_PARAGRAPH.RIGHT if j in numeric_cols else WD_ALIGN_PARAGRAPH.LEFT
            set_cell(cell, val, size=font_size, align=align)
            if idx % 2 == 1:
                set_cell_shading(cell, ALT)
        keep_row_together(table.rows[-1])
    set_table_borders(table)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def add_body(doc, text, *, after=6, before=0, italic=False):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.1
    format_run(p.add_run(text), size=11, italic=italic)
    return p


def add_labeled(doc, label, text, *, after=5):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.1
    format_run(p.add_run(label), size=11, bold=True)
    format_run(p.add_run(text), size=11)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.page_break_before = False
    p.add_run(text)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.08
    format_run(p.add_run(text), size=10.5)
    return p


doc = Document()
sec = doc.sections[0]
sec.page_width = Inches(8.5)
sec.page_height = Inches(11)
sec.top_margin = Inches(0.78)
sec.bottom_margin = Inches(0.78)
sec.left_margin = Inches(1)
sec.right_margin = Inches(1)
sec.header_distance = Inches(0.35)
sec.footer_distance = Inches(0.35)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Times New Roman"
normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
normal.font.size = Pt(11)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.1
for style_name, size in (("Title", 19), ("Heading 1", 15), ("Heading 2", 12.5)):
    st = styles[style_name]
    st.font.name = "Times New Roman"
    st._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.font.size = Pt(size)
    st.font.bold = style_name != "Title"
    st.font.color.rgb = RGBColor.from_string("111111")
    st.paragraph_format.space_before = Pt(12 if style_name == "Heading 1" else 8)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True
title_style = styles["Title"]
title_style.font.bold = True
title_style.paragraph_format.space_before = Pt(0)
title_style.paragraph_format.space_after = Pt(3)
for border in title_style.element.xpath("./w:pPr/w:pBdr/w:bottom"):
    border.set(qn("w:val"), "nil")

header = sec.header.paragraphs[0]
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
header.paragraph_format.space_after = Pt(0)
format_run(header.add_run("ZUCO 2.0 EEG STUDY"), size=8, bold=True, color=GRAY)

footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.LEFT
footer.paragraph_format.space_after = Pt(0)
footer.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
format_run(footer.add_run("Research questions and experimental outcomes\tPage "), size=8, color=GRAY)
fld = OxmlElement("w:fldSimple")
fld.set(qn("w:instr"), "PAGE")
footer._p.append(fld)

p = doc.add_paragraph(style="Title")
p.paragraph_format.keep_with_next = True
format_run(p.add_run("Updated Research Questions and Results"), size=19, bold=True)
p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(3)
p.paragraph_format.keep_with_next = True
format_run(p.add_run("Word-level EEG semantic retrieval with normalized-frequency representations"), size=12, color=GRAY)
p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(12)
format_run(p.add_run(f"Research report, {DOC_DATE}"), size=9.5, color=GRAY)

add_heading(doc, "Executive summary", 1)
add_body(doc, "The completed experiments do not support H1, H2, or H3 under the revised study scope. Across the four individual normalized-frequency regions, fixed concatenation, adaptive fusion, and subject-adversarial fusion, no model demonstrated reliable word-level decoding above the majority-word baseline on the fixed held-out-participant test set. Most models predicted “the” on every test trial.")
add_body(doc, "The scope was narrowed because the EEG file does not document an effective sampling rate or epoch timing. The tested regions are equal intervals of the normalized DFT axis; they cannot be identified as theta, alpha, beta, or gamma. The results answer the revised questions for two unseen participants and one fixed split, but they do not establish a population-level effect or generalization to unseen sentences.")

add_heading(doc, "1. Updated research question", 1)
add_labeled(doc, "Primary question. ", "On the established subject-disjoint split, do individual or joint normalized-frequency-region representations, adaptive fusion, or adversarial suppression of training-subject identity improve 629-word semantic retrieval over a broadband EEG Transformer for the two held-out participants, YSL and YTL?")
add_body(doc, "The earlier plan referred to physiological EEG bands and a 2,407-word setup. Those claims were revised to match the available signal metadata and the training-only vocabulary used in the experiments: 629 candidate words. The earlier approximately 40.34% result is excluded because its data split and possible subject leakage have not been verified against this protocol.")

add_heading(doc, "Supporting research questions and hypotheses", 2)
add_labeled(doc, "RQ1. ", "How do the four equal normalized-frequency regions perform individually and jointly for word retrieval?")
add_labeled(doc, "H1. ", "At least one individual-region or joint-region model improves top-1 and top-5 over both E1 and the majority baseline, without collapsing to one predicted word.")
add_labeled(doc, "RQ2. ", "Does E3’s trial-wise adaptive gate improve retrieval over E2’s concatenation followed by learned linear fusion?")
add_labeled(doc, "H2. ", "E3 improves retrieval while retaining non-collapsed predictions.")
add_labeled(doc, "RQ3. ", "Does a subject-adversarial objective improve unseen-participant decoding over adaptive fusion alone?")
add_labeled(doc, "H3. ", "E5 improves top-1 over E3 and over the participant-specific majority rate for both YSL and YTL.", after=8)

add_heading(doc, "2. Scope and evaluation design", 1)
add_body(doc, "The dataset contains 79,509 word-locked EEG epochs, 105 channels, 250 samples per epoch, and 18 participants. The vocabulary was constructed using training participants only and contains 629 word classes with available frozen 300-dimensional fastText prototypes. In-vocabulary counts are 38,217 training, 6,217 validation, and 7,548 test trials.")
add_body(doc, "Each participant remains entirely within one partition. The last four participants in the established alphabetical ordering were held out as follows:")
make_table(doc, ["Partition", "Participants", "In-vocabulary trials", "Role"], [
    ("Training", "14 participants", "38,217", "Fit model parameters and vocabulary rules"),
    ("Validation", "YRP and YSD", "6,217", "Select checkpoints by validation MRR"),
    ("Test", "YSL and YTL", "7,548", "Final evaluation on unseen participants"),
], [1.05, 1.2, 1.25, 2.8], font_size=9.2, numeric_cols=(2,))
add_body(doc, "The test set contains sentences that also occur in training. This is a test of participant transfer on overlapping sentence material, not unseen-sentence generalization. The two held-out participants are too few to estimate a population effect.")
add_labeled(doc, "Frequency scope. ", "The file does not document sampling rate, timestamps, epoch duration, or filtering provenance. R0–R3 therefore refer only to equal normalized DFT intervals in cycles per sample. No canonical physiological band labels or claims about neural oscillations are warranted.")
add_labeled(doc, "Evaluation. ", "Top-1 and top-5 accuracy and mean reciprocal rank (MRR) summarize ranking of the 629 word prototypes. Macro-F1 and balanced accuracy expose class imbalance. A majority baseline always ranks the most frequent training word, “the,” first; its top-5 list is the five most frequent training words.")

add_heading(doc, "3. Experiments compared", 1)
make_table(doc, ["Run", "Representation and comparison"], [
    ("E1", "Broadband EEG Transformer; validation-MRR-selected checkpoint used as the matched baseline."),
    ("E2 fixed", "Four normalized regions concatenated and fused by a learned linear layer."),
    ("R0–R3", "Four independent single-region models, one per normalized DFT interval; matched 20-epoch schedules."),
    ("E3", "Adaptive trial-wise softmax gate over the four normalized-region representations."),
    ("E5", "E3 adaptive model with a gradient-reversal subject classifier trained on the 14 training participants."),
], [1.25, 5.05], font_size=9.2)
add_body(doc, "The new R0–R3 and E5 runs used seed 42 and 20 epochs. Checkpoints were selected using validation MRR; test scores were computed after selection. E5’s subject classifier saw only training-participant labels. The project artifacts label the fixed concatenation run E2 and adaptive fusion E3; this report follows those current artifact names.")

add_heading(doc, "4. Test results", 1)
add_body(doc, "All rows below use the same 7,548 test trials and the same 629-word candidate set. The E1 row is the validation-MRR-selected checkpoint for a selection-matched comparison. The historical cosine-gap-selected E1 reference scored 5.114% top-1 and 15.700% top-5; it is not the primary matched baseline.")
metric_rows = [
    ("Majority", "5.790", "18.455", "0.1057", "0.000174", "0.001590", "1 top-1 word; 100% “the”"),
    ("E1 broadband", "5.776", "18.177", "0.1220", "0.000450", "0.002245", "11 words; 90.05% “the”"),
    ("E2 fixed concat", "5.790", "18.230", "0.1229", "0.000174", "0.001590", "1 word; 100% “the”"),
    ("R0 individual", "5.790", "18.151", "0.12290", "0.000174", "0.001590", "1 word; 100% “the”"),
    ("R1 individual", "5.790", "18.270", "0.12292", "0.000174", "0.001590", "1 word; 100% “the”"),
    ("R2 individual", "5.763", "18.111", "0.12255", "0.000207", "0.001592", "4 words; 96.91% “the”"),
    ("R3 individual", "5.790", "18.309", "0.12332", "0.000216", "0.001600", "5 words; 98.73% “the”"),
    ("E3 adaptive", "5.790", "18.256", "0.12304", "0.000174", "0.001590", "1 word; 100% “the”"),
    ("E5 adversarial", "5.790", "18.230", "0.12296", "0.000174", "0.001590", "1 word; 100% “the”"),
]
make_table(doc, ["Model", "Top-1\n(%)", "Top-5\n(%)", "MRR", "Macro-F1", "Balanced\naccuracy", "Prediction profile"], metric_rows,
           [1.22, .55, .55, .58, .74, .86, 1.80], font_size=7.7, numeric_cols=(1, 2, 3, 4, 5))
add_body(doc, "The majority baseline is 5.790% top-1 and 18.455% top-5. Every trained model’s top-5 is lower. R0, R1, R3, E2, E3, and E5 tie the majority top-1 rate; R2 is slightly lower. The tiny MRR differences do not establish trial-specific decoding when the model predicts one word or uses a nearly collapsed representation.")

add_heading(doc, "Participant-level comparison", 2)
make_table(doc, ["Test participant", "Trials", "Majority top-1", "E3 top-1", "E5 top-1", "Prediction pattern"], [
    ("YSL", "3,876", "5.341%", "5.341%", "5.341%", "E3 and E5 predict “the” on every trial"),
    ("YTL", "3,672", "6.264%", "6.264%", "6.264%", "E3 and E5 predict “the” on every trial"),
], [1.05, .7, 1.0, .8, .8, 1.95], font_size=8.5, numeric_cols=(1, 2, 3, 4))
add_body(doc, "The four isolated-region models also show no participant-level gain over each participant’s own “the” rate: R0 and R1 tie both rates; R2 is below YSL and ties YTL; R3 ties both. These are descriptive results for two people.")

add_heading(doc, "5. Research question and hypothesis outcomes", 1)
make_table(doc, ["Question and hypothesis", "Decision", "Evidence and interpretation"], [
    ("RQ1 / H1", "Not supported", "No individual or joint model beats the majority baseline on both top-1 and top-5 while avoiding collapse. Every region’s top-5 is below 18.455%; most runs predict only “the.”"),
    ("RQ2 / H2", "Not supported", "E3 vs E2: top-1 is unchanged at 5.790%; top-5 rises only 0.027 percentage points and remains below majority; MRR rises by about 0.00008. Both predict only “the.”"),
    ("RQ3 / H3", "Not supported", "E5 ties E3 on top-1, falls 0.027 percentage points on top-5, and has slightly lower MRR. E5 matches the majority top-1 for each participant and predicts only “the.”"),
], [1.1, 1.15, 4.15], font_size=8.4)
add_body(doc, "The subject-adversarial training head reached 7.6% training accuracy at epoch 1 and 13.0% at epoch 20, compared with 7.1% chance for 14 classes. These are training diagnostics. No independent subject-identity probe was run, so the experiment does not establish that subject information was removed.")

add_heading(doc, "6. Interpretation and limitations", 1)
add_body(doc, "Within this fixed evaluation, the tested individual-region, concatenation, adaptive-gate, and subject-adversarial models did not demonstrate better word-level semantic retrieval than a simple majority-word baseline. The principal issue is prediction collapse: several models emit the same answer for every trial, and the remaining single-region models emit only a handful of words dominated by “the.”")
add_bullet(doc, "Frequency claims are limited to normalized DFT regions because sampling rate and epoch timing are undocumented.")
add_bullet(doc, "The test covers two unseen participants, one fixed split, and one training seed; there is no population-level estimate or inferential test.")
add_bullet(doc, "Sentence IDs overlap between training and test, so the evaluation does not measure transfer to unseen sentences.")
add_bullet(doc, "E5 has no independent held-out subject-identity probe; adversary training accuracy alone cannot demonstrate invariance.")
add_bullet(doc, "The earlier approximately 40.34% result remains outside the comparison until its split and leakage risks are verified under this protocol.")

add_heading(doc, "Conclusion", 1)
add_body(doc, "The revised research questions are answered for the experiments and split that were completed, and all three directional hypotheses are not supported. The evidence does not show that normalized-frequency decomposition, adaptive fusion, or the tested subject-adversarial objective improves word decoding over the majority baseline. It also cannot identify contributions from physiological frequency bands or support broad claims about unseen participants.")

add_heading(doc, "Project records", 2)
add_body(doc, "Detailed methods and numerical outputs are retained with the thesis project. Main records: reports/methodology_and_results.md; reports/E2_individual_normalized_regions/E2_individual_results.md; reports/E2_fixed_normalized_frequency/e2_results.md; reports/E3_adaptive_normalized_frequency/E3_results.md; reports/E5_subject_invariant_adaptive/E5_results.md; experiments/E2_individual_normalized_regions/results/region_test_metrics.json; experiments/E5_subject_invariant_adaptive/results/test_metrics.json.", after=0)

doc.core_properties.title = "Updated Research Questions, Hypotheses, Results, and Outcomes"
doc.core_properties.subject = "ZuCo 2.0 word-level EEG semantic retrieval experiments"
doc.core_properties.author = "Research report"
doc.core_properties.keywords = "EEG, ZuCo 2.0, semantic retrieval, subject generalization, normalized frequency"
doc.save(OUT)
print(OUT)
