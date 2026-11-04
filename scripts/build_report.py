import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "results/metrics.json").read_text())
pdf = canvas.Canvas(str(ROOT / "deliverables/Report.pdf"), pagesize=letter, pageCompression=1)
pdf.setTitle("Mixed wafer defects and selective review")
pdf.setAuthor("Fahd Aly")
pdf.setSubject("ECE 8803-AI4 semiconductor inspection semester project")
ink, teal, muted = "#172E3A", "#147969", "#455D68"
W,H = letter
L,U = 47,518


def paragraph(s,y,size=11,lead=16,w=U,x=L,bold=False,color=ink):
    style = ParagraphStyle("body",fontName="Helvetica-Bold" if bold else "Helvetica",
        fontSize=size,leading=lead,textColor=colors.HexColor(color),spaceAfter=0)
    p=Paragraph(s,style)
    _,height=p.wrap(w,1000)
    if y+height>744:
        raise ValueError(f"Page overflow at {y} for {s[:50]}")
    p.drawOn(pdf,x,H-y-height)
    return y+height+10


def page(title,n):
    pdf.setFillColor(colors.HexColor(teal))
    pdf.setFont("Helvetica-Bold",10)
    pdf.drawString(L,H-37,"ECE 8803-AI4   /   AI FOR SEMICONDUCTORS")
    pdf.setStrokeColor(colors.HexColor("#C8D6D6"))
    pdf.line(L,H-48,W-L,H-48)
    pdf.line(L,43,W-L,43)
    pdf.setFillColor(colors.HexColor(muted))
    pdf.setFont("Helvetica",9)
    pdf.drawString(L,28,"Fahd Aly   |   Mixed wafer defects and selective review")
    pdf.drawRightString(W-L,28,f"{n} / 5")
    return paragraph(title,65,25,30,bold=True)


def table(head,rows,y,widths):
    row_h=24
    pdf.setFillColor(colors.HexColor(ink))
    pdf.rect(L,H-y-row_h,sum(widths),row_h,fill=1,stroke=0)
    for i,row in enumerate([head]+rows):
        if i>0 and i%2==1:
            pdf.setFillColor(colors.HexColor("#EDF4F3"))
            pdf.rect(L,H-y-row_h*(i+1),sum(widths),row_h,fill=1,stroke=0)
        x=L
        for j,(value,w) in enumerate(zip(row,widths)):
            pdf.setFont("Helvetica-Bold" if i==0 else "Helvetica",9.5)
            pdf.setFillColor(colors.white if i==0 else colors.HexColor(ink))
            if j==0: pdf.drawString(x+6,H-y-row_h*i-16,str(value))
            else: pdf.drawRightString(x+w-6,H-y-row_h*i-16,str(value))
            x+=w
    return y+row_h*(len(rows)+1)+16


def figure(name,y,width=U):
    path=ROOT/"results"/name
    reader=ImageReader(str(path))
    orig_w,orig_h=reader.getSize()
    height=orig_h/orig_w*width
    if y+height>744: raise ValueError("Figure exceeds page")
    pdf.drawImage(reader,L+(U-width)/2,H-y-height,width=width,height=height)
    return y+height+8


y=page("Mixed wafer defects and selective review",1)
y=paragraph("Fahd Aly  ·  Semester project",y,12,16,color=muted)
y=paragraph("An engineer has a completed electrical die map and a limited review queue. Which maps deserve a closer look? This study predicts eight defect labels per map and evaluates two ways to rank uncertain predictions. A successful prediction must recover every positive label and avoid adding an extra pattern.",y)
y=paragraph("5,874 of 7,378",y,28,34,bold=True,color=teal)
y=paragraph("The proposed forest recovered the entire label set on 79.6% of reserved maps. Adding local spatial detail improved exact accuracy by 3.8 percentage points over the otherwise identical 38-feature forest.",y)
y=figure("classification.png",y,470)
y=paragraph("Figure 1. All four methods use the same final test. Macro-F1 gives each defect label equal weight. Exact accuracy requires agreement on all eight labels.",y,9.5,13,color=muted)
y=paragraph("At a 20% review workload, calibrated ranking left 27 fewer retained maps with a missed pattern than raw confidence. When four-defect combinations were absent from training, the model recovered only four of 800 complete combinations. The latter failure limits use of confidence on new mixtures.",y)
pdf.showPage()
y=page("Data and experimental design",2)
y=paragraph("MixedWM38 contains 52 × 52 wafer maps with integer codes for outside-wafer, passing die and failing die. The authors describe a combination of collected and generated maps. Physical die pitch, lot IDs and generator-parent IDs are unavailable. The study covers map-level pattern decisions on this benchmark. [1]",y)
y=paragraph("Data audit and split",y,15,18,bold=True)
y=paragraph("Of 38,015 maps, 105 contained an undocumented code. Exact hashing across the eight rotations and reflections identified 1,020 redundant rows and no conflicting-label groups. The 36,890 representatives span all 38 label combinations. Each representative belongs to one partition.",y)
y=table(["Partition","Maps","Purpose"],[["Train","23,512","Fit classifiers and spatial library"],["Calibration","3,000","Fit whole-map correctness model"],["Policy","3,000","Set single-map review threshold"],["Final test","7,378","Evaluate frozen comparisons"]],y,[130,70,318])
y=paragraph("Test support ranges from 27 Near-full and 151 Random examples to 3,600 each for Loc and Scratch. The forest recovered 25 of 27 Near-full labels and 110 of 151 Random labels. The small Near-full denominator limits precision.",y,10,14)
y=paragraph("Engineering reference and controls",y,15,18,bold=True)
y=paragraph("The engineering rule estimates 8 × 8 spatial failure profiles from normal and single-pattern training maps. It combines component probabilities under an independence assumption, then selects the closest profile with up to four defects. The transparent statistical comparator fits one logistic model per label.",y)
y=paragraph("Both forests use 200 trees and seed 8811. The base features summarize failed-die fraction, spatial moments, eight radial bins, eight angular bins and a 4 × 4 grid. The proposed model adds 64 local failure fractions. A score above 0.5 predicts a label. Separate calibration fits logistic regression to whole-map correctness using six summaries of label certainty.",y)
y=paragraph("Development experiments informed these choices. The final protocol and row IDs were committed before scoring the reserved maps. The source archive digest and partition digest are recorded with the repository.",y,10,14,color=muted)
y=paragraph("WaPIRL studies representations for bin-map classification [2]. UFLD selects patches during acquisition [3]. This study begins with a completed map and measures which predictions remain in the automatic queue.",y,10,14,color=muted)
pdf.showPage()
y=page("Review workload and missed patterns",3)
y=paragraph("The primary metric counts an accepted map once if any true defect label is missing. The denominator is all incoming test maps. With 1,476 referrals, each ranking leaves 5,902 maps for automatic labeling. An engineer can compare methods at the same workload without assuming an outcome for human review.",y)
rows=[]
for key,name in [("failure_fraction","Failed-die fraction"),("raw","Raw confidence"),("calibrated","Calibrated confidence")]:
    row=m["review"][key][2]
    rows.append([name,str(row["reviewed"]),f"{row['accepted_exact']:.1%}",f"{row['misses_per_1000']:.1f}",f"{row['residual_per_1000']:.1f}"])
y=table(["Review criterion","Reviewed","Retained exact","Misses / 1k","Errors / 1k"],rows,y,[150,73,103,93,99])
y=figure("review.png",y)
y=paragraph("Figure 2. Increasing the review allocation leaves fewer missed-pattern maps in the accepted pool. The calibrated and raw rankings track closely.",y,9.5,13,color=muted)
y=paragraph("Calibration reduced misses by 3.66 per 1,000 inputs compared with raw confidence. The paired image-bootstrap 95% interval was 0.81 to 6.24. The reduction in all residual errors was 1.76 per 1,000, with an interval from -1.76 to 5.15. The intervals condition on this benchmark and its fixed ranking.",y)
y=paragraph("For single-map inference, the frozen cutoff of 0.5852 referred 1,409 maps (19.1%). Accuracy among the 5,969 accepted maps was 86.8%. Whole-map Brier score improved from 0.146 for the raw minimum-confidence score to 0.127 after calibration. Lower values mean predictions of correctness are closer to the observed outcomes.",y)
pdf.showPage()
y=page("When the mixture changes",4)
y=paragraph("The stress study compares two forests with 20,963 training maps each. The withheld model sees at most three simultaneous defects. The stratified control sees the four-defect mixtures. Both are scored on the same 800 reserved four-defect maps, using calibration data restricted to fewer than four defects.",y)
y=figure("shift.png",y,424)
y=paragraph("Figure 3. The control recovered 642 complete combinations. The withheld model recovered four. Its micro-F1 was 0.774, so it often identified some individual defects.",y,9.5,13,color=muted)
y=figure("errors.png",y,400)
y=paragraph("Figure 4. Three high-confidence errors from the withheld model. Rust marks failed dies and blue marks passing dies. All three maps contain Center, Edge-Ring, Loc and Scratch. The model omitted Scratch in each case. Source images come from MixedWM38 [1].",y,9.5,13,color=muted)
y=paragraph("At its fixed threshold, the withheld model referred 355 maps and accepted 445. Every accepted map missed a true pattern. A confidence score learned on familiar mixtures provides weak protection when the relationship between patterns changes.",y)
pdf.showPage()
y=page("Deployment, scope and reproducibility",5)
y=paragraph("The Gradio interface accepts a numeric CSV or NPY wafer map, shows the failing dies, lists predicted patterns and applies the saved review cutoff. The interface distinguishes each label’s forest score from the estimated chance that the entire label set is correct.",y)
y=paragraph("Engineering interpretation",y,15,18,bold=True)
y=paragraph("Selective review provides an operational comparison in maps referred and errors retained per 1,000 inspections. In the familiar-mixture test, calibrated ranking reduced missed patterns at fixed workload. The four-pattern stress results support a separate validation study before applying the rule to a changed defect population.",y)
y=paragraph("Benchmark construction limits transfer. Generated maps affect class balance, exact grouping does not identify every related image, and missing lot IDs prevent a lot-independent test. A deployment study needs lot-disjoint measurements, natural defect prevalence, reviewer outcomes and the time or cost of a referral. The present impact estimates use observed benchmark labels.",y)
y=paragraph("Reproduce and inspect",y,15,18,bold=True)
y=paragraph("Run Wafer_Review.ipynb from the repository root in the pinned Python environment. The walkthrough audits the source, refits the models, plots the final results, reloads the model, and verifies the stored predictions. The test suite covers malformed inputs, metric counts, matched review quotas, model reload and example uploads.",y)
y=paragraph("Sources",y,15,18,bold=True)
y=paragraph('[1] J. Wang et al., “Deformable Convolutional Networks for Efficient Mixed-type Wafer Defect Pattern Recognition,” IEEE Transactions on Semiconductor Manufacturing (2020). <link href="https://doi.org/10.1109/TSM.2020.3020985" color="#147969">Paper</link> · <link href="https://github.com/Junliangwangdhu/WaferMap" color="#147969">Dataset and corrected labels</link>.',y,9.5,14)
y=paragraph('[2] H. Kahng and S. B. Kim, “Self-Supervised Representation Learning for Wafer Bin Map Defect Pattern Classification,” IEEE Transactions on Semiconductor Manufacturing (2021). <link href="https://doi.org/10.1109/TSM.2020.3038165" color="#147969">Paper</link>.',y,9.5,14)
y=paragraph('[3] A. Dekhovich, C. Smith and O. Soloviev, “Uncertainty-aware Feedback Loop Diagnosis,” preprint (2026). <link href="https://arxiv.org/abs/2610.40421" color="#147969">Paper</link>.',y,9.5,14)
y=paragraph("Codex assisted with implementation, experimental execution, drafting and validation.",y,9.5,14,color=muted)
pdf.save()
