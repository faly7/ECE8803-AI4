import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"
m=json.loads((RESULTS/"metrics.json").read_text())
f=json.loads((RESULTS/"followup.json").read_text())
u=json.loads((RESULTS/"research_summary.json").read_text())
NAVY,GOLD,DARK,CREAM,GRAY="#051E39","#B39051","#735A2F","#F9F6E5","#445562"
W,H=letter
LEFT,WIDTH=46,520
TOTAL=8
fontdir=Path("/System/Library/Fonts/Supplemental")
body,bold,heading="Helvetica","Helvetica-Bold","Times-Bold"
if all((fontdir/n).exists() for n in ("Arial.ttf","Arial Bold.ttf","Georgia Bold.ttf")):
    for tag,name in (("PaperBody","Arial.ttf"),("PaperBold","Arial Bold.ttf"),("PaperHeading","Georgia Bold.ttf")):
        pdfmetrics.registerFont(TTFont(tag,str(fontdir/name)))
    body,bold,heading="PaperBody","PaperBold","PaperHeading"
pdf=canvas.Canvas(str(ROOT/"deliverables/Report.pdf"),pagesize=letter,pageCompression=1)
pdf.setTitle("Selective review of mixed wafer defects")
pdf.setAuthor("Fahd Aly")
pdf.setCreator("ECE 8803-AI4 semester project")
pdf.setSubject("Frozen wafer-map evaluation, mixture shift and external transfer")


def para(text,y,size=10.8,leading=15.4,face=None,color=NAVY,x=LEFT,width=WIDTH,gap=8):
    style=ParagraphStyle("text",fontName=face or body,fontSize=size,leading=leading,textColor=colors.HexColor(color))
    item=Paragraph(text,style)
    _,height=item.wrap(width,1000)
    assert y+height<750,(y,height,text[:70])
    item.drawOn(pdf,x,H-y-height)
    return y+height+gap


def start(n,section,title):
    pdf.setFillColor(colors.HexColor(GOLD))
    pdf.rect(0,H-9,W,9,fill=1,stroke=0)
    pdf.setFont(bold,9)
    pdf.setFillColor(colors.HexColor(NAVY))
    pdf.drawString(LEFT,H-35,"ECE 8803-AI4   /   SEMICONDUCTOR PROCESS TECHNOLOGY")
    pdf.drawRightString(W-LEFT,H-35,section.upper())
    pdf.setStrokeColor(colors.HexColor(GOLD))
    pdf.line(LEFT,43,W-LEFT,43)
    pdf.setFont(body,8.5)
    pdf.drawString(LEFT,28,"Fahd Aly  ·  Selective review of mixed wafer defects")
    pdf.drawRightString(W-LEFT,28,f"{n} / {TOTAL}")
    return para(title,59,25,30,heading,gap=11)


def h(text,y):
    return para(text,y,14.5,18,heading,gap=6)


def fig(name,y,width=WIDTH):
    reader=ImageReader(str(RESULTS/name))
    w,h=reader.getSize()
    height=width*h/w
    assert y+height<750,(name,y,height)
    pdf.drawImage(reader,LEFT+(WIDTH-width)/2,H-y-height,width=width,height=height)
    return y+height+6


def caption(text,y):
    return para(text,y,8.8,12,body,GRAY,gap=12)


def table(headers,rows,y,widths,rowheight=24,align=None):
    align=align or ["left"]+["right"]*(len(widths)-1)
    for i,row in enumerate([headers]+rows):
        fill=NAVY if i==0 else CREAM if i%2 else "#FFFFFF"
        pdf.setFillColor(colors.HexColor(fill))
        pdf.rect(LEFT,H-y-(i+1)*rowheight,sum(widths),rowheight,fill=1,stroke=0)
        x=LEFT
        for j,(value,width) in enumerate(zip(row,widths)):
            pdf.setFont(bold if not i else body,9.3)
            pdf.setFillColor(colors.HexColor("#FFFFFF" if not i else NAVY))
            value=str(value)
            assert pdfmetrics.stringWidth(value,bold if not i else body,9.3)<width-8,(value,width)
            if align[j]=="left":pdf.drawString(x+5,H-y-(i+1)*rowheight+7,value)
            else:pdf.drawRightString(x+width-5,H-y-(i+1)*rowheight+7,value)
            x+=width
    return y+(len(rows)+1)*rowheight+13


def statline(number,text,y):
    y=para(number,y,29,33,heading,NAVY,gap=2)
    return para(text,y,11.3,16,body,GRAY,gap=12)


def percent(x):
    return f"{x:.1%}"


y=start(1,"Research paper","Selective review of mixed wafer defects")
y=para("Evidence from a frozen benchmark, a mixture-shift experiment and an external wafer dataset",y,15,20,body,GRAY)
y=para("Fahd Aly  ·  Georgia Institute of Technology  ·  ECE 8803-AI4",y,10.5,15,bold,DARK)
y=h("Abstract",y+6)
y=para("A completed electrical die map can contain several simultaneous failure patterns. This study asks which predictions an inspection engineer should refer when the review queue has a fixed capacity. A forest using local failure densities recovered 5,874 complete label sets among 7,378 reserved MixedWM38 maps. At 20% review, a calibrated ranking left 27 fewer accepted maps containing a missed pattern than raw forest confidence. With four-defect mixtures withheld from training, a matched-size control recovered 642 of 800 full combinations while the withheld model recovered four.",y)
y=para("A separate development study tested the failure mechanism. On 651 unfamiliar mixtures, independent 102-feature detectors recovered 243 complete combinations, compared with three for a joint forest trained on identical maps. Directional features offered a different tradeoff. On an external WM-811K subset, they increased annotated-pattern sensitivity but also increased flags on normal maps. These results support selective review for familiar mixtures and a new validation step when the defect population changes.",y)
y=fig("mechanism.png",y,465)
y=caption("Figure 1. Held-out row 7823 illustrates the measurement. Navy pixels are failing dies. The right panel evaluates narrow strips at 12 orientations. Its highlighted maximum measures sustained failure density along a strip. It is a descriptor rather than a defect mask. Map source [1].",y)
y=para("Keywords  ·  wafer inspection   /   multi-label classification   /   confidence calibration   /   distribution shift",y,9,13,bold,DARK)
pdf.showPage()

y=start(2,"Methods","Cohorts, partitions and controls")
y=para("MixedWM38 contains 52 × 52 electrical die maps with eight binary pattern labels. The release combines collected and GAN-generated examples [1]. Of 38,015 maps, 105 contain an undocumented pixel code. Keeping one representative per exact rotation/reflection group removes 1,020 more rows, leaving 36,890. No duplicate group has conflicting labels. The release provides neither lot nor generator-parent identifiers.",y)
y=table(["Partition","Maps","Role"],[["Training","23,512","Fit classifiers and engineering profiles"],["Calibration","3,000","Estimate whole-map correctness"],["Policy","3,000","Set the single-map review cutoff"],["Final test","7,378","Score the frozen comparisons"]],y,[117,70,333],align=["left","right","left"])
y=h("Models and engineering reference",y)
y=para("The engineering rule forms an 8 × 8 failure-density profile for each single pattern and combines profiles under an independent-failure assumption. It picks the closest profile with up to four components. Eight logistic classifiers use 38 global, radial, angular and grid features. Two 200-tree forests share seed 8811 and all training parameters. One uses the 38 features and the other adds 64 local densities. Each label is positive above 0.5.",y)
y=h("Calibration and endpoints",y)
y=para("The primary outcome is accepted maps missing at least one true defect per 1,000 incoming maps. Exact match requires all eight decisions to agree with the reference. Raw confidence is the least certain label score. Logistic calibration estimates whole-map correctness from the three smallest label confidences, their overall mean, their summed logarithms and the predicted defect count.",y)
y=para("The primary budget, 20%, was fixed before final scoring. Quota comparisons rank maps within the batch, with ties broken by row ID. The demo instead uses a fixed calibration threshold. Paired image resampling estimates uncertainty conditional on these representatives. Clustered uncertainty is used for the external dataset, which includes lot IDs.",y)
y=caption("The frozen protocol and split digests are in protocol/PROTOCOL.md and protocol/design.json. Development results motivated the later exploratory study in protocol/FOLLOWUP.md. The final reserve was excluded from those follow-up models.",y)
pdf.showPage()

y=start(3,"Primary results","Spatial features recover more complete maps")
y=table(["Method","Correct / 7,378","Exact","Macro-F1"],[[n,f"{m['classification'][k]['correct']:,}",percent(m['classification'][k]['exact']),f"{m['classification'][k]['macro_f1']:.3f}"] for n,k in [("Spatial library","templates"),("Logistic regression","logistic_38"),("Forest, 38 features","forest_38"),("Forest, 102 features","forest_102")]],y,[197,111,101,111])
y=statline("+277 complete predictions",f"The local grid corrected {u['paired_corrected']} base-forest errors and lost {u['paired_regressed']} previously correct maps. The net gain was {u['paired_exact_gain_pp']:.2f} percentage points. A descriptive paired 95% interval was {u['descriptive_paired_interval_95'][0]:.2f} to {u['descriptive_paired_interval_95'][1]:.2f} points.",y)
y=fig("label_recall.png",y,466)
y=caption("Figure 2. Recall for the frozen 102-feature forest. Gold lines are image-level 95% Wilson intervals. Counts give detected positives over all positives for each label. A map may contribute to more than one row.",y)
y=para("The Random pattern had the lowest recall, with 110 detections in 151 positives. Near-full recall was 25 of 27. Its wide interval makes fine comparisons difficult. Macro-F1 gives these two labels the same weight as Loc and Scratch, which each have 3,600 positive maps.",y)
pdf.showPage()

y=start(4,"Engineering impact","A fixed queue changes which errors remain")
y=para("With 1,476 reviews, every method retains 5,902 predictions. A map with several missed defects is counted once. Human corrections and fab yield are outside the observed data. This comparison measures the review workload and the label errors left in the automatic queue.",y)
rows=[]
for key,name in [("failure_fraction","Failed-die fraction"),("raw","Raw confidence"),("calibrated","Calibrated confidence")]:
    r=m["review"][key][2]
    rows.append([name,percent(r["accepted_exact"]),f"{r['misses_per_1000']:.1f}",f"{r['residual_per_1000']:.1f}"])
y=table(["Review priority","Retained exact","Misses / 1,000","All errors / 1,000"],rows,y,[174,105,120,121])
y=fig("review_reliability.png",y,504)
y=caption("Figure 3. Left, the vertical guide marks the primary 20% review budget. Right, bins contain at least 20 maps and compare scores with observed exact accuracy. The dotted diagonal denotes agreement.",y)
y=h("Effect size and uncertainty",y)
y=para("Calibrated ranking reduced missed-pattern maps by 3.66 per 1,000 compared with raw confidence. The paired 95% interval was 0.81 to 6.24. For every residual label-set error, the reduction was 1.76 per 1,000 and the interval ranged from -1.76 to 5.15. The evidence for reducing misses is stronger than for reducing every error type.",y)
y=para("The demo threshold of 0.5852 referred 1,409 maps (19.1%). Accuracy among its 5,969 retained maps was 86.8%. The whole-map Brier score improved from 0.146 to 0.127. At a nominal 200 reviews per 1,000 inputs and a measured review time of t minutes per map, the workload would be 200t reviewer-minutes. No dollar or yield estimate is assigned.",y)
pdf.showPage()

y=start(5,"Failure analysis","Confidence under unfamiliar mixtures")
y=para("Two forests received 20,963 training maps each. One saw all mixture types. The other saw at most three simultaneous defects. Both were evaluated on the same 800 final-test four-defect maps. Calibration and threshold maps were restricted to at most three defects for both conditions.",y)
y=fig("shift.png",y,405)
y=caption("Figure 4. Exact label recovery was 642/800 for the matched-size seen control and 4/800 for the withheld model. The latter retained micro-F1 of 0.774, reflecting partial recognition of individual components.",y)
y=fig("errors.png",y,385)
y=caption("Figure 5. The three highest-confidence incorrect predictions from the withheld forest. Each true map contains Center, Edge-Ring, Loc and Scratch. Each prediction omits Scratch. Navy marks failed dies; gray marks passing dies. Source [1].",y)
y=para("The withheld model referred 355 maps and accepted 445. Every accepted map missed a true pattern. A confidence estimate trained on familiar combinations can be high even when joint predictions fail under a mixture shift.",y)
pdf.showPage()

y=start(6,"Exploratory follow-up","Separating the eight defect decisions")
y=para("The observed failure motivated a new experiment on development data. All four primary variants trained on the same 15,614 maps with at most three defects. We scored 651 four-defect maps and 5,349 other maps. We crossed a joint versus independent learning objective with the base features versus 36 additional strip descriptors. Each strip descriptor measures long-range failure structure. The same 0.5 decision threshold applies throughout.",y)
y=fig("mechanism_ablation.png",y,506)
y=caption("Figure 6. Exact agreement for the four declared variants. A joint forest optimizes splits across labels. An independent model fits a separate forest for each label. Strips measure peak, sustained and frequent line failures at 12 orientations.",y)
cap=f["models"]["independent_102_matched"]
y=table(["Variant","Total trees","Correct / 651","Scratch recall"],[[n,t,str(f['models'][k]['four']['correct']),percent(f['models'][k]['four']['per_label']['Scratch']['recall'])] for n,k,t in [("Joint, base","joint_102","200"),("Joint, strips","joint_138","200"),("Independent, base","independent_102","1,600"),("Independent, strips","independent_138","1,600"),("Independent, matched trees","independent_102_matched","200")]],y,[205,83,118,114],rowheight=21)
y=para(f"The base independent model recovered 243/651 mixtures versus 3/651 for the joint forest. With only 25 trees per independent label, the matched-tree control recovered {cap['four']['correct']}/651. The prespecified independent-plus-strips contrast gained {f['mixed_paired_difference']['difference_pp']:.1f} points (conditional 95% interval {f['mixed_paired_difference']['interval_95'][0]:.1f} to {f['mixed_paired_difference']['interval_95'][1]:.1f}). Adding strips to the independent model reduced exact recovery from 37.3% to 32.6%.",y)
y=caption("This follow-up uses previously explored development maps. All four held-out mixtures contain Loc and Scratch. It identifies a candidate mechanism for further testing. The original final-test results on pages 3–5 retain their frozen interpretation.",y)
pdf.showPage()

y=start(7,"External transfer","Performance on a second wafer dataset")
e=f["external"]
y=para(f"The course WM-811K subset [4,5] has 25,956 maps from 1,618 lots. We resampled 64 × 64 maps to 52 × 52 by nearest-neighbor center sampling. After excluding {e['redundant_rows']} redundant maps and {e['cross_source_matches']} training matches, {e['retained']:,} remained. The external labels contain one annotated pattern or none. We evaluated without retraining or threshold tuning on this source.",y)
y=table(["Model","Top one¹","Pattern recall¹","Normal flagged²"],[[n,percent(f['models'][k]['external']['top1_given_defect']),percent(f['models'][k]['external']['annotated_pattern_recall']),percent(f['models'][k]['external']['normal_flag_rate'])] for n,k in [("Joint, base","joint_102"),("Joint, strips","joint_138"),("Independent, base","independent_102"),("Independent, strips","independent_138"),("Independent, matched trees","independent_102_matched")]],y,[180,86,130,124],rowheight=21)
y=caption("¹ Rates use the 3,791 maps annotated as defective. Top one means the highest score matches the annotation. Pattern recall means the annotated label exceeds the threshold. ² Flag rates use 22,105 maps annotated as normal.",y)
y=fig("external_transfer.png",y,482)
y=caption("Figure 7. Left, external operating points. Right, paired differences and 95% intervals from 1,568 linked-lot bootstrap groups. The single-pattern reference limits interpretation of additional predicted labels.",y)
y=para("Against the joint baseline, the prespecified independent-plus-strips model improved top-one recognition by 2.08 percentage points (95% interval 0.54 to 3.78), while flags on normal maps increased by 5.97 points (5.31 to 6.65). The independent base model reached 34.9% top-one recognition with 9.7% normal flags. The supplemental matched-tree control reached 39.2% with 10.9% normal flags. These low absolute recognition rates limit transfer claims.",y)
pdf.showPage()

y=start(8,"Discussion","Operating limits and reproducibility")
y=h("Interpretation",y)
y=para("Spatial detail improved familiar-mixture classification. At a matched review workload, calibration improved the primary missed-pattern outcome by a modest amount. The stress experiment shows that scores calibrated on familiar mixtures can accept confident errors when combinations change. The later ablation suggests that separate detectors recover more components. Extra directional features can trade higher detection sensitivity for more false flags.",y)
y=h("Scope and next experiment",y)
y=para("WaPIRL studies representation learning for wafer-bin classification [2], while UFLD selects patches during acquisition [3]. The present decision comes after the electrical map is complete. Its contribution is the paired review comparison, the missing-mixture control, and the lot-aware transfer check.",y,10.2,14.3)
y=para("MixedWM38 includes generated maps and provides no lot or generator-parent identifiers. Exact grouping does not cover all near-duplicates. The external data provide lot identifiers but use a different resolution, defect mix and annotation scheme. The follow-up examines one seed and four missing mixture types. A prospective study should freeze the independent detector, collect a new lot-disjoint sample, measure review time, and verify natural prevalence and reviewer outcomes.",y)
y=h("Runnable artifact",y)
y=para("Wafer_Review.ipynb reproduces the analysis with saved outputs. The Gradio demo applies the original frozen 102-feature forest and its fixed review cutoff to a 52 × 52 numeric file. The experimental independent detectors remain research comparators. Source hashes, row partitions, per-pattern counts, prediction arrays and validation records accompany the repository.",y)
y=h("References",y)
refs=[
('[1] Wang et al. Deformable Convolutional Networks for Efficient Mixed-type Wafer Defect Pattern Recognition. IEEE Transactions on Semiconductor Manufacturing (2020).','https://doi.org/10.1109/TSM.2020.3020985'),
('[2] Kahng and Kim. Self-Supervised Representation Learning for Wafer Bin Map Defect Pattern Classification. IEEE Transactions on Semiconductor Manufacturing (2021).','https://doi.org/10.1109/TSM.2020.3038165'),
('[3] Dekhovich, Smith and Soloviev. Uncertainty-aware Feedback Loop Diagnosis. Preprint (2026).','https://arxiv.org/abs/2610.40421'),
('[4] Wu, Jang and Chen. Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets. IEEE Transactions on Semiconductor Manufacturing (2015).','https://doi.org/10.1109/TSM.2014.2364237'),
('[5] ECE 8803-AI4. Module 3 defect-classification development subset and data documentation.','https://github.com/aikhan123/khan-lab-website/tree/main/AI4Semi/notebooks/Module%203%20Defect%20Classification')]
for s,link in refs:
    y=para(f'{escape(s)} <link href="{link}" color="{DARK}">Source</link>',y,8.8,11.7,gap=4)
y=para("Codex assisted with implementation, experimental execution, drafting and validation.",y+5,8.7,12,body,GRAY)
pdf.save()
