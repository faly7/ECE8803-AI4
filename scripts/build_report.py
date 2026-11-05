import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"results"
def read(name):
    return json.loads((R/name).read_text())
m,f,c,u=(read(n) for n in ("metrics.json","followup.json","composition.json","research_summary.json"))
delta=c["paired_composed_minus_resampled"]
N,G,S="#051E39","#B39051","#485761"
W,H=letter
left=44; width=W-2*left; gutter=22; col=(width-gutter)/2; right=left+col+gutter
serif,bold,sans,strong="Times-Roman","Times-Bold","Helvetica","Helvetica-Bold"
folder=Path("/System/Library/Fonts/Supplemental")
if all((folder/n).is_file() for n in ("Georgia.ttf","Georgia Bold.ttf","Arial.ttf","Arial Bold.ttf")):
    for tag,name in (("Journal","Georgia.ttf"),("JournalBold","Georgia Bold.ttf"),("FigureType","Arial.ttf"),("FigureBold","Arial Bold.ttf")):
        pdfmetrics.registerFont(TTFont(tag,str(folder/name)))
    serif,bold,sans,strong="Journal","JournalBold","FigureType","FigureBold"
pdf=Canvas(str(ROOT/"deliverables/Report.pdf"),pagesize=letter,pageCompression=1)
pdf.setTitle("Selective review of wafer maps with unfamiliar defect mixtures")
pdf.setAuthor("Fahd Aly");pdf.setCreator("ECE 8803-AI4");pdf.setSubject("Wafer inspection, selective classification and composition shift")
def text(s,x,y,w=width,fs=9.7,lead=13.5,face=None,color=N,gap=7):
    style=ParagraphStyle("article",fontName=face or serif,fontSize=fs,leading=lead,textColor=colors.HexColor(color))
    item=Paragraph(s,style);_,h=item.wrap(w,2000)
    if y+h>746:raise ValueError((round(y+h,1),s[:65]))
    item.drawOn(pdf,x,H-y-h)
    return y+h+gap
def head(s,x,y,w=width):return text(s,x,y,w,13,16.5,bold,gap=6)
def sub(s,x,y,w=col):return text(s,x,y,w,10.1,13,strong,gap=3)
def figure(n,y,w=width):
    im=ImageReader(str(R/n));a,b=im.getSize();h=w*b/a
    if y+h>744:raise ValueError((n,y+h))
    pdf.drawImage(im,left+(width-w)/2,H-y-h,w,h);return y+h+4
def caption(s,y):return text(s,left,y,width,8.2,11.3,sans,S,10)
def start(n):
    pdf.setStrokeColor(colors.HexColor(G));pdf.setLineWidth(.7);pdf.line(left,H-36,W-left,H-36)
    pdf.setFont(sans,8);pdf.setFillColor(colors.HexColor(S))
    pdf.drawString(left,H-27,"ECE 8803-AI4   ·   Semiconductor Process Technology and Digital Twins")
    pdf.drawRightString(W-left,H-27,"F. Aly")
    pdf.drawRightString(W-left,24,str(n))
    return 48
def table(heads,rows,y,widths,h=18,fs=8.5):
    pdf.setLineWidth(.8);pdf.setStrokeColor(colors.HexColor(N));pdf.line(left,H-y,W-left,H-y)
    for i,row in enumerate([heads]+rows):
        x=left
        for j,(v,w) in enumerate(zip(row,widths)):
            font=strong if i==0 else sans
            if pdfmetrics.stringWidth(str(v),font,fs)>w-6:raise ValueError((v,w))
            pdf.setFillColor(colors.HexColor(N));pdf.setFont(font,fs)
            if j==0:pdf.drawString(x+2,H-y-i*h-12,str(v))
            else:pdf.drawRightString(x+w-2,H-y-i*h-12,str(v))
            x+=w
        if i==0:
            pdf.setLineWidth(.4);pdf.setStrokeColor(colors.HexColor("#B7C3C8"));pdf.line(left,H-y-h,W-left,H-y-h)
    y+=(1+len(rows))*h;pdf.setLineWidth(.7);pdf.setStrokeColor(colors.HexColor(N));pdf.line(left,H-y,W-left,H-y)
    return y+8
def pc(v):return f"{v*100:.1f}%"
def mean(arm,key):
    return sum(run["models"][arm][key]["exact"] for run in c["runs"])/len(c["runs"])

y=start(1)
y=text("Selective review of wafer maps with unfamiliar defect mixtures",left,y,width,25.7,30.4,bold,gap=6)
y=text("Fahd Aly   ·   Georgia Institute of Technology",left,y,width,10.3,14,sans,gap=12)
y=text("<b>Abstract.</b> A wafer classifier can recognize several constituent patterns and still miss the complete defect set. We measured that distinction on MixedWM38. At a fixed 20% review budget, calibrated ranking left 3.66 fewer accepted maps with a missed pattern per 1,000 inputs than raw confidence (paired 95% interval 0.81 to 6.24). When four-defect combinations were withheld from training, a forest recovered only four of 800 complete combinations. On a separate development assessment, fitting the labels independently recovered 243 of 651 unfamiliar mixtures, versus three for a joint forest. Constructed mixtures reduced recovery by 2.10 points versus matched resampling. A compact image model raised mean four-pattern recovery from 38.2% to 55.5% and lowered retained misses at equal development workload. On WM-811K its normal flag rate rose from 11.4% to 24.8%. Calibrating cutoffs on separate lots narrowed the flag-rate gap, with uncertain improvement in correctly identified defective wafers.",left,y,width,10,14.2,gap=12)
y=figure("case_plate.png",y)
y=caption("Fig. 1. Why a high score deserves inspection. On row 7823, the held-out-mixture model predicted Center, Edge-Ring and Loc, omitted Scratch, and estimated 99.6% whole-map correctness. Dark cells failed electrical test. The gold strip maximizes the weakest of three segment failure fractions: 8/9, 17/22 and 4/5. It lies near the rim. This is a measured statistic, not a pixel annotation for Scratch [1].",y)
a=head("1. Inspection decision",left,y,col)
a=text("An engineer receives a completed electrical map and has a limited number of review slots. A decision about a map depends on the whole combination. A correct center label does not compensate for a missed scratch on the same wafer.",left,a,col)
a=text("We count an accepted map once if it omits any true pattern. This yields a workload and error measure that an inspection team can interpret without assigning an invented dollar value to an error.",left,a,col)
b=head("Research questions",right,y,col)
b=text("First, does calibration improve the review queue at equal workload? Second, when a mixture is absent during training, does the problem lie in the shared classifier, the spatial representation or both? Third, does mechanically composing single-pattern training maps improve transfer?",right,b,col)
b=text("These questions use different evidence. The first has a frozen final test. The later mechanism experiments use previously inspected development data and an external transfer benchmark.",right,b,col)
pdf.showPage()

y=head("2. Materials and methods",left,start(2))
a=sub("Data sources",left,y)
a=text("MixedWM38 [1] contains 38,015 electrical die maps on a 52 × 52 grid. The authors combined measured and generated examples to balance pattern combinations. We excluded 105 maps containing undocumented values and 1,020 redundant rows under exact quarter-turn rotations and reflections. No duplicate group had conflicting labels.",left,a,col)
a=text("The external course subset of WM-811K [4,5] contains 64 × 64 maps, each with one named pattern or a normal annotation. We used nearest-neighbor center sampling to obtain 52 × 52 inputs. Lots sharing identical inputs are linked when estimating uncertainty.",left,a,col)
b=sub("Classifiers and confidence",right,y)
b=text("The engineering reference combines the 8 × 8 failure profiles of normal and single-pattern training maps. A logistic model uses 38 spatial descriptors. Two forests share 200 trees, seed 8811 and a minimum leaf size of one. The proposed forest adds 64 local die-failure fractions. Each label is present above a score of 0.5.",right,b,col)
b=text("Raw confidence is the smallest certainty among the eight label decisions. Logistic calibration instead estimates complete-set correctness using six summaries of certainty. Separate maps fix the deployment threshold. Ties at fixed batch quotas are broken by original row ID.",right,b,col)
y=max(a,b)+6
y=table(["Comparison","Training maps","Evaluation maps","Endpoint"],[["Frozen classifiers","23,512","7,378","Complete label set"],["Confidence fit / cutoff","3,000 / 3,000","7,378","Retained missed patterns"],["Frozen mixture stress","20,963 per arm","800","Unseen complete sets"],["Development ablations","15,614","651 + 5,349","Mixture-specific recovery"],["Composition controls","15,614 + 8,192¹","651 + 5,349","Paired accuracy difference"],["External transfer","MixedWM38 only","25,896","Recognition / normal flags"]],y,[150,104,110,160])
y=caption("Table 1. ¹ Only augmented arms receive extra maps. The original final-test partition is excluded from the exploratory studies. Lot and synthetic-parent IDs are unavailable for MixedWM38.",y)
a=sub("Review measure",left,y)
a=text("Let R be the referred set. The primary endpoint is 1,000 times the number of maps outside R with at least one missing true label, divided by all incoming maps. Exactly 1,476 of 7,378 maps are referred at the 20% matched budget. We assess actual threshold workload separately.",left,a,col)
b=sub("Uncertainty",right,y)
b=text("Paired image resampling uses 2,000 replicates. In the composition study, resample within each withheld mixture after averaging paired correctness differences across the three fixed training seeds. External intervals resample linked lots. These intervals are conditional on the cohorts and fitted seeds.",right,b,col)
y=head("3. Frozen benchmark results",left,max(a,b)+8)
y=table(["Method","Correct / 7,378","Exact","Macro-F1"],[[name,f"{m['classification'][k]['correct']:,}",pc(m['classification'][k]['exact']),f"{m['classification'][k]['macro_f1']:.3f}"] for k,name in [("templates","Spatial library"),("logistic_38","Logistic regression"),("forest_38","Forest, 38 features"),("forest_102","Forest, 102 features")]],y,[190,132,92,110])
y=caption("Table 2. Adding the 8 × 8 grid corrected 455 previous errors and reversed 178 previously correct predictions. Net gain: 277 maps, or 3.75 percentage points (descriptive paired 95% interval 3.09 to 4.39).",y)
pdf.showPage()
y=figure("review_reliability.png",start(3),505)
y=caption("Fig. 2a. Retained missed-pattern maps per 1,000 incoming maps (left) and observed whole-map accuracy in confidence bins with at least 20 observations (right). The vertical guide marks the primary 20% review budget.",y)
a=sub("Impact at a matched workload",left,y)
a=text("Failed-die fraction, raw confidence and calibrated confidence each retain 5,902 maps. They leave 110.5, 67.0 and 63.3 missed-pattern maps per 1,000 inputs, respectively. Relative to raw confidence, calibration left 27 fewer missed-pattern maps in the automatic queue.",left,a,col)
a=text("The reduction in all residual errors was 1.76 per 1,000 (95% interval −1.76 to 5.15). The data support a clearer reduction for the prespecified missed-pattern endpoint than for every kind of error.",left,a,col)
b=sub("What the deployed cutoff does",right,y)
b=text("The fixed cutoff of 0.5852 referred 1,409 maps, or 19.1%. Among 5,969 accepted maps, 86.8% were completely correct. Whole-map Brier score fell from 0.146 to 0.127 after calibration. These are benchmark label outcomes. Actual reviewer decisions were not collected.",right,b,col)
b=text("Support matters for interpretation. The model recovered 25 of 27 Near-full labels, 110 of 151 Random labels and 3,360 of 3,600 Scratch labels. The first of those estimates is much less precise than the third.",right,b,col)
y=head("4. Why four-pattern mixtures failed",left,max(a,b)+10)
a=text("In the frozen stress test, two forests trained on 20,963 maps each. The control saw four-defect examples; its counterpart saw at most three simultaneous defects. They recovered 642 and four of the same 800 complete combinations, respectively.",left,y,col)
b=text("The withheld model retained micro-F1 of 0.774, so it was often partly right. Its calibrated rule accepted 445 of the 800 maps, and all 445 missed a true pattern. Confidence learned on familiar mixtures did not identify these omissions.",right,y,col)
y=figure("omission_map.png",max(a,b)+5,450)
y=caption("Fig. 2b. Omitted true labels in the frozen 800-map stress test. Each row includes Loc and Scratch and the two additional patterns named at left. Percentages are conditional on the reference mixture. A dash indicates an absent label. The omission rates describe label decisions rather than defect locations.",y)
pdf.showPage()
y=figure("mixture_matrix.png",start(4))
y=caption("Fig. 3. Development ablation. Cells show complete-label accuracy (%) by mixture. Every row includes Loc and Scratch, plus the two labels shown. All models trained on the same maps with at most three patterns. The matched-tree model uses 25 trees per label, 200 in total.",y)
a=sub("Decision structure",left,y)
a=text("Across 651 development maps, independent 102-feature forests recovered 243 complete mixtures versus three for the joint base forest. Independent forests retained 227 correct predictions at an equal total tree count. The gain persists when the size of the ensemble is controlled.",left,a,col)
a=text("Difficulty varied by combination. The independent base recovered 15.3% of Donut + Edge-Ring cases and 57.4% of Center + Edge-Loc cases. A single aggregate score hides most of this variation.",left,a,col)
b=sub("Directional evidence",right,y)
b=text("Adding 36 strip measurements reduced independent-model recovery from 37.3% to 32.6%. Fig. 1 shows one reason to be cautious about interpretation. The strongest sustained strip can lie along an edge pattern. A strip score measures alignment of failures; it does not distinguish their causes.",right,b,col)
b=text("This ablation followed inspection of earlier development results. Four missing mixtures constitute a narrow stress condition. The evidence identifies a candidate architecture for future validation.",right,b,col)
y=head("5. Can single-pattern donors teach composition?",left,max(a,b)+10)
y=text("For each augmentation seed we drew 8,192 observed two- or three-pattern training labels. The resampling arm added rotated/reflected original maps. The composition arm drew a single-pattern donor per label, intersected their tested-die masks and took the union of failing dies on the shared support. Every component had to contribute a unique failing die. Both arms had the same added label vectors and the same 200-tree budget.",left,y)
y=figure("donor_plate.png",y)
y=caption("Fig. 4. A recorded example from seed 8811. Navy and gold identify failures contributed by the Center and Scratch donors. Teal identifies overlap. Panel d has the same labels as the constructed map; it is a separate observed benchmark example. Donor IDs and transforms are saved for every synthetic training map.",y)
pdf.showPage()
y=figure("composition_pairs.png",start(5),490)
y=caption("Fig. 5. Thin lines connect paired runs within a seed. Heavy lines show the three-seed mean. Axes differ between panels. All four-pattern assessment maps were excluded from training.",y)
a=sub("Prespecified comparison",left,y)
a=text(f"The constructed arm averaged {pc(mean('composed','four'))} exact recovery, versus {pc(mean('resampled','four'))} after resampling and {pc(mean('original','four'))} on original data alone. The paired composition-minus-resampling difference was −2.10 points (95% interval −4.30 to 0.05). It fell short of the five-point adoption threshold.",left,a,col)
b=sub("What changed in the images",right,y)
b=text("Failed dies occupied 50.2% of shared support in the constructed maps versus 32.5% in the matched resamples. The union accumulates background failures as well as named patterns. Section 7 tests whether selecting failures at matched density resolves the recovery deficit.",right,b,col)
y=head("6. Transfer to another wafer dataset",left,max(a,b)+10)
y=text("WM-811K supplies an external reference with single-pattern annotations. Sixty redundant maps were excluded. No exact rotated/reflected map matched a follow-up training input. The resulting 25,896 representatives include 3,791 annotated defective and 22,105 annotated normal wafers across 1,618 lots. Shared duplicates link those lots into 1,568 bootstrap groups.",left,y)
y=figure("external_transfer.png",y,500)
y=caption("Fig. 6. Left, top-ranked recognition among annotated defective wafers against flag rate on annotated normal wafers. Right, paired 95% intervals comparing the prespecified independent-plus-strips model with the joint base. No external fitting or threshold selection occurred.",y)
pdf.showPage()
y=head("7. Can the data or representation improve recovery?",left,start(6))
y=text('Shim and Kang combine single-pattern maps with noise filtering in their MixedWM38 study (<link href="https://doi.org/10.1016/j.eswa.2023.120923">2023</link>). Our controlled intervention uses the same donors and training targets but gives two thinning rules identical failure counts. We also tested an inference-time variant motivated by <link href="https://ieeexplore.ieee.org/document/9200334/">rotation-invariant wafer classification</link>. Neither comparison reuses the papers’ scores as a baseline.',left,y)
y=figure("thinning_plate.png",y,470)
y=caption("Fig. 7. Seed 8811, donors 12319 and 37420. Both thinning rules retain at least one unique failed die from each donor. Spatial thinning favors failures supported by neighboring or aligned dies. The last panel is a separate training map used to set the target density.",y)
a=sub("Changing training maps",left,y)
a=text("Spatial thinning recovered 20.0% of four-pattern sets versus 17.2% after random thinning (paired difference +2.82 points, 95% interval 0.82 to 4.71). It also added 2.86 points in external normal flags. Both fell below the 38.2% original-data forest. Equalizing failure density did not restore performance.",left,a,col)
b=sub("Changing map orientation",right,y)
b=text("Averaging the same forest’s scores over eight square symmetries reduced recovery to 7.2% (−31.08 points, −33.69 to −28.42). Equal pattern names across orientations do not imply that a fitted classifier gives them equal scores. No development map lay within eight changed die states of an original training map under any symmetry.",right,b,col)
y=sub("Learning spatial features from the original maps",left,max(a,b)+5,width)
y=text("Both CNNs learn three convolutional stages and eight binary outputs on the same 15,614 training maps. Each has 31,304 parameters. One retains a 3 × 3 spatial grid. The other substitutes its global average at every grid position. Six CPU fits used ten epochs, identical initializations within seed and fixed 0.5 thresholds.",left,y)
y=figure("image_comparison.png",y,460)
y=caption("Fig. 8. Paired models over three seeds. On 651 unfamiliar mixtures the spatial CNN recovered 55.5% versus 38.2% for the forest (+17.26 points, 13.93 to 20.43). The spatial and pooled heads differed by +0.10 points (−2.56 to 2.66). The evidence supports a gain from the learned model but does not isolate retained position as its cause.",y)
pdf.showPage()
y=head("8. Two decisions and an external operating point",left,start(7))
y=text("On seed 8811 the CNN corrected 179 forest errors on the four-pattern cohort and lost 64 cases the forest had recovered. Figure 9 shows the lowest row ID in each group. Both have the same four reference labels: Center, Edge-Loc, Loc and Scratch.",left,y)
y=figure("activation_plate.png",y,510)
y=caption("Fig. 9. Inputs and learned activations for the spatial CNN. Each stage shows the filter with the highest mean activation for that map. Color is scaled independently from zero to that panel’s peak. Bright responses identify network activity, not annotated defect locations. Source inputs and filter indices are archived with the predictions.",y)
a=sub("Row 5001: corrected",left,y)
a=text("The forest missed Scratch. The CNN recovered all four patterns. The original 52 × 52 map becomes two tested/failed channels, pooled to 26 × 26 before the first learned convolution.",left,a,col)
b=sub("Row 5044: lost",right,y)
b=text("The forest recovered all four patterns. The CNN missed Center while retaining Edge-Loc, Loc and Scratch. An improvement in average recovery still changes which wafers require review.",right,b,col)
y=head("External alarms at comparable workload",left,max(a,b)+7)
y=table(["Model / threshold","Normal flagged","Defective flagged","Flagged + identified¹"],[["Forest / 0.5","11.4%","49.1%","20.8%"],["CNN / 0.5","24.8%","60.5%","32.3%"],["Forest / lot-calibrated","9.2%","41.2%","17.8%"],["CNN / lot-calibrated","10.2%","35.8%","21.2%"]],y,[156,113,118,137])
y=caption("Table 3. Three-seed means on WM-811K. ¹ The denominator is the 3,791 annotated defective maps. At the nominal 10% normal-alarm target, four folds of normal observations set the cutoff for the held-out fifth fold. Duplicate-linked lots stay intact.",y)
y=text("At the calibrated operating point, the CNN’s gain in correctly identified defective wafers was 3.41 points (paired 95% interval −0.82 to 7.41). It flagged 5.36 points fewer defective wafers overall (−9.36 to −1.69). These retrospective comparisons use external labels for calibration and condition on fitted cutoffs. A fresh lot cohort is needed to estimate prospective performance.",left,y)
pdf.showPage()
y=head("9. Discussion and reproducibility",left,start(8))
a=sub("Absolute performance",left,y)
a=text("The separate strip model gained 2.08 points in top-one recognition (0.54 to 3.78) and added 5.97 points in normal flags (5.31 to 6.65) versus the joint forest.",left,a,col)
a=text("Across the three augmentation seeds, composition versus resampling changed recognition by +0.72 points (−1.85 to 3.29) and normal flags by −1.12 points (−1.32 to −0.92). Fewer normal flags did not coincide with improved recovery of the missing mixtures.",left,a,col)
b=sub("Scope of the comparison",right,y)
b=text("Top-one recognition asks whether the highest-scoring pattern matches the single annotation. It does not certify the correctness of every predicted label. We previously used the course subset for homework and inspected its outcomes during the earlier transfer study. It is an external benchmark, not a new prospective fab cohort.",right,b,col)
b=text("Resolution, annotation scheme and defect prevalence change together. The data cannot isolate their individual contributions.",right,b,col)
y=max(a,b)+9
a=sub("Interpretation",left,y)
a=text("At the fixed 20% development review budget, the spatial CNN left 32.1 accepted maps with a missed pattern per 1,000 incoming maps, versus 79.3 for the independent forest. The external normal-flag increase exceeded the predefined ceiling for promoting the CNN. The original held-out benchmark continues to support the primary forest review policy.",left,a,col)
a=text("A production study needs fresh lots, natural defect prevalence and measured reviewer outcomes. At 200 reviews per 1,000 maps and t measured minutes per review, workload would be 200t reviewer-minutes. Without those measurements, benchmark counts cannot establish cost or yield savings.",left,a,col)
b=sub("Reproduction and related work",right,y)
b=text("The notebook rebuilds the group audit, frozen models, review comparisons, transfer checks and donor experiment. Split and data fingerprints, donor IDs, transformations, prediction arrays and tests accompany the code. The Gradio application serves the frozen 102-feature forest and its fixed review cutoff.",right,b,col)
b=text("WaPIRL learns wafer representations using unlabeled maps [2]. UFLD selects patches during acquisition [3]. Here the map is complete before review is allocated. The study tests which errors remain after that allocation, and how the answer changes when the pattern population shifts.",right,b,col)
y=head("References",left,max(a,b)+8)
refs=[("Wang et al. Deformable Convolutional Networks for Efficient Mixed-type Wafer Defect Pattern Recognition. IEEE Transactions on Semiconductor Manufacturing (2020).","https://doi.org/10.1109/TSM.2020.3020985"),("Kahng and Kim. Self-Supervised Representation Learning for Wafer Bin Map Defect Pattern Classification. IEEE Transactions on Semiconductor Manufacturing (2021).","https://doi.org/10.1109/TSM.2020.3038165"),("Dekhovich, Smith and Soloviev. Uncertainty-aware Feedback Loop Diagnosis. Preprint (2026).","https://arxiv.org/abs/2610.40421"),("Wu, Jang and Chen. Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets. IEEE Transactions on Semiconductor Manufacturing (2015).","https://doi.org/10.1109/TSM.2014.2364237"),("ECE 8803-AI4. Module 3 defect-classification subset and preprocessing documentation.","https://github.com/aikhan123/khan-lab-website/tree/main/AI4Semi/notebooks/Module%203%20Defect%20Classification")]
refs.extend([("Shim and Kang. Learning from single-defect wafer maps to classify mixed-defect wafer maps. Expert Systems with Applications 233, 120923 (2023).","https://doi.org/10.1016/j.eswa.2023.120923"),("Kang. Rotation-Invariant Wafer Map Pattern Classification With Convolutional Neural Networks. IEEE Access 8, 170650–170658 (2020).","https://doi.org/10.1109/ACCESS.2020.3024603"),("Yin, Zhang, Wang and Lazaridis. Contrastive Learning with Global and Local Representation for Mixed-Type Wafer Defect Recognition. Sensors 25, 1272 (2025).","https://doi.org/10.3390/s25041272")])
for i,(s,link) in enumerate(refs,1):y=text(f'[{i}] {escape(s)} <link href="{link}" color="{N}">Source</link>.',left,y,width,8.7,12,sans,gap=4)
y=text("Codex assisted with implementation, experimental execution, drafting and validation.",left,y+7,width,8.5,12,sans,S)
pdf.showPage()
y=head("Supplement. From probe measurement to model input",left,start(9))
y=text("Circuit testing assigns a bin to each die at its position on the wafer. MixedWM38 encodes those bins on a square grid. Its archive combines measured and generated examples and does not identify the origin of individual rows.",left,y)
y=figure("yin_2025_probe_station.png",y,435)
y=caption('Fig. S1. Wafer probe testing station. Reproduced unchanged from Shantong Yin, Yangkun Zhang, Rui Wang and Pavlos Lazaridis, Fig. 6, <i>Sensors</i> 25, 1272 (2025). © 2025 the authors. <link href="https://doi.org/10.3390/s25041272">Original article</link> · <link href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</link>.',y)
y=figure("density_landscape.png",y,490)
y=caption("Fig. S2. Failure fractions from MixedWM38 row 7823 [1]. Both panels use the same 8 × 8 grid. Height gives failures per 100 tested dies in the cell. The highlighted region contains 26 failures among 42 tested dies. Empty regions have no tested dies. This plot depicts an input statistic rather than a physical height measurement.",y)
y=figure("reference_predictions.png",y,390)
y=caption("Fig. S3. Primary forest decisions on reserved test maps. The examples are the lowest row IDs for accepted-correct, referred-incorrect and accepted-incorrect outcomes under the fixed cutoff. Dark squares indicate present labels, gold outlines mark errors. Label order is Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Scratch and Random.",y)
pdf.showPage()
y=head("Supplement. Feature responses and label-specific evidence",left,start(10))
y=text("The saved spatial CNN from seed 8811 supplies all additional responses. The cases retain the row-selection rule from Fig. 9. Model outputs are checked against the archived probabilities before visualization.",left,y)
y=figure("filter_bank.png",y,510)
y=caption("Fig. S4. All 12 first-stage feature maps for row 5001, shown at 26 × 26 resolution. Every panel uses the same scale from zero to the largest activation across the bank. The filters respond differently to broad regions, boundaries and scattered failures.",y)
y=figure("class_evidence.png",y,470)
y=caption('Fig. S5. Center and Scratch Grad-CAM maps. Each map weights the final 6 × 6 activations by the target logit’s channel-averaged gradient, takes the positive part, and divides by its own peak. Scores accompany the maps. Method from <link href="https://arxiv.org/abs/1610.02391">Selvaraju et al., Grad-CAM, ICCV 2017 / IJCV 2019</link>.',y)
y=text('Finite differences independently checked four selected activation gradients. Randomizing the classifier changed all four maps, with mean absolute changes of 0.13–0.23 on the normalized scale. Zero output weights produced zero maps. These limited checks test dependence on the fitted classifier. Spatial localization accuracy requires reference regions. <link href="https://arxiv.org/abs/1810.03292">Adebayo et al., Sanity Checks for Saliency Maps, NeurIPS 2018</link> motivates checking explanations beyond visual appearance.',left,y,width,9,12)
pdf.showPage()
y=head("Supplement. Direct changes to the input",left,start(11))
y=figure("occlusion_sensitivity.png",y,470)
y=caption('Fig. S6. Change in Center and Scratch scores after setting failed dies to passing in each of 64 disjoint regions. Every region spans six or seven rows and columns in the 52 × 52 input. Positive values indicate a score decrease after the edit. Negative values indicate an increase. The same diverging scale covers all four panels. This intervention follows the logic of occlusion sensitivity in <link href="https://arxiv.org/abs/1311.2901">Zeiler and Fergus, Visualizing and Understanding Convolutional Networks</link>.',y)
y=figure("input_intervention.png",y,520)
v=read("visual_evidence.json")
effect=next(item for item in v["largest_score_increases"] if item["row"]==5044 and item["label"]=="Center")
y=caption(f"Fig. S7. The largest Center-score increase among 64 edits to row 5044. Changing {effect['failures_removed']} failure codes to passing increased the score from {pc(effect['original_score'])} to {pc(effect['edited_score'])}. The gold box shows the edited region. The dotted 50% line marks the classifier’s fixed label threshold.",y)
y=text("The tested-die mask is identical before and after each edit. The edited image is artificial and has no new defect annotation. This case establishes sensitivity to a surrounding failure cluster. The gradient-weighted maps and finite interventions measure different responses and can highlight different regions. The saved evidence includes every altered score and every removal count, allowing all 128 interventions to be reconstructed.",left,y)
pdf.showPage()
y=head("Supplement. External failures and published spatial labels",left,start(12))
y=figure("external_activations.png",y,490)
y=caption("Fig. S8. Two WM-811K rows annotated normal. The spatial CNN assigned Random a 96.2% score on row 225, while row 226 had a maximum pattern score of 16.4%. The forest’s maxima were 44.0% and 28.0%. These are the lowest original IDs satisfying CNN-only alarm and neither-model alarm outcomes. Each column shares an activation scale across the two rows.",y)
y=figure("yin_2025_segmentation.png",y,520)
y=caption('Fig. S9. Eight published mixed-wafer inputs, pixel-level reference labels and predicted segmentations. Reproduced unchanged from Yin, Zhang, Wang and Lazaridis, Fig. 7, <i>Sensors</i> 25, 1272 (2025). © 2025 the authors. <link href="https://doi.org/10.3390/s25041272">Article</link> · <link href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</link>.',y)
y=text("The published comparison uses spatial labels to evaluate predicted defect regions. The archive used in this project supplies one eight-bit pattern set per wafer. Our internal responses and intervention maps are therefore assessed against the model’s calculations. Their agreement with physical defect boundaries remains unmeasured.",left,y)
pdf.save()
