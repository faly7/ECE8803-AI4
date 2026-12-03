import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT.parent / "semester_project_pilots/.install-tmp/expanded-study/final-paper"
BUILD.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"
read = lambda name: json.loads((RESULTS / name).read_text())
evaluation = read("expanded_mps/evaluation.json")
audit = read("expanded_split_audit.json")
mean = lambda values: sum(values) / len(values)
coordinates = {}
point_labels = []
for method, color in (("baseline_10", "gtink"), ("ranked50", "gtgold")):
    points = evaluation["operating_points"][method]["10"]
    coordinates[method] = " ".join(f"({100 * row['normal_flags']:.9f},{100 * row['identified']:.9f})" for row in points.values())
    for target, row in points.items():
        point_labels.append(r"\node[font=\tiny,text=" + color + r",anchor=south west] at (axis cs:"
                            + f"{100 * row['normal_flags']:.9f},{100 * row['identified']:.9f}" + ") {"
                            + f"{100 * float(target):.0f}" + r"\%};")
forest = evaluation["feature_baseline"]["ensembles"]["10"]["test_calibrated"]
forest_coordinate = f"({100 * forest['normal_flags']:.9f},{100 * forest['identified']:.9f})"

names = {"baseline_10": "Source, 10 epochs", "source_long": "Source, longer training",
         "combined_full": "Joint, full target labels", "combined_observed": "Joint, observed labels",
         "observed50": "Observed fine-tuning", "ranked50": "Ranked fine-tuning", "feature_forest": "Expanded feature forest"}
rows = []
for method in ("baseline_10", "source_long", "feature_forest", "combined_full", "combined_observed", "observed50", "ranked50"):
    runs = list((evaluation["feature_baseline"]["runs"] if method == "feature_forest" else evaluation["runs"][method]).values())
    values = [100 * mean([r["test_calibrated"][k] for r in runs]) for k in ("identified", "normal_flags")]
    values.append(100 * mean([r["source"]["four"]["exact"] for r in runs]))
    cells = [names[method], *[f"{x:.1f}" for x in values]]
    if method == "ranked50":
        cells = [r"\textbf{" + x + "}" for x in cells]
    rows.append(" & ".join(cells) + r" \\")
individual_table = "\n".join(rows)
ensemble_rows = []
for label, item in (("Ten feature forests", evaluation["feature_baseline"]["ensembles"]["10"]),
                    ("Five adapted CNNs", evaluation["ensembles"]["ranked50"]["5"]),
                    ("Ten adapted CNNs", evaluation["ensembles"]["ranked50"]["10"])):
    values = [100 * item["test_calibrated"][k] for k in ("identified", "normal_flags")]
    values.append(100 * item["source"]["four"]["exact"])
    ensemble_rows.append(" & ".join([label, *[f"{x:.1f}" for x in values]]) + r" \\")
split_rows = [" & ".join([name.title(), *[f"{item[k]:,}" for k in ("rows", "lots", "groups")]]) + r" \\"
              for name, item in audit["partitions"].items()]

TEX = r"""\documentclass[conference,letterpaper,10pt]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage{graphicx,booktabs,amsmath,flushend,pgfplots,microtype}
\pgfplotsset{compat=1.18}
\definecolor{gtink}{HTML}{051E39}
\definecolor{gtgold}{HTML}{B39051}
\definecolor{gtteal}{HTML}{64858E}
\usepackage[hidelinks]{hyperref}
\graphicspath{{@FIGURES@/}}
\hypersetup{pdftitle={Selective Review of Wafer Maps under Dataset Shift},pdfauthor={Fahd Aly},pdfsubject={ECE 8803-AI4 final paper}}
\begin{document}
\title{Selective Review of Wafer Maps under Dataset Shift}
\author{\IEEEauthorblockN{Fahd Aly}
\IEEEauthorblockA{School of Electrical and Computer Engineering\\Georgia Institute of Technology\\ECE 8803-AI4: AI for Semiconductor Process Technology and Digital Twins}}
\maketitle
\begin{abstract}
Wafer inspection requires recognizing complete defect combinations while limiting manual review. We study confident omissions on MixedWM38 and transfer to additional WM-811K lots. Calibration leaves 27 fewer accepted maps with a missed pattern at equal review workload, but a forest recovers only four of 800 combinations excluded from training. We then compare additional-data training and source-preserving fine-tuning over ten seeds, accounting for complete source labels and single-category target annotations. On 27,104 reserved target maps, the selected ten-model ensemble correctly flags and identifies 87.3\% of defective wafers versus 78.2\% for an expanded-data forest; normal flag rates are 9.8\% and 9.3\%. Ranking improves mean identification by 5.46 percentage points over matched observed-label fine-tuning. Complete recovery on a separate source development cohort reaches 74.2\%. Scratch identification remains 42.2\%, showing why aggregate performance alone is insufficient for inspection decisions.
\end{abstract}
\begin{IEEEkeywords}
wafer maps, defect recognition, domain adaptation, selective review, partial labels
\end{IEEEkeywords}

\section{Problem Statement}
Electrical testing produces a map of passing and failing dies at known wafer positions. Several defect patterns can occur together. Recognizing a central cluster while missing a scratch gives an incomplete diagnosis even if most label decisions are correct. An inspection engineer also has limited review capacity: sending more maps to review can reduce automatic escapes while increasing workload and unnecessary alarms. The relevant objective therefore combines defect recovery with the number and type of maps referred.

We examine two decisions. The original study allocates a fixed number of review slots to predictions of complete eight-label sets. Its endpoint counts accepted maps that omit at least one true pattern, per 1,000 incoming maps. The expanded study flags target wafers at an alarm threshold calibrated on normal wafers and asks whether the highest-scoring label matches the reference. A flag can identify a likely defect without naming its category correctly, so we report both events separately.

The research question is whether additional production maps improve this decision under dataset shift while retaining recognition of source mixtures. MixedWM38 supports complete multi-label learning; WM-811K provides one reference category per map. Treating every unlisted target category as absent may impose incorrect supervision. We compare this assumption with observed-label learning, and test a ranking term that encourages the annotated category to outrank alternatives. Source-validation performance constrains checkpoint selection.

Wang \emph{et al.} introduced deformable convolutions for mixed defects~\cite{wang}; Wu \emph{et al.} established large-scale wafer-map features and WM-811K~\cite{wu}. Partial-label learning~\cite{durand} and representation learning with unlabeled wafer maps~\cite{kahng} motivate accounting for annotation and source differences. We use these established techniques in a controlled inspection study with matched baselines, retained-source checks, and independent target lots. The common test split lets us attribute changes to the added data, target supervision and adaptation strategy.

\section{Dataset}
\subsection{Sources and annotations}
MixedWM38~\cite{wang,mixedrelease} contains 38,015 maps at $52\times52$ resolution across 38 normal, single-pattern and mixed-pattern categories. Codes 0, 1 and 2 denote outside-wafer, passing and failing dies. The eight binary labels are Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Scratch and Random. The release combines measured and generated examples without identifying each row's origin. We exclude 105 maps with undocumented values and 1,020 redundant maps under exact rotations and reflections, leaving 36,890 representatives. The frozen study uses 23,512 training, 3,000 confidence-fit, 3,000 policy and 7,378 final-test maps. Lot and synthetic-parent identifiers are unavailable.

WM-811K~\cite{wu,wmrelease} contains 811,457 maps; 172,950 have normal or named-pattern annotations. We use the annotated maps and retain lot identifiers. The 638,507 unannotated maps do not enter training. Archive hashes and conversion records accompany the code. The complete archive conversion reproduces all 25,956 previously inspected course maps, labels and lot IDs exactly. We exclude every linked lot group connected to those maps before allocating the expanded partitions.

\begin{figure*}[t]
\centering
\includegraphics[width=0.94\textwidth]{case_plate.png}
\caption{MixedWM38 row 7823. The withheld-mixture forest omits Scratch but estimates 99.6\% whole-set correctness. The highlighted strip maximizes the weakest failure fraction among its three segments (8/9, 17/22 and 4/5). It overlaps an edge band. These are recorded die states and computed statistics, without a pixel-level defect reference.}
\label{fig:case}
\end{figure*}

\subsection{Preparation and independent partitions}
The verified target conversion transposes native maps and maps them to $64\times64$ using the course binning rule: maximum pooling if both native dimensions are at least 64, otherwise nearest-origin sampling. Center sampling then produces $52\times52$ maps. The CNN averages tested and failed masks within $2\times2$ cells. We hash this exact two-channel representation under all eight square symmetries. Lots sharing an identical input form one group. This excludes 28 conflicting rows, 3,248 redundancies, and 34,319 representatives connected to previously inspected lot components. No input matches a MixedWM38 representative. The retained 135,355 representatives occupy 8,593 lots and 8,584 linked groups.

\begin{table}[t]
\caption{Expanded WM-811K partitions}
\label{tab:splits}
\centering
\begin{tabular}{lrrr}
\toprule
Partition & Maps & Lots & Linked groups \\
\midrule
@SPLIT_ROWS@
\bottomrule
\end{tabular}
\end{table}

Stratified five-fold group allocation uses seed 8850: fold 0 is test, fold 1 calibration, and folds 2--4 form the modeling pool. A second five-fold group split, seed 8851, allocates validation within that pool (Table~\ref{tab:splits}). No linked group crosses partitions. Target calibration uses 22,859 normal maps; the new test contains 4,219 annotated defective and 22,885 normal maps. Source adaptation training uses 15,614 maps with at most three patterns. Source validation contains 2,676 maps after removing four-pattern cases and input matches to source training. The previously explored 651 four-pattern and 5,349 other source maps remain development assessments. The original 7,378-map final test is not scored in the expansion.

\section{Model}
\subsection{Engineering and statistical references}
The original engineering reference constructs spatial failure templates from normal and single-pattern maps. Logistic regression uses 38 features: failure fraction, spatial moments, radial and angular profiles, and a $4\times4$ grid. Forests use these features with or without 64 additional $8\times8$ local failure fractions. Both forests have 200 trees. An independent-output control uses eight forests with 25 trees per label, matching the total tree count. The expanded feature baseline uses the same source/target training partitions as the neural study, with complete source labels, target normals as negatives, and named target maps included only for their observed label. It uses 25 trees per label and balanced class weights.

For original multi-label scores $p_j$, labels are present when $p_j>0.5$. Raw confidence is $\min_j\max(p_j,1-p_j)$. A logistic calibrator predicts whole-set correctness from the three weakest label certainties, their mean, their log-product, and the predicted label count. Separate policy maps fix its operating cutoff. This whole-set confidence differs from the target alarm threshold below.

\subsection{Image model and annotation-aware adaptation}
The compact CNN has 31,304 parameters. Two input channels encode tested and failed fractions on a $26\times26$ grid. Convolutions use 12, 24 and 32 channels, with $5\times5$, $3\times3$ and $3\times3$ kernels, batch normalization and ReLU. Two max-pooling stages produce $6\times6$ final activations. A $3\times3$ adaptive-average grid and each channel's maximum form a 320-element vector; a 64-unit hidden layer predicts eight logits.

Source rows and target normals use mean eight-label binary cross-entropy (BCE). For a target map annotated with category $y$, observed-label supervision uses only its positive-label BCE. The selected ranked alternative, for logits $z$, is
\begin{equation}
\ell_{\mathrm{named}}(z,y)=\tfrac12\log(1+e^{-z_y})+\tfrac16\mathrm{CE}(z,y).
\end{equation}
The cross-entropy (CE) term favors the named category without adding seven separate negative BCE targets. Dividing CE by three before averaging it with positive BCE matches their initial uniform-score scales, since $\log 8=3\log 2$. WM-811K's single reference category guides the ranking term; it does not establish the complete pattern set.

Fine-tuning starts from each seed's ten-epoch source CNN. Each selected-recipe epoch uses all 15,614 source maps and 15,614 target draws. Target draws are half normal; the other half uniformly samples defect categories and then maps. AdamW uses learning rate $5\times10^{-4}$, weight decay $10^{-4}$ and batches of 128. We fit 10--50 epochs with patience eight. Checkpoints maximize target-validation identification at the nominal 10\% normal-alarm target, subject to source-validation exact recovery remaining within two percentage points of that seed's initial value. Balanced validation loss breaks ties; epoch zero remains an eligible fallback.

Four core conditions compare ten source epochs, longer source training, joint training with assumed-complete target labels, and joint training with observed target labels. Core expanded training uses learning rate 0.002 and selects by balanced validation loss. Five fine-tuning recipes screen observed-label loss at 50\%, 75\% and 87.5\% source shares, and ranked loss at 50\% and 75\%. The best observed and ranked recipes continue from three to ten seeds (8811--8820). All 69 GPU fits and ten feature-forest fits finish before new-test scoring. Candidate selection uses validation only.

\subsection{Alarm calibration and review decisions}
For maximum label score $s(x)=\max_jp_j(x)$, a map is flagged when $s(x)>\tau_\alpha$. With $n$ normal calibration scores in ascending order, we choose
\begin{equation}
\tau_\alpha=s_{(\min[n,\lceil(1-\alpha)(n+1)\rceil])}.
\end{equation}
The primary target is $\alpha=0.10$; 0.01, 0.05 and 0.20 are secondary predeclared targets. A correct identification requires both a flag and $\arg\max_jp_j=y$. We average label probabilities equally for five- and ten-member ensembles and calibrate each ensemble separately. A calibration target does not guarantee the same normal flag rate after distribution shift.

\section{Evaluation and Results}
\subsection{Frozen study and failed interventions}
On 7,378 frozen source-test maps, adding local features improves exact label-set accuracy from 75.9\% to 79.6\% (5,874 correct), with macro-F1 0.934. At the matched 20\% review quota, calibrated confidence leaves 467 accepted maps with an omitted pattern versus 494 for raw confidence. The reduction is 3.66 maps per 1,000 inputs (paired 95\% interval 0.81--6.24). A matched 800-map stress test is much harder: a forest trained without four-pattern mixtures recovers only four complete sets, versus 642 when training includes these mixtures. A high confidence score can therefore accompany an omission under combination shift (Fig.~\ref{fig:case}).

The development analysis recovers 243 of 651 unfamiliar mixtures with independent detectors, compared with three for the joint forest, and retains 227 at matched total tree count. Across three seeds, synthetic composition yields 25.9\% recovery versus 28.0\% after matched resampling (difference $-2.10$ points, interval $-4.30$--0.05). Density-matched spatial thinning reaches 20.0\%, still below 38.2\% on original data. A source-only CNN reaches 55.5\%, but raises external normal flags to 24.8\% at the fixed 0.5 cutoff, versus 11.4\% for the forest. These failures motivate adaptation with explicit source retention and separate alarm calibration.

\subsection{Additional lots, matched losses and ensembles}
Table~\ref{tab:individual} reports means of individual fits across ten seeds. Longer source training alone identifies 16.4\% of new-lot defects. Additional target data raises identification to 77.3--77.7\%; ranked fine-tuning reaches 83.6\%. Versus matched observed-label fine-tuning, ranking adds 5.46 identification points (95\% interval 4.66--6.34), changes normal flags by $-0.07$ points ($-0.21$--0.07), and adds 1.27 source four-pattern recovery points. The gains isolate the loss change after data and source share are matched.

\begin{table}[t]
\caption{Individual fits: ten-seed means (\%)}
\label{tab:individual}
\centering
\begin{tabular}{lrrr}
\toprule
Method & Identified & Normal flags & Source four \\
\midrule
@INDIVIDUAL_ROWS@
\bottomrule
\end{tabular}
\par\smallskip
\footnotesize Target identification requires a flag and the correct named category at a nominal 10\% normal-alarm target. Source four denotes complete recovery on 651 development mixtures at the fixed 0.5 label threshold.
\end{table}

The selected recipe also passes the predefined improvement rule against the source-only baseline: identification gains at least five points with a positive lower interval bound, the upper bound on added normal flags stays below two points, and source four-pattern and other-map accuracy lose at most two points. Its observed mean gains are 72.78 identification points (70.53--75.06), 0.87 normal-flag points ($-0.16$--1.89), 8.33 source four-pattern points and 1.65 other-source points. These intervals resample 1,710 linked target-test groups 2,000 times (seed 8852), after averaging paired seed outcomes. They condition on fitted seeds and calibration cutoffs, rather than estimating all training or calibration variability.

\begin{table}[t]
\caption{Probability ensembles: reserved target test and source development (\%)}
\label{tab:ensemble}
\centering
\begin{tabular}{lrrr}
\toprule
Ensemble & Identified & Normal flags & Source four \\
\midrule
@ENSEMBLE_ROWS@
\bottomrule
\end{tabular}
\end{table}

The ten-model adapted ensemble correctly flags and names 3,682 of 4,219 target defects, 384 more than ten feature forests (Table~\ref{tab:ensemble}). The secondary paired gain is 9.10 points (7.71--10.66), with 111 additional normal flags: $+0.49$ points ($-0.26$--1.18). It recovers all four labels on 483 of 651 source mixtures (74.2\%) and 96.7\% of the other source maps. Ten versus five adapted models adds 46 identified defects and 21 complete source mixtures. More models are not universally beneficial: the source-only ten-model ensemble identifies fewer target defects than its five-model counterpart.

\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\columnwidth,height=1.9in,xmin=0,xmax=23,ymin=0,ymax=100,
font=\footnotesize,tick label style={font=\scriptsize},xlabel={Normal wafers flagged (\%)},
ylabel={Defects flagged and named (\%)},axis lines=left,grid=major,grid style={gray!15},
legend style={draw=none,font=\scriptsize,at={(0.98,0.57)},anchor=east},
legend cell align=left]
\addplot[color=gtink,mark=*,mark size=1.3pt,thick] coordinates {@BASELINE_COORDS@};
\addlegendentry{Source ensemble}
\addplot[color=gtgold,mark=*,mark size=1.3pt,thick] coordinates {@ADAPTED_COORDS@};
\addlegendentry{Adapted ensemble}
\addplot[color=gtteal,only marks,mark=diamond*,mark size=2pt] coordinates {@FOREST_COORD@};
\addlegendentry{Forest (10\% target)}
@POINT_LABELS@
\end{axis}
\end{tikzpicture}
\caption{Ten-model ensemble operating points on reserved WM-811K lots. Labels denote the normal-alarm targets fitted on separate calibration lots. The forest marker uses its 10\% target. Source and adapted ensembles use the same new test.}
\label{fig:operating}
\end{figure}

\subsection{Workload and failure cases}
At the primary cutoff, the selected ensemble flags 96.9\% of defective maps and 9.8\% of normal maps; 23.3\% of all test maps enter review. At the secondary 5\% target, it flags 94.5\% of defects and correctly identifies 85.5\%, with 4.8\% normal flags and 18.8\% total review (Fig.~\ref{fig:operating}). Those denominators matter: the normal-alarm target is neither the fraction of all maps reviewed nor the probability that a flagged wafer is defective.

The primary nine-category decision has macro-F1 0.724. Scratch is the main residual weakness. Among 192 annotated Scratch maps, only 42.2\% are flagged and correctly named, although 64.1\% include Scratch above the alarm cutoff and 76.0\% flag as some defect. Near-full reaches 100\% identification on just 23 cases. These supports limit broad claims. Inspected final-layer activations and controlled edits show sensitivity to surrounding failures, but no pixel-level reference regions are available for validating defect localization. No further training or selection used these new-test failures.

\section{Discussion and Conclusion}
The main improvement comes from additional annotated target lots. Ranking then improves identification over matched fine-tuning while the source-validation constraint limits forgetting. Synthetic mixtures and longer source training alone perform worse on important endpoints, demonstrating why more data or optimization steps need controlled tests. The original fixed-workload result and the expanded target-alarm result address different decisions and should not be combined into a single accuracy claim.

Engineering impact is measured through misses, alarms and review counts. For example, the 5\% operating point refers about 188 of every 1,000 benchmark maps while detecting 94.5\% of their annotated defects. Actual reviewer time, corrective actions, yield and monetary savings were not measured. A production assessment needs fresh fab conditions, natural prevalence and reviewer outcomes. Exact-input grouping cannot eliminate all near-duplicates; source synthetic parentage is unknown, and target single labels do not certify every predicted pattern.

The accompanying notebook reproduces the splits, baselines and final evaluation. Saved checkpoints, hashes and prediction arrays support CPU evaluation; the compact Gradio implementation exposes the selected ensemble's four alarm targets and the original forest policy. Eighteen notebook cells execute in a fresh kernel and 32 tests pass. Online publication remains separate from this local implementation. Established losses, controlled source retention and independent target lots together provide a practical basis for more reliable wafer review, with Scratch robustness still unresolved.

\section*{Acknowledgment}
Codex assisted with implementation, experimental execution, drafting and validation.

\begin{thebibliography}{6}
\bibitem{wang} J. Wang, C. Xu, Z. Yang, J. Zhang, and X. Li, ``Deformable convolutional networks for efficient mixed-type wafer defect pattern recognition,'' \emph{IEEE Trans. Semicond. Manuf.}, vol. 33, no. 4, pp. 587--596, 2020, doi: 10.1109/TSM.2020.3020985.
\bibitem{wu} M.-J. Wu, J.-S. R. Jang, and J.-L. Chen, ``Wafer map failure pattern recognition and similarity ranking for large-scale data sets,'' \emph{IEEE Trans. Semicond. Manuf.}, vol. 28, no. 1, pp. 1--12, 2015, doi: 10.1109/TSM.2014.2364237.
\bibitem{durand} T. Durand, N. Mehrasa, and G. Mori, ``Learning a deep ConvNet for multi-label classification with partial labels,'' in \emph{Proc. IEEE/CVF CVPR}, 2019, pp. 647--657.
\bibitem{kahng} H. Kahng and S. B. Kim, ``Self-supervised representation learning for wafer bin map defect pattern classification,'' \emph{IEEE Trans. Semicond. Manuf.}, vol. 34, no. 1, pp. 74--86, 2021, doi: 10.1109/TSM.2020.3038165.
\bibitem{mixedrelease} J. Wang, ``WaferMap dataset: MixedWM38.'' [Online]. Available: \url{https://github.com/Junliangwangdhu/WaferMap}
\bibitem{wmrelease} ``WM-811K wafer map,'' public archive. [Online]. Available: \url{https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map}
\end{thebibliography}
\end{document}
"""

tex = (TEX.replace("@FIGURES@", RESULTS.as_posix()).replace("@SPLIT_ROWS@", "\n".join(split_rows))
       .replace("@INDIVIDUAL_ROWS@", individual_table).replace("@ENSEMBLE_ROWS@", "\n".join(ensemble_rows))
       .replace("@BASELINE_COORDS@", coordinates["baseline_10"]).replace("@ADAPTED_COORDS@", coordinates["ranked50"])
       .replace("@FOREST_COORD@", forest_coordinate).replace("@POINT_LABELS@", "\n".join(point_labels)))
source = BUILD / "Final_Paper.tex"
source.write_text(tex)
for _ in range(2):
    run = subprocess.run(["/Library/TeX/texbin/pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                          "-no-shell-escape", f"-output-directory={BUILD}", str(source)],
                         cwd=ROOT, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stdout[-5000:] + run.stderr[-1000:])
log = (BUILD / "Final_Paper.log").read_text()
problems = [line for line in log.splitlines() if any(word in line for word in
            ("Overfull", "LaTeX Warning: Reference", "LaTeX Warning: Citation", "undefined references", "undefined citations"))]
if problems:
    raise ValueError("\n".join(problems))
summary = re.search(r"Output written on .*?\((\d+)\s+pages?,", log, re.S)
if summary is None or int(summary[1]) != 4:
    raise ValueError("The final paper must contain exactly four pages, including references.")
target = ROOT / "deliverables/Final_Paper.pdf"
shutil.copyfile(BUILD / "Final_Paper.pdf", target)
receipt = dict(pdf_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
               builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               evaluation_sha256=hashlib.sha256((RESULTS / "expanded_mps/evaluation.json").read_bytes()).hexdigest(),
               split_sha256=hashlib.sha256((ROOT / "protocol/expanded_splits.npz").read_bytes()).hexdigest(),
               format="IEEEtran conference, US letter, 10pt, two columns", pages=int(summary[1]), build_problems=problems,
               figure_sources=dict(mixed_example_row=7823,case_figure="results/case_plate.png",
                                   results="results/expanded_mps/evaluation.json"))
(BUILD / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
