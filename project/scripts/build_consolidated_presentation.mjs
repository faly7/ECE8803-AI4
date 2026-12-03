import fs from "node:fs/promises";
import path from "node:path";
import {createRequire} from "node:module";
import {fileURLToPath,pathToFileURL} from "node:url";

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),"..");
const entry=createRequire(import.meta.url).resolve("@oai/artifact-tool",{paths:[process.env.RUNTIME_NODE_MODULES||root]});
const {Presentation,PresentationFile}=await import(pathToFileURL(entry).href);
const skill="/Users/fahdaly/.codex/plugins/cache/openai-primary-runtime/presentations/26.1201.11735/skills/presentations";
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(path.join(skill,"container_tools/native_layout_slots.mjs")).href);
const {makeSpeakerNotesParagraphs}=await import(pathToFileURL(path.join(skill,"container_tools/artifact_tool_utils.mjs")).href);
const read=async name=>JSON.parse(await fs.readFile(path.join(root,"results",name),"utf8"));
const [expanded,composition,visual]=await Promise.all([read("expanded_mps/evaluation.json"),read("composition.json"),read("visual_evidence.json")]);
const N="#051E39",G="#B39051",D="#725C34",W="#FFFFFF",S="#43525F",P="#F9F6E5",L="#D8DFE1";
const font="Arial",serif="Georgia";
const pres=Presentation.create({slideSize:{width:1280,height:720}});
const source="Wang et al., MixedWM38, IEEE TSM (2020), https://doi.org/10.1109/TSM.2020.3020985; authors' data release: https://github.com/Junliangwangdhu/WaferMap.";
const wm="Wu et al., WM-811K, IEEE TSM (2015), https://doi.org/10.1109/TSM.2014.2364237.";
const primary="protocol/PROTOCOL.md; results/metrics.json and results/predictions.npz.";
const extension="protocol/EXPANSION.md; protocol/OVERNIGHT_REFINEMENT.md; protocol/EXPANSION_SELECTION.md; results/expanded_mps/evaluation.json.";
const outline=[];
const images=[];

function rect(scope,color,x,y,w,h){return scope.shapes.add({geometry:"rect",position:{left:x,top:y,width:w,height:h},fill:color,line:{style:"solid",fill:"none",width:0}});}
function text(scope,str,x,y,w,h,pt=20,color=N,bold=false,role="Body",family=font){
  const z=scope.shapes.add({name:role,geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{style:"solid",fill:"none",width:0}});
  z.text=String(str);z.text.style={typeface:family,fontSize:`${pt}pt`,color,bold,insets:0,wrap:"square",verticalAlignment:"top"};
  return z;
}
const master=pres.masters.add("GT research body");
master.background.fill=W;
rect(master,N,0,0,1280,116);
rect(master,G,53,97,135,3);
text(master,"Fahd Aly, ECE 8803-AI4",53,682,900,23,11,S);
addSlideNumber(master,{position:{left:1177,top:682,width:44,height:23},style:{typeface:font,fontSize:"11pt",color:S,insets:0,alignment:"right"}});
const layout=pres.layouts.add("GT figure-led research");layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:"Title",type:"title",index:0,position:{left:51,top:27,width:1180,height:68},style:{typeface:font,fontSize:"32pt",bold:true,color:W,insets:0,wrap:"none",verticalAlignment:"top"}});
function slide(title,oldSlides=[]){
  if(title.endsWith(".")||title.includes("\n"))throw new Error("Use a single-line title without a trailing period.");
  const s=pres.slides.add({layoutId:layout.id});fillLayoutSlot(s,titleSlot,title);
  outline.push({slide:pres.slides.items.length,title,original_slides:oldSlides});return s;
}
async function fig(s,name,x,y,w,h,alt){
  s.images.add({blob:new Uint8Array(await fs.readFile(path.join(root,"results",name))),contentType:"image/png",fit:"contain",alt,position:{left:x,top:y,width:w,height:h}});
  images.push({slide:pres.slides.items.length,file:`results/${name}`});
}
function notes(s,cues,sources=[]){s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:Array.isArray(cues)?cues:[cues],sources});}
function table(s,values,x,y,widths,rowHeight,pt=18.5){
  const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:widths.reduce((a,b)=>a+b),height:rowHeight*values.length,columnWidths:widths,values});
  t.borders.assign({style:"solid",fill:L,width:0.7});
  for(let i=0;i<values.length;i++)for(let j=0;j<values[0].length;j++){
    const c=t.getCell(i,j);c.fill=i===0?N:(i%2?P:W);
    c.text.style={typeface:font,fontSize:`${pt}pt`,bold:i===0,color:i===0?W:N,alignment:j===0?"left":"right",verticalAlignment:"middle"};
  }
  return t;
}
const pct=x=>(100*x).toFixed(1)+"%";

{
  const s=pres.slides.add();s.background.fill=N;outline.push({slide:1,title:"Recognizing mixed wafer defects",original_slides:[1]});
  rect(s,G,61,118,101,5);
  text(s,"Recognizing mixed\nwafer defects",56,167,785,160,42.5,W,true,"Title",serif);
  text(s,"Which wafer maps should an inspection engineer review?",62,357,710,108,23,W);
  text(s,"Fahd Aly",63,557,600,45,19.5,G,true);
  text(s,"ECE 8803-AI4, Georgia Institute of Technology",63,610,755,40,15.5,W);
  await fig(s,"example-map.png",850,157,341,341,"MixedWM38 electrical die map 7823");
  text(s,"Electrical test map 7823",851,518,350,34,13.5,W);
  notes(s,["A wafer can contain several defect patterns. The study asks when a model misses part of that combination and how much review is needed to catch those errors.","The release combines measured and generated maps and does not identify the origin of this individual row."],[source]);
}
{
  const s=slide("The inspection problem",[3,4,6,12]);
  await fig(s,"inspection_sequence.png",55,153,1170,382,"Probe tips touch gold contact pads; a recorded die map and its numeric crop show electrical test outcomes");
  text(s,"A correct diagnosis needs the full defect set. Manual review has a limited budget.",63,560,1146,75,22,N);
  text(s,"0 outside wafer     1 passing die     2 failing die",64,642,1135,26,14,S);
  notes(s,["The gold rectangles are contact pads on a die. Probe tips touch them and electrical testing gives a result at that wafer position.","A correct Center label does not compensate for a missed Scratch label on the same wafer. We count accepted maps with any omitted true pattern, then test transfer at calibrated normal-alarm targets.","The schematic is illustrative; the recorded map and crop use archived row 7823."],[source,primary,"wafer_review/talk_figures.py; results/inspection_sequence.png"]);
}
{
  const s=slide("Data and annotation schemes",[5,7,32,33]);
  text(s,"38,015 MixedWM38 maps and 172,950 annotated WM-811K maps",61,140,1160,46,21,N,true);
  await fig(s,"training_labels.png",51,187,1178,398,"Actual source and target training maps with complete source labels and observed target labels");
  text(s,"New test: 27,104 maps from 1,713 lots. Previously inspected lot groups are excluded.",62,600,1150,65,19.5,N);
  notes(s,["MixedWM38 gives a complete eight-label set. WM-811K gives a normal reference or one named category. A named target confirms one positive; treating all seven alternatives as absent is an assumption.","The expanded split contains 64,939 training, 16,233 validation, 27,079 calibration and 27,104 test maps. No duplicate-linked lot group crosses these partitions. The test contains 4,219 defective and 22,885 normal maps.","The conversion reproduces all 25,956 course-subset maps, labels and lots. Every linked group touching that previously inspected subset is excluded. The 638,507 unannotated maps are unused.","Source adaptation training uses 15,614 maps and source validation 2,676. The 651 four-pattern and 5,349 other source assessment maps remain development evidence. The original 7,378-map test is separate."],[source,wm,"results/expanded_data_audit.json; results/expanded_split_audit.json; protocol/expanded_splits.npz"]);
}
{
  const s=slide("Baselines and learned features",[8,9,10,11,21,34]);
  text(s,"Feature-based forest",62,153,690,46,23,N,true,"Panel heading");
  await fig(s,"density_landscape.png",43,216,724,324,"The same observed 8 by 8 failure fractions as a heatmap and 3D bar heights");
  text(s,"102 descriptors, including 64 local failure fractions. The outlined cell has 26 failures among 42 tested dies.",63,557,690,103,19,S);
  text(s,"Compact CNN",813,153,406,46,23,N,true,"Panel heading");
  const blocks=[["26 × 26 input, two channels",216,60],["Convolutions: 12, 24, 32 channels",313,64],["3 × 3 grid + channel maxima",414,64],["64 hidden units, eight logits",515,64]];
  for(let i=0;i<blocks.length;i++){
    const [label,y,h]=blocks[i];rect(s,i===3?P:"#EEF2F4",813,y,402,h);text(s,label,825,y+13,378,h-15,18.5,N,i===3);
    if(i<blocks.length-1)rect(s,G,1013,y+h+2,2,30);
  }
  text(s,"31,304 trainable parameters",816,609,400,38,17.5,D,true);
  notes(s,["The original engineering rule uses normal and single-pattern spatial templates. Logistic regression and 38-feature/102-feature forests provide statistical references.","The CNN starts with two tested/failed channels averaged within 2 by 2 cells. Kernel sizes are 5 by 5, 3 by 3 and 3 by 3; two max-pooling stages give final 6 by 6 activations. A 3 by 3 adaptive average grid plus channel maxima forms 320 features before the 64-unit head.","The 3D height is a failure statistic, not a physical surface height. Adding local forest features increased frozen-test exact recovery from 75.9% to 79.6%."],[primary,"wafer_review/model.py; wafer_review/image_model.py; results/talk_figure_sources.json"]);
}
{
  const s=slide("Confidence failed on unfamiliar mixtures",[13,14,15,16,17]);
  await fig(s,"case_plate.png",59,151,1162,399,"Archived row 7823, its strongest directional strip and recorded failing/tested counts");
  text(s,"Row 7823 misses Scratch at 99.6% estimated correctness.",63,562,1140,43,22,N,true);
  text(s,"Frozen stress test: 4 of 800 complete sets recovered with mixtures withheld, versus 642 when training includes them.",63,618,1140,49,18.5,S);
  notes(s,["This is the original frozen stress experiment. Both forests use the same training-set size. The familiar-mixture control recovers 642 of 800, while the withheld-mixture model recovers four.","The strip overlaps a visible edge band. Its segment failure counts are 8/9, 17/22 and 4/5, so alignment alone does not establish a Scratch location.","On familiar mixtures, confidence calibration leaves 27 fewer accepted missed-pattern maps at the same 20% review quota: 494 under raw confidence and 467 after calibration. The gain is 3.66 per 1,000 inputs, with paired 95% interval 0.81 to 6.24.","The later source development assessment has 651 four-pattern maps. Separate detectors recover 243 versus three for the joint base; the matched-total-tree control recovers 227. Those are different fits and a different cohort from this 800-map stress test."],[source,primary,"results/followup.json; results/plate_sources.json"]);
}
{
  const s=slide("Constructed mixtures did not improve recovery",[18,19,20]);
  await fig(s,"donor_plate.png",52,151,1177,350,"Recorded Center and Scratch donors, their synthetic union and an observed matched-label training map");
  const mean=method=>composition.runs.reduce((sum,row)=>sum+row.models[method].four.exact,0)/composition.runs.length;
  table(s,[["Training maps","Original","Resampled","Composed"],["Four-pattern recovery",pct(mean("original")),pct(mean("resampled")),pct(mean("composed"))]],62,517,[425,245,245,245],47,18.5);
  text(s,"Composition versus matched resampling: −2.10 pts (95% interval −4.30 to 0.05).",63,632,1150,32,17.5,S);
  notes(s,["The images show actual transformed donors and a recorded constructed map. Navy, gold and teal distinguish failures from the donors and their overlap. The observed pair is a separate training example.","Three seeds compare equal added label vectors and the same total tree budget. The constructed union raises mean failed-die density to 50.2%, versus 32.5% after resampling.","Matching the density by spatial thinning reaches 20.0% recovery, compared with 17.2% for random thinning. Both remain below 38.2% on the original training maps. More synthetic samples did not improve this endpoint."],[source,"protocol/COMPOSITION.md; protocol/LITERATURE.md; results/composition.json; results/literature.json; results/plate_sources.json"]);
}
{
  const s=slide("Adaptation with source retention",[30,33,34]);
  text(s,"Named target loss = ½ positive BCE + ⅙ cross-entropy",62,147,1150,50,23,N,true);
  await fig(s,"adaptation_curves.png",53,216,1173,332,"Ten validation trajectories with selected checkpoints and a source-validation retention floor");
  text(s,"Select checkpoints on validation. Source exact accuracy must be no more than two points below its starting value.",63,580,1146,76,20,N);
  notes(s,["A named target uses the displayed loss. Source rows and target normals use mean eight-label binary cross-entropy. The CE term encourages the known reference category to outrank alternatives without adding seven separate negative BCE targets.","The selected recipe starts from the ten-epoch source CNN and uses 15,614 source maps plus 15,614 target draws per epoch. Half the target draws are normal; the others sample defect categories uniformly.","Five recipes screen on three seeds. The best observed and ranked recipes continue to ten seeds. Together with four ten-seed core arms, all 69 GPU fits complete before the new target test is scored.","AdamW uses learning rate 0.0005, weight decay 0.0001 and batches of 128. Training runs 10 to 50 epochs with patience eight. The floor applies to selected checkpoints, not every intermediate epoch."],[extension,"wafer_review/adaptation.py; results/adaptation/confirmation_complete.json","Durand et al., Learning a Deep ConvNet for Multi-Label Classification With Partial Labels, CVPR 2019, https://openaccess.thecvf.com/content_CVPR_2019/html/Durand_Learning_a_Deep_ConvNet_for_Multi-Label_Classification_With_Partial_Labels_CVPR_2019_paper.html"]);
}
{
  const s=slide("Additional lots and adaptation improve transfer",[28,29,35]);
  await fig(s,"expanded_performance.png",35,145,1205,441,"Seven methods over ten seeds, with identification, normal flags and source four-pattern recovery");
  text(s,"Individual models on new target lots. Right panel: 651 source development maps.",63,592,1148,29,16,S);
  text(s,"Ranking adds 5.46 identification pts over matched fine-tuning (95% interval 4.66 to 6.34).",63,632,1148,34,18.5,N);
  notes(s,["Identification requires both a flag and the correct top-ranked target category. Small points are individual runs; large points are their means. These are not ensemble results.","Longer source training alone identifies 16.4% of target defects. Additional target data reaches 77.3% to 77.7%, and ranked fine-tuning reaches 83.6%. The matched ranking comparison changes normal flags by -0.07 points, with interval -0.21 to 0.07.","Intervals resample 1,710 linked test groups 2,000 times after averaging seed outcomes. They condition on these fitted models and calibration thresholds.","Source four-pattern accuracy uses 651 development maps. The source-only three-seed CNN result of 55.5% is historical and differs from this ten-seed comparison. Candidate selection used validation rather than these final outcomes."],[extension,"results/expanded_figure_values.json; results/expanded_mps/prediction_manifest.json"]);
}
{
  const s=slide("Final ensembles on reserved lots",[36]);
  const forest=expanded.feature_baseline.ensembles["10"],cnn=expanded.ensembles.ranked50["10"];
  text(s,"Identification among 4,219 annotated defective target maps",62,143,1148,28,16,S);
  s.charts.add("bar",{position:{left:49,top:169,width:702,height:383},title:"Correctly flagged and named (%)",titleTextStyle:{typeface:font,fontSize:"18pt",fill:N},categories:["Feature forest","Adapted CNN"],series:[{name:"Identified defective wafers (%)",values:[forest,cnn].map(x=>+(100*x.test_calibrated.identified).toFixed(1)),fill:N}],hasLegend:false,barOptions:{direction:"column",grouping:"clustered",gapWidth:75},dataLabels:{showValue:true,position:"outEnd",textStyle:{typeface:font,fontSize:"19pt",fill:N}},xAxis:{textStyle:{typeface:font,fontSize:"17pt",fill:S}},yAxis:{min:0,max:100,textStyle:{typeface:font,fontSize:"12pt",fill:S},majorGridlines:{style:"solid",fill:L,width:1}}});
  table(s,[["Measure","Forest","CNN"],["Normal flags",pct(forest.test_calibrated.normal_flags),pct(cnn.test_calibrated.normal_flags)],["Source four exact",pct(forest.source.four.exact),pct(cnn.source.four.exact)]],773,235,[233,108,108],72,17.5);
  text(s,"Ten models in each ensemble. Source recovery uses 651 development maps.",776,482,442,89,18,S);
  text(s,"384 additional defective maps identified",62,575,1148,46,25,N,true);
  text(s,"Gain +9.10 pts (7.71 to 10.66). Normal flags +0.49 pts (−0.26 to 1.18).",63,633,1143,31,17.5,S);
  notes(s,["The adapted ensemble flags and correctly names 3,682 of 4,219 defective target maps. It flags 2,239 of 22,885 normal maps. The comparison uses each ensemble's separate nominal 10% normal-alarm cutoff.","The paired difference versus ten expanded-data forests is 384 additional identified defects and 111 additional normal flags. The displayed intervals use linked-lot resampling.","Complete source recovery is 483 of 651 four-pattern development maps. Other-source accuracy is 96.7%. The ten-versus-five adapted comparison adds 46 identified target defects and 21 complete source mixtures. Ensemble contrasts are secondary."],[extension,"protocol/EXPANSION_FOREST.md; protocol/EXPANSION_ENSEMBLES.md; results/expanded_mps/evaluation.json, ensembles and secondary_ensemble_contrasts"]);
}
{
  const s=slide("Alarm targets and review workload",[37]);
  await fig(s,"alarm_tradeoff.png",49,149,1177,415,"Measured operating curves of the source and adapted ten-model ensembles with the forest comparator");
  text(s,"At the 5% target: 85.5% correctly identified, 94.5% flagged as a defect. Normal flags are 4.8%, and total review is 18.8%.",62,594,1150,73,20,N);
  notes(s,["The primary target remains 10%. Targets of 1%, 5% and 20% were also declared before opening the test. Each threshold uses the separate normal calibration maps.","The 5% target refers about 188 of every 1,000 benchmark maps while flagging 94.5% of annotated defects. Its 85.5% identification rate additionally requires the correct named category.","Normal flags use normal maps as the denominator. Total review uses all maps. Calibration targets do not guarantee these rates under arbitrary future shifts. Reviewer time and economic savings were not measured."],[extension,"protocol/EXPANSION_OPERATING_POINTS.md; results/expanded_mps/evaluation.json, operating_points"]);
}
{
  const s=slide("What the CNN responds to",[21,22,23]);
  text(s,"Source-only CNN, seed 8811",62,144,1148,39,18,S);
  await fig(s,"activation_plate.png",55,185,1160,413,"Two recorded development maps and actual activations at three convolutional resolutions");
  text(s,"Brightness shows relative activity within each panel. The final maps have 6 × 6 resolution.",63,623,1140,42,18.5,N);
  notes(s,["This retains the original activation-stage visual. Row 5001 is the lowest development ID on which the CNN corrects the forest's complete-set prediction; row 5044 is the lowest regression case.","On row 5001, the CNN recovers Scratch. On row 5044, it misses Center. Each stage shows the highest-mean filter for that map and uses its own peak normalization.","These are model responses. Their agreement with physical defect regions is unmeasured because the data do not provide pixel-level masks. Label-specific Grad-CAM and all twelve first-stage filters remain in the full deck and detailed report."],["protocol/IMAGE_MODEL.md; results/activation_sources.json; results/visual_evidence.json; results/image_predictions.npz",source]);
}
{
  const s=slide("A controlled edit changes the Center decision",[24,25]);
  await fig(s,"input_intervention.png",58,167,1162,375,"Original row 5044, a recorded edit to 22 failed dies and original/edited model scores");
  const edit=visual.largest_score_increases.find(x=>x.row===5044&&x.label==="Center");
  text(s,`Setting ${edit.failures_removed} failed dies to passing raises Center from ${pct(edit.original_score)} to ${pct(edit.edited_score)} on this artificial input.`,63,568,1149,78,21,N);
  notes(s,["Each of 64 map regions is edited separately by changing failed dies to passing. This example is the region giving the largest Center-score increase on row 5044.","The edit produces an artificial input with no new defect annotation. It shows that the fitted Center score depends on surrounding failures; it does not demonstrate a physical repair or a general causal mechanism.","All 128 interventions over the two original cases were independently reconstructed and checked against saved scores."],["results/visual_evidence.json; results/visual_evidence_arrays.npz; wafer_review/verify_visual_explanations.py","Zeiler and Fergus, Visualizing and Understanding Convolutional Networks, https://arxiv.org/abs/1311.2901"]);
}
{
  const s=slide("Actual responses before and after adaptation",[26,39]);
  await fig(s,"adapted_cases.png",47,153,1182,449,"Real target-test maps and final-layer responses before and after adaptation for seed 8811");
  text(s,"Seed 8811: corrected normal alarm and newly identified Scratch. Each panel uses its own peak.",62,624,1150,43,17.5,S);
  notes(s,["The normal example is the lowest original ID for a corrected source-model false alarm. The defective example is the lowest ID for a newly flagged and correctly named target defect.","Normal row 242264 changes its maximum score from 99.7% to 0.7%. Scratch row 134 changes from 0.9% to 57.6%. Each model uses its own calibrated cutoff.","These are individual seed-8811 responses, rather than a spatial explanation of the ten-model ensemble. Each panel shows its highest-mean final filter, normalized to its own maximum."],[extension,"results/adapted_case_sources.json; results/expanded_mps/prediction_manifest.json",wm]);
}
{
  const s=slide("Scratch remains the main weakness",[38]);
  await fig(s,"new_lot_confusion.png",33,144,800,509,"Row-normalized confusion matrix with all reference-class supports at the primary alarm cutoff");
  text(s,"192 Scratch maps",858,170,356,50,23,N,true,"Panel heading");
  text(s,"42.2% correctly flagged and named",858,259,354,95,23,D,true);
  text(s,"64.1% include Scratch above the alarm cutoff",858,388,354,106,20,S);
  text(s,"76.0% flag as any defect",858,532,354,74,20.5,N);
  notes(s,["The matrix uses the selected ten-model ensemble on 27,104 reserved target maps. A below-cutoff result goes to Normal; a flagged result uses the highest-scoring category. Primary nine-category macro-F1 is 0.724.","Scratch often confuses with Loc or stays below threshold. The 100% Near-full result has only 23 examples. These supports and the single reference category limit interpretation.","The model and thresholds were frozen before inspecting these failures. Further tuning on this test would make it development data; a fresh evaluation plan is needed for a new model study."],[extension,"results/expanded_mps/evaluation.json, ensembles.ranked50.10.test_calibrated.by_class"]);
}
{
  const s=slide("Demo and conclusions",[40]);
  await fig(s,"adapted_demo.png",42,147,743,498,"Actual tested Gradio output panel on a recorded held-out Edge-Ring map");
  text(s,"What improved",811,176,400,47,23,N,true,"Panel heading");
  text(s,"Additional lots improved transfer. Ranking added 5.46 identification points over matched fine-tuning.",811,243,400,152,20,S);
  text(s,"Next operational test",811,425,402,47,23,D,true,"Panel heading");
  text(s,"Fresh fab conditions, reviewer time, and targeted assessment of Scratch errors.",811,493,400,136,20,N);
  notes(s,["The working local demo exposes the selected ensemble's four normal-alarm targets and the original forest review rule. Benchmark examples use the lowest original test ID in each reference class. The displayed 100% Edge-Ring value is a score for this example, not overall accuracy.","The strongest supported contribution is the controlled comparison of annotation-aware adaptation and source retention, with quantified misses, normal alarms and workload. Production time or yield savings remain unmeasured.","The executed notebook, four-page IEEE paper and detailed report accompany the project. Online hosting and GitHub publication remain separate from the local implementation.","Codex assisted with implementation, experimental execution, drafting and validation."],[extension,"model/candidate_manifest.json; app.py; deliverables/Final_Paper.pdf",source,wm]);
}

if(pres.slides.items.length!==15)throw new Error("Expected fifteen slides including the cover.");
if(!process.argv[2])throw new Error("Pass the private draft PPTX path.");
await (await PresentationFile.exportPptx(pres)).save(path.resolve(process.argv[2]));
if(process.argv[3])await fs.writeFile(path.resolve(process.argv[3]),JSON.stringify({slides:outline,images},null,2)+"\n");
