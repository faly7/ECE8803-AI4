import fs from "node:fs/promises";
import path from "node:path";
import {createRequire} from "node:module";
import {fileURLToPath,pathToFileURL} from "node:url";
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),"..");
const entry=createRequire(import.meta.url).resolve("@oai/artifact-tool",{paths:[process.env.RUNTIME_NODE_MODULES||root]});
const {Presentation,PresentationFile}=await import(pathToFileURL(entry).href);
const read=async name=>JSON.parse(await fs.readFile(path.join(root,"results",name),"utf8"));
const m=await read("metrics.json"),f=await read("followup.json"),c=await read("composition.json"),g=await read("talk_figure_sources.json");
const visual=await read("visual_evidence.json");
const expanded=await read("expanded_mps/evaluation.json"),expandedAudit=await read("expanded_split_audit.json");
const pres=Presentation.create({slideSize:{width:1280,height:720}});
const N="#051E39",G="#B39051",D="#725C34",P="#F9F6E5",W="#FFFFFF",S="#43525F",L="#D8DFE1";
const font="Arial", face="Georgia";
const source="MixedWM38: Wang et al., IEEE TSM (2020), https://doi.org/10.1109/TSM.2020.3020985 and https://github.com/Junliangwangdhu/WaferMap.";
const primary="Frozen protocol and results: protocol/PROTOCOL.md and results/metrics.json.";
const follow="Development and transfer: protocol/FOLLOWUP.md and results/followup.json.";
const extension="Augmentation: protocol/COMPOSITION.md and results/composition.json. Donor IDs, transforms and predictions: results/composition_predictions.npz.";
const wm="WM-811K: Wu et al., IEEE TSM (2015), https://doi.org/10.1109/TSM.2014.2364237. Course WM-811K subset: https://github.com/aikhan123/khan-lab-website/tree/main/AI4Semi/notebooks/Module%203%20Defect%20Classification.";
const expansion="Expanded data and ten-seed study: protocol/EXPANSION.md, protocol/OVERNIGHT_REFINEMENT.md, protocol/EXPANSION_MORE_SEEDS.md, protocol/EXPANSION_SELECTION.md and results/expanded_mps/evaluation.json. Dataset audit: results/expanded_data_audit.json and results/expanded_split_audit.json. "+wm;
function rect(s,color,x,y,w,h){return s.shapes.add({geometry:"rect",position:{left:x,top:y,width:w,height:h},fill:color,line:{fill:"none",width:0}});}
function txt(s,str,x,y,w,h,size=27,color=N,bold=false,typeface=font){
 const z=s.shapes.add({name:String(str).slice(0,60),geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{fill:"none",width:0}});
 z.text=String(str);z.text.style={typeface,fontSize:size,bold,color,insets:0,wrap:"square",verticalAlignment:"top"};return z;
}
function slide(title){
 const s=pres.slides.add();s.background.fill=W;rect(s,N,0,0,1280,116);
 txt(s,title,51,29,1180,73,43,W,true);rect(s,G,53,97,135,3);
 txt(s,"Fahd Aly  ·  ECE 8803-AI4",53,681,730,22,15,S);
 txt(s,String(pres.slides.items.length),1177,681,44,22,15,S);
 return s;
}
function notes(s,message,src=primary){s.speakerNotes.text=message+"\n\n"+src;}
async function fig(s,name,x,y,w,h,alt){s.images.add({blob:new Uint8Array(await fs.readFile(path.join(root,"results",name))),contentType:"image/png",fit:"contain",alt,position:{left:x,top:y,width:w,height:h}});}
function table(s,values,x,y,widths,height,fsz=23){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:widths.reduce((a,b)=>a+b),height:height*values.length,columnWidths:widths,values});
 t.borders.assign({style:"solid",fill:L,width:1});
 for(let i=0;i<values.length;i++)for(let j=0;j<values[0].length;j++){let v=t.getCell(i,j);v.fill=i===0?N:i%2?P:W;v.text.style={typeface:font,fontSize:fsz,color:i===0?W:N,bold:i===0,verticalAlignment:"middle"};}
 return t;
}
function chart(s,names,values,position,title,max){
 s.charts.add("bar",{position,title,titleTextStyle:{typeface:font,fontSize:23,fill:N},categories:names,series:[{name:title,values,fill:N}],hasLegend:false,barOptions:{direction:"column",grouping:"clustered",gapWidth:68},dataLabels:{showValue:true,position:"outEnd",textStyle:{typeface:font,fontSize:19,fill:N}},xAxis:{textStyle:{typeface:font,fontSize:17,fill:S}},yAxis:{min:0,max,textStyle:{typeface:font,fontSize:15,fill:S},majorGridlines:{style:"solid",fill:L,width:1}}});
}
function rail(s,y,items){
 for(let i=0;i<items.length;i++){let x=62+302*i;txt(s,items[i][0],x,y,276,51,25,N,true);txt(s,items[i][1],x,y+59,255,92,23,S);if(i<items.length-1)txt(s,"→",x+253,y+2,49,42,31,D,true);}
}
const pct=x=>(100*x).toFixed(1)+"%";
{
 const s=pres.slides.add();s.background.fill=N;rect(s,G,61,118,101,5);
 txt(s,"Recognizing mixed\nwafer defects",56,167,785,160,57,W,true,face);
 txt(s,"Which wafer maps should an inspection engineer review?",62,357,710,108,31,W);
 txt(s,"Fahd Aly",63,557,600,45,26,G,true);txt(s,"ECE 8803-AI4  ·  Georgia Institute of Technology",63,610,755,40,21,W);
 await fig(s,"example-map.png",850,157,341,341,"MixedWM38 electrical die map 7823");
 txt(s,"Electrical test map 7823",851,518,350,34,18,W);
 notes(s,"This map is row 7823 from the benchmark. Each dark square encodes a failing die. Several patterns can occupy the same map, and recovering three of four still leaves an incomplete diagnosis. The release mixes measured and generated examples and does not give an origin flag for this row.",source);
}
{
 const s=slide("Original forest review workflow");
 txt(s,"Training",62,151,380,48,31,D,true);
 rail(s,219,[["Die maps","Electrical test outcomes at fixed wafer locations"],["Map features","Spatial failure fractions and moments"],["Classifiers","Eight scores estimate pattern presence"],["Calibration","Separate maps estimate complete-set correctness"]]);
 rect(s,L,61,398,1158,2);
 txt(s,"During inspection",62,423,420,46,30,D,true);
 rail(s,490,[["New map","Validate die states and dimensions"],["Prediction","Apply the saved forest to the map"],["Review cutoff","Compare whole-set confidence with 0.5852"],["Action","Accept the label set or refer the map"]]);
 notes(s,"This diagram describes the original forest study. The later experiments introduce a CNN and adaptation to additional WM-811K lots. The upper row shows fitting, and the lower row shows the decision for one incoming map. The original question is whether a fixed number of manual reviews reduces missed patterns, especially when the defect combination changes.");
}
{
 const s=slide("Where the die measurements come from");
 await fig(s,"yin_2025_probe_station.png",65,148,1145,389,"Published probe-station diagram from Yin et al., Figure 6, showing the tester, probe card and wafer stage.");
 txt(s,"The probe card makes electrical contact at each die. The resulting test bins retain the die’s location on the wafer.",66,546,1152,72,25,N);
 txt(s,"Figure 6 reproduced unchanged from Yin et al., Sensors (2025), CC BY 4.0.  doi:10.3390/s25041272",66,632,1150,34,17,S);
 notes(s,"The tester drives the measurement through the test head and probe card while the wafer rests on the stage. The diagram gives the physical context for a bin map. The paper’s station illustrates the process; we did not operate it.","Shantong Yin, Yangkun Zhang and Rui Wang. Contrastive Learning with Global and Local Representation for Mixed-Type Wafer Defect Recognition, Sensors 25 (2025) 1272, Figure 6. https://doi.org/10.3390/s25041272. © 2025 the authors, https://creativecommons.org/licenses/by/4.0/. Figure reproduced unchanged.");
}
{
 const s=slide("How electrical testing becomes a wafer map");
 await fig(s,"inspection_sequence.png",55,158,1170,382,"Probe-contact schematic, actual map and five-by-five crop from recorded die states.");
 txt(s,"0   Outside the wafer",68,558,330,50,26,S);txt(s,"1   Passing die",470,558,310,50,26,S);txt(s,"2   Failing die",856,558,310,50,26,N,true);
 notes(s,"The gold blocks represent contact pads on a die. The probe tips touch these pads, and electrical testing produces a result at that location. These results are arranged on a grid. On the right, the numbers come directly from the highlighted five-by-five region. The archived map records electrical outcomes; a failing die alone does not establish its physical root cause.",source+" Schematic is illustrative. Source row and crop are documented in wafer_review/talk_figures.py.");
}
{
 const s=slide("What the named patterns look like");
 await fig(s,"pattern_atlas.png",68,136,710,520,"Nine training maps from the class-median failure-density selection.");
 txt(s,"Position matters",810,206,360,58,34,N,true);
 txt(s,"A band near the perimeter, a central cluster and a narrow streak can have similar failure counts.",810,288,368,169,27,S);
 txt(s,"A normal annotation means no named pattern. Some dies can still fail.",810,492,370,109,24,N);
 notes(s,"Here are actual training examples, one normal map and one for each single pattern. Each example is the member nearest its class-median failure density. Notice the difference between an edge-local cluster and an edge ring, or between a scratch and scattered random failures.",source+" Selection IDs: results/talk_figure_sources.json.");
}
{
 const s=slide("A mixed map needs more than one label");
 await fig(s,"example-map.png",73,164,365,365,"Held-out MixedWM38 row 7823");
 txt(s,"Reference set for row 7823",495,164,700,53,31,N,true);
 txt(s,"Center   ·   Edge-Ring   ·   Loc   ·   Scratch",497,243,715,88,31,D,true);
 table(s,[["C","D","EL","ER","L","NF","S","R"],["1","0","0","1","1","0","1","0"]],498,347,[82,82,82,82,82,82,82,82],54,22);
 txt(s,"Exact recovery requires every positive label and every negative label to match.",498,493,682,97,26,S);
 notes(s,"This map will return in the failure analysis. The vector has four positive entries. A classifier can recognize the center and the edge ring and still be wrong about the complete wafer if it misses the scratch. That is the reason to report both exact accuracy and per-label metrics.",source+"; final test, row 7823.");
}
{
 const s=slide("Initial study data and splits");
 table(s,[["Evidence source","Cohort","Question"],["MixedWM38 final test","7,378 reserved maps","Which completed predictions need review?"],["Missing-mixture assessment","651 four-pattern + 5,349 other maps","Can a model recognize a new combination?"],["External WM-811K subset","25,896 maps across 1,618 lots","How does the learned rule transfer?"]],61,168,[331,365,465],75,21);
 txt(s,"Primary study",63,514,222,43,25,D,true);
 txt(s,"23,512 training maps  /  3,000 fit confidence  /  3,000 set cutoff  /  7,378 final test",270,510,926,92,26,N);
 notes(s,"The partitions answer different questions. MixedWM38 includes generated maps and lacks lot identifiers, so exact rotations and reflections were grouped before splitting. The external subset supplies lot IDs and one reference annotation per wafer. The follow-up never fits to the reserved final test.",source+" "+wm+" "+primary+" "+follow);
}
{
 const s=slide("How a map becomes 102 numerical features");
 await fig(s,"map_encoding.png",48,137,760,440,"52 × 52 original with an 8 × 8 grid and the resulting failure fractions.");
 txt(s,"38 original features",820,178,373,56,30,N,true);
 txt(s,"Failure fraction and moments,\nradial and angular bins,\nand a 4 × 4 spatial grid.",821,253,368,141,25,S);
 txt(s,"64 more local fractions",820,423,381,51,29,D,true);
 txt(s,"The outlined bin contains "+g.bin_failing+" failing dies among "+g.bin_tested+" tested dies.",821,495,356,110,25,N);
 notes(s,"The map on the left is measured in die positions. The right image is the feature map, not an inferred defect mask. We divide the number of failures by the number of valid dies in each bin. The highlighted bin is 26 divided by 42. This is the feature change tested in the forest ablation.");
}
{
 const s=slide("The same 64 local rates in three dimensions");
 await fig(s,"density_landscape.png",72,138,1125,447,"Grid failure percentages and corresponding bar heights for MixedWM38 row 7823.");
 txt(s,"Each column represents a grid cell. The outlined region had 26 failures in 42 tested dies (61.9%). Blank cells contain no tested dies.",72,589,1140,74,25,N);
 notes(s,"Height encodes the fraction of tested dies that failed within one region. It is a statistical view of the benchmark map. The actual wafer surface was not measured. All 64 rates were checked against the saved model’s feature calculation.",source+" Row 7823. Values checked against wafer_review.model.features.");
}
{
 const s=slide("How one fitted tree reads the map");
 const trace=g.tree_trace;
 const decisions=trace.path.slice(0,3).map((step,i)=>[String(i+1),step.feature,step.value.toFixed(3),step.threshold.toFixed(3),step.branch]);
 table(s,[["Split","Feature","Map value","Cutoff","Branch"],...decisions],65,160,[105,415,225,220,180],57,23);
 txt(s,"The first tree took "+trace.path.length+" splits to reach a leaf. Averaging all 200 trees gave Scratch a score of "+pct(trace.forest_scores[6])+".",66,442,1130,87,29,N);
 txt(s,"Row 7823, primary fitted forest. A separate stress model later misses Scratch on this same input.",66,574,1120,74,24,S);
 notes(s,"These are the first three decisions in the first tree of the saved forest. For each one, the map’s computed value exceeds the fitted cutoff, so it follows the right branch. The probability shown below is the full forest output. The model trained with all four-pattern rows withheld is a different fitted model and makes a different decision.",primary+" Actual decision path and all eight ensemble scores: results/talk_figure_sources.json.");
}
{
 const s=slide("Two ways to learn the eight label decisions");
 txt(s,"Input",65,154,270,43,26,D,true);txt(s,"Fitted model",460,154,390,43,26,D,true);txt(s,"Output",905,154,300,43,26,D,true);
 rect(s,N,66,202,1147,2);
 txt(s,"102 features\nfrom one map",66,246,265,91,27,N);
 txt(s,"→",341,248,72,52,34,D);
 rect(s,P,457,226,383,91);txt(s,"One joint forest\n200 shared trees",473,237,357,82,26,N,true);
 txt(s,"→",851,248,52,52,34,D);txt(s,"Eight label scores\nfrom shared splits",907,236,300,94,26,N);
 rect(s,L,66,351,1147,1);
 txt(s,"The same\n102 features",66,420,260,95,27,N);
 rect(s,G,269,454,115,2);rect(s,G,383,398,2,117);
 for(let i=0;i<3;i++){const y=397+58*i;rect(s,G,384,y,60,2);}
 for(const [i,label] of ["Center forest","⋮","Random forest"].entries()){
  const y=372+58*i;if(i!==1)rect(s,P,457,y,383,48);
  txt(s,label,474,y+4,350,46,25,N,i!==1);txt(s,i===1?"⋮":"→",849,y+2,54,45,27,D);
  txt(s,["Center score","⋮","Random score"][i],907,y+4,293,45,25,N);
 }
 txt(s,"Eight single-label forests. The matched comparison fits 25 trees per label, for 200 trees in total.",66,584,1138,80,26,S);
 notes(s,"A shared tree chooses where to split based on the eight outputs together. In the separate version, a tree learning Scratch only sees a binary Scratch target. We also compare eight small forests with 25 trees each against one 200-tree joint forest. Equal tree count removes one obvious explanation for a gain.");
}
{
 const s=slide("What counts as a better review rule?");
 txt(s,"Primary measure",62,184,506,59,31,D,true);
 txt(s,"Accepted maps missing at least one true pattern per 1,000 incoming maps.",63,263,518,175,33,N);
 txt(s,"Fair comparison",663,184,498,59,31,D,true);
 txt(s,"Give each rule 1,476 review slots on the same 7,378 maps. Count each missed map once.",664,263,514,175,31,N);
 rect(s,L,64,510,1152,2);
 txt(s,"The original forest demo uses a threshold learned on a separate policy set. Its realized review rate can differ from the batch quota.",66,549,1142,89,25,S);
 notes(s,"The numerator is an accepted wafer whose predicted set omits a real label. The denominator is all incoming wafers. This is a workload and labeling-error measure. It makes no assumption about a human correcting a reviewed map or about downstream yield.");
}
{
 const s=slide("Held-out test results");
 chart(s,["Spatial library","Logistic","Forest 38","Forest 102"],["templates","logistic_38","forest_38","forest_102"].map(k=>+(100*m.classification[k].exact).toFixed(1)),{left:44,top:145,width:790,height:450},"All eight labels correct (%)",100);
 txt(s,"5,874 of 7,378",862,191,378,76,39,N,true,face);
 txt(s,"complete label sets were correct with the 102-feature forest.",864,282,349,139,29,S);
 txt(s,"455 errors corrected\n178 correct maps lost",864,447,347,116,26,D,true);
 notes(s,"Adding the local features improved exact accuracy from 75.9% to 79.6%. The net gain was 277 maps, and macro-F1 was 0.934. The paired map counts matter because they show what changed on exactly the same wafers.");
}
{
 const s=slide("At equal workload, 27 fewer missed maps remained");
 chart(s,["Failed-die fraction","Raw confidence","Calibrated"],["failure_fraction","raw","calibrated"].map(k=>Math.round(m.review[k][2].misses_per_1000*7378/1000)),{left:45,top:144,width:785,height:457},"Accepted maps with a missed pattern",900);
 txt(s,"1,476 referred\n5,902 accepted",863,199,340,116,34,N,true,face);
 txt(s,"Calibrated versus raw confidence: 3.66 fewer misses per 1,000 inputs. Paired 95% interval: 0.81 to 6.24.",864,362,344,207,25,S);
 notes(s,"There were 494 retained missed-pattern maps under raw confidence and 467 after calibration. The comparison for all residual errors was less clear, with an interval spanning zero. The calibrated rule helps a particular endpoint on familiar mixtures.");
}
{
 const s=slide("Which labels disappear on unfamiliar mixtures?");
 await fig(s,"omission_map.png",64,160,1148,365,"Omission rates by present defect label and four-pattern mixture in the frozen stress test.");
 txt(s,"Every row also contains Loc and Scratch. The model trained without these mixtures recovered 4 of 800 complete sets. The matched control recovered 642.",65,538,1132,113,26,N);
 notes(s,"Each row adds Loc and Scratch to the two components named at the left. A dash means that the label is absent. Read the Scratch column down the rows. The model frequently omitted it even when it recovered other constituents. This heatmap localizes errors to labels and mixtures; it does not assign causes to individual pixels.");
}
{
 const s=slide("Why row 7823 is difficult");
 await fig(s,"case_plate.png",60,151,1160,411,"Original electrical map, strongest directional strip and counts for its three segments.");
 txt(s,"The stress model missed Scratch at 99.6% estimated correctness. The strongest strip lies near the rim and overlaps the visible edge band.",63,555,1150,99,27,N);
 notes(s,"Return to the map from the beginning. The withheld forest missed Scratch yet estimated 99.6% correctness. In the gold strip, the three failure fractions are eight of nine, seventeen of twenty-two and four of five. This is real alignment evidence, but the edge geometry also contributes. The data provide no pixel-level root-cause mask.",primary+" "+follow+" "+source);
}
{
 const s=slide("Separate detectors recover more mixtures");
 await fig(s,"mixture_matrix.png",55,160,1170,382,"Exact recovery by mixture and model in the exploratory development ablation.");
 txt(s,"Across 651 maps: 3 correct for the joint base, 243 for separate base detectors, and 227 for separate detectors at the same total tree count.",66,561,1137,90,26,N);
 notes(s,"This is the development follow-up, not the 800-map final stress set. All four missing families include Loc and Scratch. Separate detectors improved every row, although the donut-plus-edge-ring mixture remained difficult. Adding directional features reduced the independent model's aggregate recovery.",follow);
}
{
 const s=slide("Can single defects be combined for training?");
 await fig(s,"donor_plate.png",52,162,1177,377,"Transformed Center and Scratch training donors, their synthetic union and an observed label-matched training map.");
 txt(s,"Use only shared tested dies. Preserve each donor’s unique failed dies. Match every added label vector to an observed resampling control.",64,556,1150,91,27,N);
 notes(s,"The first two panels are actual single-pattern training donors. Navy and gold mark their individual contributions and teal marks overlap. The fourth panel is an observed example with the same labels, not a parent of the constructed map. Both arms add 8,192 maps, and no augmented map contains four defects.",extension+" "+source);
}
{
 const s=slide("Constructed mixtures fell short of the matched control");
 await fig(s,"composition_pairs.png",57,158,1166,412,"Three-seed paired accuracy for original, resampled and composed training arms.");
 txt(s,"Composition minus resampling: −2.10 points on unfamiliar mixtures (95% interval −4.30 to 0.05).",65,581,1148,69,27,N);
 notes(s,"The thin lines are individual training seeds. The heavy line is their mean. Original training data performed best on this endpoint. Across the added training maps, the union operation increased mean failed-die density to about 50%, compared with about 33% after resampling. This motivated the matched-density experiment on the next slide.",extension);
}
{
 const s=slide("Filtering the same synthetic training maps");
 await fig(s,"thinning_plate.png",62,164,1157,363,"Identical donor pair before and after random and spatial thinning, beside its density-matched training reference.");
 txt(s,"Spatial filtering recovered 20.0% of unfamiliar mixtures, versus 17.2% after random removal. Original training maps alone recovered 38.2%.",65,542,1148,107,28,N);
 notes(s,"Each thinning rule keeps the same number of failed dies. Spatial filtering helped relative to random removal, with a paired difference of 2.82 percentage points and a 95% interval of 0.82 to 4.71. Neither recovered the performance of the original-data forest. Separately, averaging eight orientations reduced recovery from 38.2% to 7.2%. The stored orientation carried information for these fitted forests.","Shim and Kang, Learning from single-defect wafer maps to classify mixed-defect wafer maps. https://doi.org/10.1016/j.eswa.2023.120923. Our controlled extensions: protocol/LITERATURE.md and results/literature.json.");
}
{
 const s=slide("What the convolutional model sees");
 await fig(s,"activation_plate.png",55,135,1160,419,"Two development wafer maps followed by internal activations at three resolutions from the saved spatial CNN.");
 txt(s,"Row 5001: the CNN recovered Scratch, which the forest missed. Row 5044: the CNN missed Center, which the forest recovered. Brightness indicates a stronger response within each panel.",65,551,1148,110,24,N);
 notes(s,"Each row is the lowest development ID meeting its stated outcome. For each convolutional stage the figure shows the filter with the highest mean activation on that map. The color scale runs from zero to that panel’s own maximum. These are actual network activations, not labels identifying the physical location of defects. The fitted networks take tested and failed masks, reduce the input to 26 by 26, and use 12, 24 and 32 convolutional channels. The spatial head keeps a three-by-three grid and a channel maximum. The control repeats the global average over that grid.","Wang et al. https://doi.org/10.1109/TSM.2020.3020985; Yin et al. https://doi.org/10.3390/s25041272. Our architecture and source rows: protocol/IMAGE_MODEL.md and results/activation_sources.json.");
}
{
 const s=slide("Twelve filters respond to the same wafer");
 await fig(s,"filter_bank.png",51,138,1174,454,"All twelve first-stage activation maps for development row 5001 on one shared color scale.");
 txt(s,"All first-stage filters are shown at 26 × 26 resolution. A shared scale makes their response strengths comparable.",64,592,1140,69,25,N);
 notes(s,"The first convolutional stage produces twelve feature maps. This view shows every one for the same wafer. Some respond to broad central clusters, others to boundaries or scattered failures. We have not assigned physical defect names to the filters. The color scale is shared across all twelve maps.","Saved spatial CNN, seed 8811. results/visual_evidence_arrays.npz, case_0_stage_0. Model digest and row selection in results/visual_evidence.json.");
}
{
 const s=slide("The same input supports different label scores");
 await fig(s,"class_evidence.png",65,136,1138,444,"Target-logit Grad-CAM maps for Center and Scratch on development rows 5001 and 5044.");
 txt(s,"Each map uses gradients for one label and has its own peak normalization. The 6 × 6 grid shows the resolution of the final convolutional features.",66,584,1143,77,24,N);
 notes(s,"Grad-CAM weights final-stage activations by the target logit’s spatially averaged gradient. The maps use the coarse six-by-six grid, and the brighter cells indicate stronger positive weighted responses. Center scores 99.2% on row 5001 and 14.0% on row 5044. Scratch scores 68.3% and 87.9%. Within-panel normalization supports comparison of response patterns. Absolute intensity across maps does not compare confidence. Numeric finite differences checked four target gradients. Randomizing the classifier changed all four maps, and zeroing its output weights produced zero maps. Those checks establish model dependence for these examples. Pixel-level localization accuracy would require spatial labels.","Selvaraju et al., Grad-CAM, ICCV 2017 / IJCV 2019. https://arxiv.org/abs/1610.02391. Adebayo et al., Sanity Checks for Saliency Maps, NeurIPS 2018. https://arxiv.org/abs/1810.03292. Our saved maps: results/visual_evidence_arrays.npz.");
}
{
 const s=slide("Which regions change the prediction?");
 await fig(s,"occlusion_sensitivity.png",66,137,1138,440,"Pattern score changes from setting failures to passing within each of 64 map regions.");
 txt(s,"One region is edited at a time. Red marks a score decrease after the edit. Blue marks an increase. The tested-die mask is preserved.",66,581,1143,81,24,N);
 notes(s,"The wafer is partitioned into eight by eight regions. For each region we change its failed dies to passing and recompute all eight probabilities. Each heatmap cell reports the original score minus the edited score in percentage points. This gives 64 controlled input edits per wafer. The intervention differs from a gradient calculation and can produce large nonlinear changes. The maps describe the fitted model’s sensitivity to these artificial edits.","Occlusion sensitivity is motivated by Zeiler and Fergus, Visualizing and Understanding Convolutional Networks. https://arxiv.org/abs/1311.2901. Our intervention arrays and counts: results/visual_evidence_arrays.npz. All 128 edits independently reconstructed.");
}
{
 const s=slide("A changed region reverses the Center decision");
 await fig(s,"input_intervention.png",58,163,1162,371,"Original development map 5044, its selected edited region, and all eight original and edited scores.");
 const edit=visual.largest_score_increases.find(x=>x.row===5044&&x.label==="Center");
 txt(s,"Changing "+edit.failures_removed+" failures to passing raised Center from "+pct(edit.original_score)+" to "+pct(edit.edited_score)+". The region was selected for the largest Center-score increase among 64 edits.",64,550,1153,109,26,N);
 notes(s,"The gold rectangle identifies exactly which die codes were changed. The two maps have identical tested support. This is a constructed input with no new reference label. The selected region lies away from the central failure cluster, showing that the Center score depends on surrounding patterns. The result is specific to this saved model and wafer. It does not identify a physical repair or prove a general defect mechanism.","results/visual_evidence.json and results/visual_evidence_arrays.npz. Original row 5044, seed 8811 spatial CNN.");
}
{
 const s=slide("Two normal wafers, different model decisions");
 await fig(s,"external_activations.png",56,135,1165,449,"Two WM-811K wafers annotated normal and the saved CNN activations at three stages with shared scales within each column.");
 const alarm=visual.external_examples[0],quiet=visual.external_examples[1];
 txt(s,"Both references are normal. Wafer "+alarm.original_id+" received a "+pct(alarm.cnn_max_score)+" "+alarm.cnn_top_label+" score. Wafer "+quiet.original_id+" had a highest score of "+pct(quiet.cnn_max_score)+". The label cutoff is 50%.",65,583,1148,78,24,N);
 notes(s,"These are the lowest original row IDs meeting the predefined two conditions. On the first, only the CNN flagged a named pattern. On the second, both the forest and CNN stayed below the label cutoff. The same filters were selected in these examples. Each column shares a color scale across rows, so the responses can be compared directly. A normal reference means no named defect pattern. It can still include failing dies.","WM-811K course subset and original source https://doi.org/10.1109/TSM.2014.2364237. Source IDs, scores, and channels are in results/visual_evidence.json.");
}
{
 const s=slide("Published wafer segmentation results");
 await fig(s,"yin_2025_segmentation.png",45,148,1191,418,"Yin and colleagues’ Figure 7 showing eight input wafer maps, pixel-level label maps, and model segmentation outputs.");
 txt(s,"The authors evaluate spatial predictions against labeled regions. MixedWM38 provides pattern labels for each complete wafer.",62,571,1155,64,24,N);
 txt(s,"Figure 7 reproduced unchanged from Yin et al., Sensors (2025), CC BY 4.0. doi:10.3390/s25041272",62,641,1155,26,16,S);
 notes(s,"The top row contains the authors’ eight mixed wafer maps. The middle row contains their reference label maps, and the bottom row contains their segmentation predictions. These are published results from their global and local contrastive-learning model. This figure shows the additional spatial supervision needed to validate precise defect regions. Our own activation and sensitivity maps explain model computations at their stated resolution.","Shantong Yin, Yangkun Zhang and Rui Wang. Contrastive Learning with Global and Local Representation for Mixed-Type Wafer Defect Recognition. Sensors 25 (2025), 1272, Figure 7. https://doi.org/10.3390/s25041272. © 2025 the authors. Reproduced unchanged under https://creativecommons.org/licenses/by/4.0/.");
}
{
 const s=slide("The image model recovered more complete mixtures");
 await fig(s,"image_comparison.png",60,150,1155,400,"Three paired seeds for original forest, globally pooled CNN and CNN retaining a three-by-three spatial grid.");
 txt(s,"Four-pattern recovery rose from 38.2% to 55.5% (+17.26 points, 95% interval 13.93 to 20.43). At 20% review, retained misses fell from 79.3 to 32.1 per 1,000 development maps.",65,547,1150,110,25,N);
 notes(s,"The same 15,614 training maps and 651 four-pattern development maps were used for every model. The pooled CNN also reached 55.4%. Keeping positions in the final grid did not clearly improve the four-pattern endpoint. Scratch recall was 82.0% with the spatial CNN and 48.4% with the forest. Normal flags on the external source increased. All three training seeds are shown.","protocol/IMAGE_MODEL.md; results/image_model.json and results/image_predictions.npz.");
}
{
 const s=slide("Recognizing defects on WM-811K");
 await fig(s,"external_transfer.png",60,149,1160,428,"WM-811K transfer operating points and paired intervals resampled by linked lots.");
 txt(s,"Separate detectors with strip features gained 2.08 points in top-ranked recognition and flagged 5.97 points more normal maps than the joint baseline.",63,574,1145,90,24,S);
 notes(s,"This external source has a single annotation per map. The prespecified strips-plus-independent model gained 2.08 points in top-ranked recognition and increased normal flags by 5.97 points relative to the joint base. Across augmentation seeds, composition reduced normal flags by 1.12 points versus resampling but did not improve the primary recovery endpoint.",wm+" "+follow+" "+extension);
}
{
 const s=slide("Initial 10% normal-alarm comparison");
 table(s,[["Model","Normal maps flagged","Defective maps flagged","Flagged and identified¹"],["Independent forest","9.2%","41.2%","17.8%"],["Spatial CNN","10.2%","35.8%","21.2%"]],63,176,[275,284,306,294],72,22);
 txt(s,"¹ Among 3,791 annotated defective wafers. The CNN’s gain was 3.41 points, with a paired 95% interval from −0.82 to +7.41.",66,441,1138,98,27,N);
 txt(s,"Cutoffs used normal wafers from four groups of lots and were evaluated on the fifth. Every map was evaluated outside its calibration lots.",66,562,1130,94,23,S);
 notes(s,"This comparison uses external normal annotations for local calibration. It is a retrospective analysis. At the original 0.5 cutoff the CNN flagged 24.8% of normals, versus 11.4% for the forest. With the 10% target the overall normal flag rates came much closer. The CNN caught fewer defective wafers of any type, even though it correctly identified more of them. The interval on correct identification crosses zero.","protocol/IMAGE_MODEL.md; results/alarm_calibration.json; WM-811K: https://doi.org/10.1109/TSM.2014.2364237.");
}
{
 const s=slide("Reference labels versus actual predictions");
 await fig(s,"reference_predictions.png",54,145,1170,440,"Three held-out maps with reference and predicted eight-bit vectors; outlined bits are errors.");
 txt(s,"Dark cells indicate present labels. The forest missed Scratch (S) on rows 49 and 85. The cutoff referred row 49 and accepted row 85.",61,582,1154,78,24,S);
 notes(s,"These are primary-model predictions. Each example is the lowest row ID with the specified outcome. The left example was correct. Both other examples missed Scratch, yet only one was sent for review. The dataset provides map-level annotations, so comparisons at the level of individual defect pixels are unavailable.");
}
{
 const s=slide("Additional production lots");
 txt(s,"172,950 annotated maps in the full WM-811K archive",61,144,1150,48,30,N,true);
 txt(s,"All 25,956 course maps match the verified conversion. We exclude every lot group connected to those previously inspected maps.",61,202,1150,87,27,S);
 table(s,[["New partition","Maps","Lots","Linked groups"],...Object.entries(expandedAudit.partitions).map(([name,row])=>[name[0].toUpperCase()+name.slice(1),row.rows.toLocaleString("en-US"),row.lots.toLocaleString("en-US"),row.groups.toLocaleString("en-US")])],62,312,[380,260,260,256],53,26);
 txt(s,"The new test has 4,219 defective and 22,885 normal maps. Source mixture recovery remains a separate development endpoint.",62,595,1150,69,25,S);
 notes(s,"The raw archive contains 811,457 rows, of which 638,507 are unannotated and unused. Grouping hashes the actual two-channel pooled CNN input under all eight square symmetries. Lots sharing an input remain linked. We exclude 28 conflicting rows, 3,248 redundant rows and 34,319 representatives in previously inspected lot components. The remaining 135,355 representatives occupy 8,593 lots and 8,584 linked groups. Source training remains 15,614 maps and source validation 2,676 maps. The original 7,378-row test is not scored in this extension.",expansion);
}
{
 const s=slide("Different annotation schemes");
 await fig(s,"training_labels.png",50,135,1175,455,"Recorded MixedWM38 and WM-811K training maps with complete, assumed-complete and observed-only label targets.");
 txt(s,"A named WM-811K annotation confirms one category. Treating every other category as absent is a modeling assumption.",62,593,1150,71,28,N);
 notes(s,"Gold cells are known positives, white zero cells are negatives, and question marks are excluded from the observed-label loss. Normal target maps have eight negative targets. Source maps retain complete labels. The selected target loss adds a ranking term to encourage the named category to outrank alternatives. This does not turn the target archive into pixel-level or complete multilabel ground truth.",expansion+" Partial-label precedent: Durand et al., CVPR 2019, https://openaccess.thecvf.com/content_CVPR_2019/papers/Durand_Learning_a_Deep_ConvNet_for_Multi-Label_Classification_With_Partial_Labels_CVPR_2019_paper.pdf.");
}
{
 const s=slide("Adaptation with source retention");
 txt(s,"Named target loss = ½ positive BCE + ⅙ cross-entropy",62,145,1155,51,31,N,true);
 txt(s,"Each epoch uses 15,614 source maps and 15,614 target draws. AdamW fine-tuning starts from the corresponding ten-epoch source model.",62,208,1150,81,26,S);
 await fig(s,"adaptation_curves.png",51,279,1170,326,"Ten validation trajectories with chosen checkpoints and the source-retention constraint.");
 txt(s,"Gold points mark selected checkpoints. Each must keep source-validation accuracy at least as high as its starting value minus two percentage points.",62,614,1150,51,23,N);
 notes(s,"All CNNs have 31,304 parameters. Target sampling is half normal and half uniformly selected defect categories. Fine-tuning uses learning rate 0.0005, weight decay 0.0001, batch size 128, ten to fifty epochs and patience eight. The ranking term is CE divided by six; half BCE plus half CE/3 matches the initial uniform-score loss scale. Five recipes screen on three seeds; the best observed and best ranked recipe continue to ten seeds. Together with four ten-seed core conditions, 69 GPU fits finish before scoring the new test. Selection uses only source and target validation, and never source four-pattern assessment outcomes.",expansion);
}
{
 const s=slide("More data and adaptation improve transfer");
 await fig(s,"expanded_performance.png",35,140,1205,450,"Seven method comparisons over ten seeds, showing new-lot identification, normal flags and unfamiliar source-mixture recovery.");
 txt(s,"Identification requires a flag and the correct label. Ranking vs. matched fine-tuning: +5.46 points (paired 95% interval 4.66 to 6.34).",62,599,1150,64,27,N);
 notes(s,"Small points are individual seed fits and large points are their means. Target intervals resample 1,710 linked test groups 2,000 times after averaging paired seed effects. They condition on the fitted seeds and thresholds. The target nominal normal-alarm rate is ten percent. Longer source training alone reaches 16.4% identification; the selected ranking strategy reaches 83.6%. The matched ranking-minus-observed contrast changes normal flags by -0.07 points, with interval -0.21 to 0.07. Source four-pattern recovery gains 1.27 points. The selected strategy passes the predeclared overall gain and retention criteria. Source and target denominators differ.",expansion);
}
{
 const s=slide("Ensembles on the reserved lots");
 table(s,[["Ensemble","Defects identified","Normal flags","Source four exact"],["Ten feature forests","78.2%","9.3%","50.8%"],["Five adapted CNNs","86.2%","9.8%","71.0%"],["Ten adapted CNNs","87.3%","9.8%","74.2%"]],61,167,[355,279,235,287],78,27);
 txt(s,"384 more defective maps identified than the forest ensemble",63,509,1135,54,32,N,true);
 txt(s,"The paired gain is 9.10 points (95% interval 7.71 to 10.66). Normal flags increase by 0.49 points (−0.26 to 1.18).",63,580,1135,76,27,S);
 notes(s,"The ten-model candidate correctly flags and names 3,682 of 4,219 defective maps and flags 2,239 of 22,885 normal maps. It recovers all four labels on 483 of 651 source development mixtures. Ten versus five candidate models adds 46 correctly identified defects, reduces normal flags by twelve, and recovers 21 more complete source mixtures. The ten-versus-five identification interval is +0.58 to +1.61 points. Averaging more models does not always help: the original source-only ten-member ensemble identifies fewer target defects than its five-member counterpart. Ensemble contrasts are secondary.",expansion+" protocol/EXPANSION_ENSEMBLES.md; protocol/EXPANSION_FOREST.md.");
}
{
 const s=slide("Alarm targets and review workload");
 await fig(s,"alarm_tradeoff.png",50,144,1175,421,"Measured operating curves at four calibration alarm targets with the forest comparator.");
 txt(s,"At the 5% target, we flag 94.5% of defective maps and correctly identify 85.5%. Normal flags are 4.8%, and total review is 18.8%.",62,587,1150,80,28,N);
 notes(s,"The primary target remains ten percent. The one, five and twenty percent targets were also declared before opening the test. At the five percent target, the model correctly flags and names 85.5% of defective maps. Normal-alarm rate is conditional on normal maps; total workload includes both normal and defective maps. Every cutoff is fitted on the separate calibration lot groups. This is an offline benchmark and does not measure reviewer time, tool yield or economic savings.",expansion+" protocol/EXPANSION_OPERATING_POINTS.md.");
}
{
 const s=slide("Scratch remains the main class weakness");
 await fig(s,"new_lot_confusion.png",33,134,801,518,"Row-normalized confusion matrix with class support for the ten-model adapted ensemble at the primary alarm cutoff.");
 txt(s,"192 Scratch maps",858,168,360,58,30,N,true);
 txt(s,"42.2% correctly flagged and named",858,262,355,91,30,D,true);
 txt(s,"64.1% include the annotated pattern above the alarm cutoff",858,376,353,105,26,S);
 txt(s,"76.0% flag as any defect",858,509,351,75,27,N);
 notes(s,"Rows show reference annotations and columns show the top-scoring class after applying the cutoff; below-cutoff maps go to Normal. The labels provide only one category per target wafer. Near-full reaches 100% identification on only 23 cases, so its estimate has limited support. Scratch often confuses with Loc or remains below threshold. These failures were observed after freezing the method; no additional tuning used this test set.",expansion);
}
{
 const s=slide("Actual responses before and after adaptation");
 await fig(s,"adapted_cases.png",47,137,1182,452,"Two real held-out maps and final-layer activations before and after adaptation for seed 8811.");
 txt(s,"Seed 8811, highest-mean final filter. Each activation panel uses its own peak. These responses have no pixel-level defect reference.",61,601,1150,64,25,S);
 notes(s,"The normal example is the lowest original row ID for a false alarm corrected by adaptation. The defective example is the lowest row ID for a newly flagged and correctly named defect. The top row changes its maximum score from 99.7% to 0.7%; the Scratch row changes from 0.9% to 57.6%. These are individual checkpoints, not a spatial explanation of the ten-model ensemble. Archived IDs, selected channels and scores are in results/adapted_case_sources.json.",expansion);
}
{
 const s=slide("A calibrated detector for benchmark review");
 await fig(s,"adapted_demo.png",42,135,743,510,"Actual output panel of the tested Gradio interface on a held-out Edge-Ring map.");
 txt(s,"Selected ensemble",811,177,400,52,29,N,true);
 txt(s,"Ten adapted models with four alarm targets fitted on separate lots.",811,245,400,119,27,S);
 txt(s,"Next operational test",811,399,415,52,29,D,true);
 txt(s,"Fresh fab lots, measured reviewer time, and focused assessment of Scratch failures.",811,468,399,144,27,N);
 notes(s,"The demo exposes the selected ensemble and the original forest review rule. Benchmark examples are real held-out WM-811K maps chosen as the lowest original ID in each reference class. Uploaded maps use the same validated representation. Partial-label and ranking losses are established techniques. The contribution here is the controlled wafer study, source-retention selection, additional-data audit and measured gain over matched comparators. The evidence does not establish a world-first method or state-of-the-art performance on another paper's split. Codex assisted with implementation, execution, drafting and validation.",primary+" "+expansion+" model/candidate_manifest.json.");
}
if(!process.argv[2])throw new Error("Pass the draft PPTX output path.");
await (await PresentationFile.exportPptx(pres)).save(path.resolve(process.argv[2]));
