import fs from "node:fs/promises";
import path from "node:path";
import {createRequire} from "node:module";
import {fileURLToPath,pathToFileURL} from "node:url";

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),"..");
const require=createRequire(import.meta.url);
const entry=require.resolve("@oai/artifact-tool",{paths:[process.env.RUNTIME_NODE_MODULES||root]});
const {Presentation,PresentationFile}=await import(pathToFileURL(entry).href);
const m=JSON.parse(await fs.readFile(path.join(root,"results/metrics.json"),"utf8"));
const f=JSON.parse(await fs.readFile(path.join(root,"results/followup.json"),"utf8"));
const sum=JSON.parse(await fs.readFile(path.join(root,"results/research_summary.json"),"utf8"));
const pres=Presentation.create({slideSize:{width:1280,height:720}});
const N="#051E39",G="#B39051",D="#735A2F",P="#F9F6E5",W="#FFFFFF",S="#445562",L="#D9E0E3";
const body="Arial",display="Georgia";
const mixed="Wang et al. (2020), https://doi.org/10.1109/TSM.2020.3020985; https://github.com/Junliangwangdhu/WaferMap.";
const external="Wu et al. (2015), https://doi.org/10.1109/TSM.2014.2364237; course subset at https://github.com/aikhan123/khan-lab-website/tree/main/AI4Semi/notebooks/Module%203%20Defect%20Classification.";
const study="Source: protocol/PROTOCOL.md, results/metrics.json and results/predictions.npz.";
const follow="Source: protocol/FOLLOWUP.md, results/followup.json and results/followup_predictions.npz.";
const fmt=(v)=>String((v*100).toFixed(1))+"%";
function box(s,c,x,y,w,h){
  return s.shapes.add({name:"Color field",geometry:"rect",position:{left:x,top:y,width:w,height:h},fill:c,line:{fill:"none",width:0}});
}
function text(s,str,x,y,w,h,size=28,color=N,bold=false,font=body){
  const sh=s.shapes.add({name:String(str).slice(0,62),geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{fill:"none",width:0}});
  sh.text=String(str);sh.text.style={typeface:font,fontSize:size,color,bold,wrap:"square",verticalAlignment:"top",insets:0};return sh;
}
function page(section,title){
  const s=pres.slides.add();s.background.fill=W;box(s,G,0,0,1280,9);
  text(s,section.toUpperCase(),64,38,1100,30,18,D,true);
  text(s,title,62,86,1160,105,42,N,true,display);
  box(s,L,64,666,1152,1);
  text(s,"Fahd Aly  /  ECE 8803-AI4",64,679,700,23,15,S);
  text(s,String(pres.slides.items.length),1178,679,40,23,15,S);
  return s;
}
function notes(s,str,source=study){s.speakerNotes.text=str+"\n\n"+source;}
async function img(s,name,x,y,w,h,alt){s.images.add({blob:new Uint8Array(await fs.readFile(path.join(root,"results",name))),contentType:"image/png",alt,fit:"contain",position:{left:x,top:y,width:w,height:h}});}
function table(s,values,x,y,widths,rowH){
  const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:widths.reduce((a,b)=>a+b,0),height:values.length*rowH,columnWidths:widths,values});
  t.borders.assign({style:"solid",fill:L,width:1});
  for(let i=0;i<values.length;i++)for(let j=0;j<values[0].length;j++){let cell=t.getCell(i,j);cell.fill=i===0?N:i%2?P:W;cell.text.style={typeface:body,fontSize:21,color:i===0?W:N,bold:i===0,verticalAlignment:"middle"};}
  return t;
}
function chart(s,categories,values,frame,title,max){
  s.charts.add("bar",{position:frame,title,titleTextStyle:{typeface:body,fontSize:21,fill:N},categories,series:[{name:title,values,fill:N}],hasLegend:false,barOptions:{direction:"column",grouping:"clustered",gapWidth:65},dataLabels:{showValue:true,position:"outEnd",textStyle:{typeface:body,fontSize:17,fill:N}},xAxis:{textStyle:{typeface:body,fontSize:16,fill:S}},yAxis:{min:0,max,textStyle:{typeface:body,fontSize:14,fill:S},majorGridlines:{style:"solid",fill:L,width:1}}});
}
{
const s=pres.slides.add();s.background.fill=N;box(s,G,0,0,1280,12);
text(s,"ECE 8803-AI4   /   SEMESTER PROJECT",64,64,740,40,21,G,true);
text(s,"Selective review of\nmixed wafer defects",61,151,730,175,58,W,true,display);
text(s,"Which completed maps should an inspection engineer send for review?",64,373,650,113,32,W);
text(s,"Fahd Aly  ·  Georgia Institute of Technology",65,600,760,47,24,G,true);
await img(s,"example-map.png",815,148,358,358,"Electrical die map for MixedWM38 row 7823. Dark pixels are failing dies.");
text(s,"MixedWM38 · row 7823",815,535,365,36,19,W);
notes(s,"Begin with the engineering decision. Die testing has already produced a full map, and the engineer has limited review capacity. Several patterns can coexist in one wafer. Introduce exact label-set correctness and the review workload.",mixed+" Visual palette: https://brand.gatech.edu/our-look/colors.");
}
{
const s=page("01  /  Data","Two datasets answer different questions");
table(s,[["","MixedWM38","WM-811K course subset"],["Unit","52 × 52 map, eight label bits","64 × 64 map, one annotation"],["Cohort","36,890 distinct maps","25,896 distinct maps"],["Grouping","Exact rotations and reflections","1,618 lots; duplicates linked"],["Use","Frozen evaluation and mixture shift","External transfer without fitting"]],64,184,[215,448,487],62);
text(s,"The first benchmark includes generated maps. The second supplies lot identifiers and a different label convention.",65,545,1135,79,27,S);
notes(s,"Explain the source distinction. MixedWM38 has 38,015 rows before excluding 105 undocumented-pixel maps and 1,020 redundant rows. The external source begins with 25,956 maps and contributes 3,791 annotated defective and 22,105 annotated normal maps after the audit.",mixed+" "+external);
}
{
const s=page("02  /  Design","A frozen test and four comparators");
const parts=[["Train","23,512"],["Fit confidence","3,000"],["Set cutoff","3,000"],["Final test","7,378"]];
for(let i=0;i<4;i++){let x=64+i*290;text(s,parts[i][0],x,160,255,34,21,S);text(s,parts[i][1],x,200,250,66,43,N,true,display);box(s,G,x,275,238,3);}
table(s,[["Comparator","Decision rule"],["Engineering library","Combine spatial profiles of single patterns"],["Logistic regression","One linear classifier per defect label"],["38-feature forest","Global, radial, angular and coarse-grid features"],["102-feature forest","Same forest plus 64 local failure densities"]],64,303,[335,815],59);
notes(s,"No exact rotation/reflection group crosses a partition. The two forests have the same 200 trees and seed. The feature ablation isolates the 8 by 8 local failure densities. Lot independence cannot be established within MixedWM38.",study);
}
{
const s=page("03  /  Primary result","Local detail recovered 277 more complete maps");
chart(s,["Library","Logistic","Forest 38","Forest 102"],["templates","logistic_38","forest_38","forest_102"].map(k=>+(100*m.classification[k].exact).toFixed(1)),{left:48,top:176,width:754,height:420},"All labels correct (%)",100);
text(s,"455",855,200,330,83,61,N,true,display);text(s,"previous errors corrected",857,290,345,65,25,S);
text(s,"178",855,390,330,83,61,D,true,display);text(s,"previously correct maps lost",857,478,350,67,25,S);
text(s,"Net gain: "+sum.paired_exact_gain_pp.toFixed(2)+" percentage points on 7,378 maps.",65,604,1130,42,24,N,true);
notes(s,"The proposed forest got 5,874 maps completely right versus 5,597 for the base forest. Report macro-F1 of 0.934 as a second metric. The paired descriptive interval for the gain is 3.09 to 4.39 percentage points. Near-full has only 27 positive maps.",study+" Additional descriptive uncertainty: results/research_summary.json.");
}
{
const s=page("04  /  Review workload","A fixed review budget leaves fewer missed patterns");
table(s,[["Priority rule","Reviewed","Misses per 1,000","All errors per 1,000"],["Failed-die fraction","1,476","110.5","160.5"],["Raw confidence","1,476","67.0","105.4"],["Calibrated confidence","1,476","63.3","103.7"]],65,194,[360,195,276,320],62);
text(s,"27 fewer accepted maps contained a missed defect.",65,489,1140,62,36,N,true,display);
text(s,"Paired reduction: 3.66 per 1,000 inputs (95% interval 0.81–6.24). Reviewer time and downstream yield require operational measurements.",66,573,1135,77,24,S);
notes(s,"All three policies use the same 1,476 referrals. A map counts once when it misses one or more true patterns. The interval for reduction of all residual errors spans zero. The fixed threshold in the live demo is a separate policy with a realized referral rate of 19.1%.",study);
}
{
const s=page("05  /  Stress test","Confidence failed under an unfamiliar mixture");
text(s,"642 / 800",64,198,545,99,65,N,true,display);
text(s,"Complete combinations recovered when training included four-defect mixtures.",67,317,510,126,30,S);
text(s,"4 / 800",663,198,537,99,65,D,true,display);
text(s,"Complete combinations recovered when training included at most three defects.",666,317,522,126,30,S);
box(s,G,64,488,1151,3);
text(s,"Both forests trained on 20,963 maps. All 445 predictions accepted by the withheld model’s calibrated policy missed a true pattern.",66,527,1140,114,28,N);
notes(s,"These are the frozen final-test stress results. Partial recognition remains better than exact recovery: withheld micro-F1 was 0.774. The reference annotation has four patterns. At row 7823 the model omitted Scratch with estimated whole-map correctness around 99.6%.",study);
}
{
const s=page("06  /  Mechanism","Does long-range scratch evidence help?");
await img(s,"mechanism.png",69,165,1140,363,"Die map and actual directional failure densities for row 7823.");
text(s,"Measure sustained failures in narrow strips at 12 orientations. Cross this feature change with joint versus separate defect detectors.",68,548,1137,95,28,S);
notes(s,"The right plot uses normalized failure fractions in three longitudinal parts of each eligible strip. It measures geometry and has no segmentation ground truth. In the follow-up, all models train on the same 15,614 maps and evaluate 651 previously explored development maps with withheld mixtures.",follow+" "+mixed);
}
{
const s=page("07  /  Controlled follow-up","Separate detectors recovered more mixtures");
const methods=["joint_102","joint_138","independent_102","independent_138"];
chart(s,["Joint","Joint + strips","Independent","Independent + strips"],methods.map(k=>+(100*f.models[k].four.exact).toFixed(1)),{left:46,top:172,width:752,height:415},"Complete label sets on 651 maps (%)",50);
const cap=f.models.independent_102_matched.four;
text(s,cap.correct+" / 651",826,222,376,78,50,N,true,display);
text(s,"with 25 trees per label, matching the joint forest’s 200-tree budget.",828,319,365,140,27,S);
text(s,"With 200 trees per label, independent base detectors recovered 243 maps. Adding strips reduced this count to 212.",66,576,1146,79,25,N);
notes(s,"Keep this analysis distinct from the 800 final maps. It is a development follow-up on 651 maps. Explain the two-by-two ablation. The matched-tree comparison was added after the initial results. Equal tree counts address one capacity difference, though the learning objectives still differ.",follow);
}
{
const s=page("08  /  External transfer","Recognition and false flags on WM-811K");
const opts=[["Joint, base","joint_102"],["Joint, strips","joint_138"],["Independent, base","independent_102"],["Independent, strips","independent_138"],["25 trees per label","independent_102_matched"]];
table(s,[["Model","Top one¹","Pattern recall¹","Normal flagged²"],...opts.map(([name,k])=>{let e=f.models[k].external;return [name,fmt(e.top1_given_defect),fmt(e.annotated_pattern_recall),fmt(e.normal_flag_rate)];})],64,167,[376,210,260,305],53);
text(s,"¹ 3,791 annotated defective maps.   ² 22,105 annotated normal maps.",67,514,1135,40,22,S);
text(s,"The prespecified strips-plus-independent contrast gained 2.08 points in top-one recognition and added 5.97 points in normal flags.",66,578,1135,69,25,N);
notes(s,"No external labels were used for training or threshold tuning. For the prespecified contrast, the 95% lot-group bootstrap intervals were 0.54 to 3.78 points for recognition and 5.31 to 6.65 points for normal flags. A single annotated pattern limits interpretation of extra predictions. The supplemental low-tree model result is exploratory.",follow+" "+external);
}
{
const s=page("09  /  Demonstration","The demo applies a fixed review cutoff");
await img(s,"demo.png",49,153,740,450,"Locally tested Gradio review interface with an illustrative input.");
text(s,"0.5852",825,203,370,88,57,N,true,display);
text(s,"Fixed correctness cutoff",827,300,373,56,25,D,true);
text(s,"The original model referred 1,409 of 7,378 test maps. Accepted predictions were 86.8% exactly correct.",828,380,365,188,27,S);
text(s,"Upload a 52 × 52 CSV or NPY die map.",67,615,1110,35,22,S);
notes(s,"Run app.py, choose an example, then upload data/example-ring.csv. Explain that the app serves the original frozen forest and the score concerns the complete eight-label prediction. The follow-up detectors remain research comparators. The demo was exercised through HTTP, API upload and a browser.",study);
}
{
const s=page("10  /  Interpretation","Conditions for using confidence");
text(s,"Familiar mixtures",65,177,539,61,35,D,true,display);
text(s,"At a fixed review workload, calibrated ranking reduced missed-pattern maps. The gain over raw confidence was modest.",66,262,513,201,29,N);
text(s,"Changed mixtures",663,177,538,61,35,D,true,display);
text(s,"Separate detectors improved component recovery. Independent lot-level validation and natural defect prevalence are needed before using these scores in a fab.",664,262,535,229,29,N);
box(s,G,64,523,1152,3);
text(s,"Next evidence: freeze the new model, test fresh lots and measure reviewer outcomes.",65,564,1140,67,28,S);
notes(s,"Conclude with the scope: benchmark review errors and workload are measured, while production yield, cost, and cycle-time gains need operational data. The notebook, source, model, report and demo form the handoff. Codex assisted with implementation, drafting, experimentation and validation.",study+" "+follow+" "+mixed+" "+external);
}
const destination=process.argv[2];
if(!destination)throw new Error("Pass a draft PPTX output path.");
await (await PresentationFile.exportPptx(pres)).save(path.resolve(destination));
