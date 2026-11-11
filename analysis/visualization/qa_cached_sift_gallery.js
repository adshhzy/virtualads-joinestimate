const fs=require('fs'),path=require('path');
const source=fs.readFileSync(path.join(__dirname,'qa_third_stage_gallery.js'),'utf8')
  .replaceAll('joint_refine_result_third_stage','joint_refine_result_cached_sift')
  .replaceAll("includes('stage2')","includes('baseline')")
  .replaceAll("'stage2,stage3'","'baseline,cached'")
  .replaceAll("['sift','global','marks','field']","['sift','global','marks','field','hud']");
new Function('require','process',source)(require,process);
const folder=process.argv[2]||'D:/work_data/virtualAds_data/joint_refine_result_cached_sift/gallery';
const data=JSON.parse(fs.readFileSync(path.join(folder,'data.json'),'utf8'));
let states=0,changedSiftFrames=0,changedMarkingFrames=0;
for(const frame of Object.values(data.frames))for(const name of data.cases){
  const before=frame.results[name].baseline,after=frame.results[name].cached;
  if(!after&&process.argv.includes('--partial'))continue;
  if(!after)throw new Error('Missing cache-only result');
  for(const result of [before,after]){
    if(!Array.isArray(result.siftLegacy)||!Array.isArray(result.siftExtra))throw new Error('Missing panel-specific SIFT');
    if(result.siftPairsTotal<1||result.siftMatchesTotal<1||result.siftEndpoints<1)throw new Error('Missing graph counts');
    if(!fs.existsSync(path.join(folder,'pairs_'+name+'_'+(result===before?'baseline':'cached'),'sift_pairs.html')))throw new Error('Missing graph gallery');
  }
  if(JSON.stringify([before.siftLegacy,before.siftExtra])!==JSON.stringify([after.siftLegacy,after.siftExtra]))changedSiftFrames++;
  if(JSON.stringify(before.marks)!==JSON.stringify(after.marks))changedMarkingFrames++;
  states++;
}
const qaPath=path.join(folder,'qa.json'),qa=JSON.parse(fs.readFileSync(qaPath,'utf8'));
Object.assign(qa,{panelSpecificSiftStatesChecked:states,changedSiftFrames,changedMarkingFrames});
fs.writeFileSync(qaPath,JSON.stringify(qa,null,2));
console.log(JSON.stringify({panelSpecificSiftStatesChecked:states,changedSiftFrames,changedMarkingFrames}));
