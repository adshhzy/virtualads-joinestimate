// Reuse the complete gallery state exercise, changing only this experiment's stages.
const fs = require('fs');
const path = require('path');
const core = fs.readFileSync(path.join(__dirname, 'qa_third_stage_gallery.js'), 'utf8')
  .replaceAll('joint_refine_result_third_stage', 'joint_refine_result_axis_tilt')
  .replaceAll('stage2,stage3', 'stage2,axis_tilt')
  .replaceAll("['sift','global','marks','field']", "['sift','global','marks','field','hud']");
new Function('require', 'process', core)(require, process);
const folder = process.argv[2] || 'D:/work_data/virtualAds_data/joint_refine_result_axis_tilt/gallery';
const data = JSON.parse(fs.readFileSync(path.join(folder, 'data.json'), 'utf8'));
let pairedStates = 0;
for (const frame of Object.values(data.frames)) {
  for (const name of data.cases) {
    const before = frame.results[name].stage2, after = frame.results[name].axis_tilt;
    if (!after && process.argv.includes('--partial')) continue;
    if (!after) throw new Error('Missing axis model.');
    if (JSON.stringify(before.marks) !== JSON.stringify(after.marks)) throw new Error('Frozen markings changed.');
    for (const result of [before, after]) {
      if (!result.axisTilt || result.axisTilt.length !== 2 || result.axisTilt.some(x => !Number.isFinite(x))) throw new Error('Invalid shared axis.');
      if (!result.worldAngles || result.worldAngles.length !== 3 || result.worldAngles.some(x => !Number.isFinite(x))) throw new Error('Invalid world camera angles.');
      if (!result.camera.some(x => x.startsWith('axis rx/ry'))) throw new Error('Missing axis HUD.');
    }
    pairedStates++;
  }
}
const qaPath = path.join(folder, 'qa.json');
const qa = JSON.parse(fs.readFileSync(qaPath, 'utf8'));
qa.frozenMarkingStatesCompared = pairedStates;
qa.axisAndWorldCameraReadoutsChecked = true;
fs.writeFileSync(qaPath, JSON.stringify(qa, null, 2));
console.log(JSON.stringify({ frozenMarkingStatesCompared: pairedStates, axisAndWorldCameraReadoutsChecked: true }));
