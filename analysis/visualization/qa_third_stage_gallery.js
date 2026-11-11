const fs = require('fs');
const path = require('path');
const vm = require('vm');
const crypto = require('crypto');

const folder = process.argv[2] || 'D:/work_data/virtualAds_data/joint_refine_result_third_stage/gallery';
const partial = process.argv.includes('--partial');
const html = fs.readFileSync(path.join(folder, 'index.html'), 'utf8');
const data = JSON.parse(html.match(/<script id="data" type="application\/json">([\s\S]+?)<\/script>/)[1]);
if (data.ids.length !== 52 || data.cases.length !== 2) throw new Error('Expected two initial-value groups and 52 frames.');

let drawingCalls = 0;
function numeric(...values) {
  if (values.some(value => !Number.isFinite(value))) throw new Error('Nonfinite drawing coordinate.');
  drawingCalls += 1;
}

const context = {
  beginPath() {}, closePath() {}, stroke() {}, fill() {}, save() {}, restore() {},
  moveTo: numeric, lineTo: numeric, arc: numeric, fillRect: numeric, translate: numeric,
  fillText(text, x, y) { numeric(x, y); },
  drawImage() { drawingCalls += 1; },
  measureText(text) { return { width: text.length * 8 }; },
};
const elements = {};
function element(id) {
  if (elements[id]) return elements[id];
  if (id === 'data') return elements[id] = { textContent: JSON.stringify(data) };
  const node = {
    checked: true, value: id === 'layout' ? 'pair' : '', width: 3840, height: 1080, options: [],
    add(option) { this.options.push(option); if (this.value === '') this.value = option.value; },
    getContext() { return context; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 1800, height: 1080 * 1800 / this.width }; },
    toDataURL() { return 'data:image/png;base64,'; },
  };
  Object.defineProperty(node, 'textContent', {
    set(value) { this.text = value; if (value === '') { this.options = []; this.value = ''; } },
    get() { return this.text || ''; },
  });
  elements[id] = node;
  return node;
}
const buttons = [39934, 52006, 52038, 52055, 52104].map(frame => ({ dataset: { f: String(frame) } }));
class FakeImage {
  constructor() { this.complete = false; this.naturalWidth = 0; }
  set src(value) { this.path = value; this.complete = true; this.naturalWidth = 1920; if (this.onload) this.onload(); }
}
const sandbox = {
  document: {
    getElementById: element,
    querySelectorAll() { return buttons; },
    createElement() { return { click() {} }; },
  },
  Image: FakeImage,
  Option: class { constructor(text, value) { this.text = text; this.value = value; } },
  location: { search: '' }, URLSearchParams, console,
};
for (const frame of Object.values(data.frames)) {
  if (!fs.existsSync(path.resolve(folder, frame.image))) throw new Error('Missing native frame.');
  if (!frame.global.length) throw new Error('Missing global anchors.');
}
for (const name of data.cases) {
  if (!data.stages[name].includes('stage2')) throw new Error('Missing second-stage comparison.');
  if (!partial && data.stages[name].join(',') !== 'stage2,stage3') throw new Error('Incomplete stage results.');
  for (const frame of Object.values(data.frames)) {
    for (const stage of data.stages[name]) {
      const result = frame.results[name][stage];
      if (stage === 'stage1' && Object.keys(result.marks).length) throw new Error('Stage 1 has line markers.');
      if (result.projectedGlobal.length !== frame.global.length) throw new Error('Global count mismatch.');
    }
  }
}

const script = html.match(/<script>([\s\S]+?)<\/script>/)[1];
const exercise = `
let renderedStates=0;
for(const name of data.cases){
  el('case').value=name;stages();
  for(const selected of data.stages[name]){
    el('stage').value=selected;
    for(const id of data.ids){
      el('frame').value=id;
      for(const layout of ['pair','overlay']){el('layout').value=layout;show();renderedStates++;}
    }
  }
}
for(const id of ['sift','global','marks','field'])el(id).checked=false;
redraw();
for(const id of ['sift','global','marks','field'])el(id).checked=true;
globalThis.renderedStates=renderedStates;
`;
vm.runInNewContext(script + exercise, sandbox);
const modelCount = Object.values(data.stages).reduce((sum, stages) => sum + stages.length, 0);
const result = {
  cases: data.cases.length, frames: data.ids.length, models: modelCount,
  frameStageStates: modelCount * data.ids.length, renderedStates: sandbox.renderedStates,
  drawingCalls, htmlSha256: crypto.createHash('sha256').update(html).digest('hex'),
  method: 'Executed all case/stage/frame states in both layouts with a mock DOM/canvas, checked finite drawing coordinates, images and global counts.',
};
fs.writeFileSync(path.join(folder, 'qa.json'), JSON.stringify(result, null, 2));
console.log(JSON.stringify(result));

