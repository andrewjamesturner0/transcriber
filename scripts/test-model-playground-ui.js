#!/usr/bin/env node

const fs = require('fs');
const path = require('path');
const vm = require('vm');
const catalogue = require('../lib/model-catalogue');

const root = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'renderer', 'index.html'), 'utf8');
const renderer = fs.readFileSync(path.join(root, 'renderer', 'renderer.js'), 'utf8');
const styles = fs.readFileSync(path.join(root, 'renderer', 'style.css'), 'utf8');
const chooserSource = fs.readFileSync(path.join(root, 'renderer', 'model-chooser.js'), 'utf8');
const sandbox = { window: {} };
vm.createContext(sandbox);
vm.runInContext(chooserSource, sandbox, { filename: 'model-chooser.js' });
const chooser = sandbox.window.modelChooser;
const models = catalogue.listPresentationModels();

let passed = 0;
let failed = 0;

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function test(name, fn) {
  try {
    fn();
    console.log(`  PASS: ${name}`);
    passed++;
  } catch (error) {
    console.log(`  FAIL: ${name} -- ${error.message}`);
    failed++;
  }
}

console.log('Model playground UI tests\n');

test('default model area is a quiet summary without a native select', () => {
  assert(html.includes('id="model-summary-title"'), 'model summary is missing');
  assert(html.includes('id="btn-model-details"'), 'Details action is missing');
  assert(html.includes('id="btn-model-change"'), 'Change action is missing');
  assert(!html.includes('id="model-select"'), 'native model select should be removed');
  assert(!html.includes('id="estimate-banner"'), 'estimate dashboard should be removed');
  assert(!html.includes('id="backend-badge"'), 'backend badge should be removed');
});

test('main flow order is Model, Job options, Audio Files, then Transcribe', () => {
  const positions = [
    html.indexOf('id="model-section-label"'),
    html.indexOf('id="job-options-label"'),
    html.indexOf('>Audio Files<'),
    html.indexOf('id="btn-transcribe"'),
  ];
  assert(positions.every((position) => position >= 0), 'a main flow section is missing');
  assert(positions.every((position, index) => index === 0 || position > positions[index - 1]), 'main flow order is wrong');
});

test('three task-first suggestions resolve to the intended catalogue models in order', () => {
  const suggestions = chooser.suggestions(models);
  assert(suggestions.map(({ model }) => model.id).join(',')
    === 'parakeet-tdt-0.6b-v3,cohere-transcribe-03-2026,large-v3', 'wrong models in the shortlist');
  assert(suggestions.map(({ label }) => label).join(',')
    === 'Everyday,Highest accuracy,Translation and speaker labels', 'wrong labels in the shortlist');
});

function withInstalled(...modelIds) {
  return models.map((model) => ({ ...model, downloaded: modelIds.includes(model.id) }));
}

test('startup favours installed Parakeet, Whisper Small, then bundled Tiny English', () => {
  assert(chooser.chooseInitialModel(withInstalled('small', 'tiny.en', 'parakeet-tdt-0.6b-v3')).id
    === 'parakeet-tdt-0.6b-v3', 'installed Parakeet should be first');
  assert(chooser.chooseInitialModel(withInstalled('small', 'tiny.en')).id
    === 'small', 'installed Whisper Small should be the first fallback');
  assert(chooser.chooseInitialModel(withInstalled('tiny.en')).id
    === 'tiny.en', 'bundled Tiny English should work immediately on a clean install');
  assert(chooser.chooseInitialModel(withInstalled('medium')).id
    === 'medium', 'an installed legacy model should beat a pending download');
  assert(chooser.chooseInitialModel(withInstalled()).id
    === 'parakeet-tdt-0.6b-v3', 'desktop should offer an explicit download when no model is installed');
});

test('refresh preserves a selected legacy model and avoids an unavailable installed runtime', () => {
  const installed = withInstalled('parakeet-tdt-0.6b-v3', 'medium', 'moss-transcribe-diarize');
  assert(chooser.chooseInitialModel(installed, 'medium').id === 'medium', 'a valid selection should be kept');
  assert(chooser.chooseInitialModel(installed, 'cohere-transcribe-03-2026').id === 'cohere-transcribe-03-2026',
    'refresh should preserve a selected model while its download is pending');
  assert(chooser.chooseInitialModel(withInstalled('tiny.en'), 'medium').id === 'tiny.en',
    'refresh should fall back if an installed legacy model was removed');
  assert(chooser.chooseInitialModel(installed, 'moss-transcribe-diarize').id === 'parakeet-tdt-0.6b-v3',
    'a deferred runtime should never become the job model');
});

test('Installed models includes bundled, legacy and deferred files on disk and searches only those', () => {
  const installed = chooser.installedModels(withInstalled('tiny.en', 'medasr', 'moss-transcribe-diarize'));
  assert(installed.map((model) => model.id).join(',') === 'tiny.en,medasr,moss-transcribe-diarize',
    'installed models should reflect model files on disk');
  assert(chooser.filterModels(installed, 'medical').some((model) => model.id === 'medasr'), 'medical search should find installed MedASR');
  assert(chooser.filterModels(installed, 'zh').some((model) => model.id === 'moss-transcribe-diarize'), 'language search should find installed MOSS');
  assert(chooser.filterModels(installed, 'moonshine').length === 0, 'search should exclude an uninstalled model');
});

test('details layer contains the locked facts and a deferred MOSS action', () => {
  for (const label of ['Best for', 'Download size', 'Languages', 'Timing', 'Expected memory', 'Engine', 'Licence', 'Source']) {
    assert(renderer.includes(`['${label}'`), `${label} detail is missing`);
  }
  assert(renderer.includes("'Unavailable in this release'"), 'deferred model state is missing');
  assert(renderer.includes('model.knownIssues.join'), 'material warnings are missing');
});

test('dialog has modal semantics, transition focus, focus trap, Escape and focus restoration', () => {
  assert(html.includes('role="dialog"'), 'dialog role is missing');
  assert(html.includes('aria-modal="true"'), 'modal state is missing');
  assert(renderer.includes("event.key !== 'Tab'"), 'focus trap is missing');
  assert(renderer.includes('focusModelDialogControl('), 'view transitions should move focus to a stable control');
  assert(renderer.includes('!modelDialog.contains(document.activeElement)'), 'focus trap should recover focus from outside the dialog');
  assert(renderer.includes("event.key === 'Escape'"), 'Escape handling is missing');
  assert(renderer.includes('restore.focus()'), 'focus restoration is missing');
});

test('selection changes only through an explicit suggestion or Choose action', () => {
  const assignments = renderer.match(/selectedModelId = model\.id/g) || [];
  assert(assignments.length === 1, `expected one selection assignment, got ${assignments.length}`);
  assert(renderer.includes("'Choose this model'"), 'details confirmation is missing');
});

test('job options disclose core controls before advanced controls', () => {
  const core = ['job-mode-select', 'source-language-select', 'target-language-select', 'speaker-labels-toggle'];
  const advanced = ['expected-speakers-select', 'reduce-repeated-text-toggle'];
  for (const id of [...core, ...advanced]) assert(html.includes(`id="${id}"`), `${id} is missing`);
  assert(html.indexOf('id="btn-advanced-options"') > html.indexOf('id="speaker-labels-toggle"'), 'advanced disclosure is too early');
  assert(html.indexOf('id="expected-speakers-select"') > html.indexOf('id="btn-advanced-options"'), 'advanced fields should follow disclosure');
});

test('Settings retains global setup and logs but excludes per-job controls', () => {
  const settingsMarkup = html.slice(html.indexOf('id="menu-dropdown"'), html.indexOf('</header>'));
  assert(settingsMarkup.includes('id="processing-device-select"'), 'global device preference should remain in Settings');
  assert(settingsMarkup.includes('id="diarize-options"'), 'pyannote setup should remain in Settings');
  assert(settingsMarkup.includes('id="hf-token-input"'), 'Hugging Face setup should remain in Settings');
  assert(settingsMarkup.includes('id="diarize-setup-status"'), 'pyannote setup status should remain in Settings');
  assert(settingsMarkup.includes('id="btn-open-log"'), 'Open Log File should remain in Settings');
  assert(settingsMarkup.includes('id="btn-open-log-folder"'), 'Open Log Folder should remain in Settings');
  assert(!settingsMarkup.includes('anti-corruption-toggle'), 'repetition control should not be in Settings');
  assert(!settingsMarkup.includes('diarize-toggle'), 'speaker label control should not be in Settings');
  assert(!settingsMarkup.includes('num-speakers-select'), 'speaker count should not be in Settings');
  assert(renderer.includes('window.api.deriveJobOptions'), 'renderer should use shared option derivation');
});

test('queue renders untrusted file data and failure reasons as text', () => {
  assert(renderer.includes("name.textContent = item.fileName"), 'queue should render file names as text');
  assert(renderer.includes("name.title = item.filePath"), 'queue should assign paths without HTML interpolation');
  assert(renderer.includes("itemStatus.textContent = item.error || item.status"), 'queue should show the per-file error as text');
  assert(!renderer.includes('item.error ? escapeHtml(item.error)'), 'queue failures should not use HTML interpolation');
});

test('run state is snapshotted once and model controls are locked', () => {
  assert(renderer.includes('const runModelId = selectedModelId;'), 'run model snapshot is missing');
  assert(renderer.includes('Object.freeze({ ...jobOptionsView.effective })'), 'run option snapshot is missing');
  assert(renderer.includes('modelId: runModelId'), 'transcription should use the model snapshot');
  assert(renderer.includes('options: runOptions'), 'transcription should use the option snapshot');
  assert(renderer.includes('btnModelChange.disabled = running'), 'model Change should lock during a run');
  assert(renderer.includes('btnModelDetails.disabled = running'), 'model Details should lock during a run');
  assert(renderer.includes('btnConfigureOptions.disabled = running'), 'Configure should lock during a run');
  assert(renderer.includes('btnAdvancedOptions.disabled = true'), 'Advanced options should lock during a run');
  for (const control of [
    'jobModeSelect',
    'sourceLanguageSelect',
    'targetLanguageSelect',
    'speakerLabelsToggle',
    'expectedSpeakersSelect',
    'reduceRepeatedTextToggle',
  ]) {
    assert(renderer.includes(`${control}.disabled = transcriptionRunning`), `${control} should retain the run lock when rendered`);
  }
  assert(renderer.includes('} else {\n    onModelChange();'), 'completion should rederive capability states');
});

test('finishing a run consumes successes, keeps errors and gates empty output', () => {
  assert(renderer.includes('queue.finishRun(runResults)'), 'renderer should explicitly finish each queue run');
  assert(renderer.includes("item.status === 'done' && typeof item.result === 'string' && item.result.trim()"), 'output should require current non-empty text');
  assert(renderer.includes('outputSection.hidden = !hasOutput'), 'empty current runs should not expose output');
  assert(renderer.includes('btnSave.disabled = !hasOutput'), 'Save should require current output');
});

test('gated downloads require boolean HF setup state without exposing a token', () => {
  assert(renderer.includes('let hfTokenConfigured = false;'), 'defensive HF setup state is missing');
  assert(renderer.includes('if (!model || (model.gated && !hfTokenConfigured)) return;'), 'gated download guard is missing');
  assert(renderer.includes("['Access', 'Accept access terms on Hugging Face', model.accessUrl]"), 'gated access link is missing');
  assert(!renderer.includes('settings.hfToken;'), 'renderer must not receive a saved token');
});

test('untrusted renderer values do not use HTML interpolation', () => {
  for (const value of ['item.fileName', 'item.filePath', 'item.error', 'msg', 'result.fileName', 'result.text', 'seg.text', 'lic.name', 'lic.description', 'lic.text']) {
    assert(!new RegExp(`innerHTML\\s*=.*\\$\\{[^}]*${value.replace('.', '\\.')}`).test(renderer), `${value} reaches innerHTML`);
  }
});

test('responsive, reduced-motion and focus contracts are present', () => {
  assert(styles.includes('@media (max-width: 560px)'), 'narrow layout is missing');
  assert(styles.includes('align-items: end'), 'narrow model sheet should be bottom aligned');
  assert(styles.includes('@media (prefers-reduced-motion: reduce)'), 'reduced motion is missing');
  assert(styles.includes(':focus-visible'), 'visible keyboard focus is missing');
  assert(styles.includes('[hidden] { display: none !important; }'), 'hidden states must override component display');
});

test('plain and speaker-labelled output keep one copy and save source', () => {
  assert(renderer.includes('transcriptEl.value = results.map'), 'rich output should keep a plain-text copy');
  assert((renderer.match(/const text = transcriptEl\.value;/g) || []).length === 2, 'copy and save should use the plain-text value');
  assert(renderer.includes("container.setAttribute('tabindex', '0')"), 'speaker-labelled output should be keyboard focusable');
});

console.log(`\n${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
