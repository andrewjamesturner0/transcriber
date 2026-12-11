// Transcriber - local audio/video transcription
// Copyright (C) 2026 Andrew James Turner
// Licensed under the GNU General Public License v3.0
// See LICENSE for the full licence text.

/**
 * Transcription pipeline runner.
 *
 * Converts audio and runs the selected engine, then uses available word
 * timings and pyannote to label speakers when requested.
 *
 * Exports:
 *   createTranscriptionRunner({ capabilities, paths, spawn, log, tmpDir? })
 *     -> { runTranscription({ filePath, modelId, options, signal, onProgress, onDiarizeProgress }) }
 */

const path = require('path');
const fs = require('fs');
const os = require('os');
const { createModelStore } = require('./model-store');
const { assignSpeakers } = require('./diarize-merge');
const {
  normaliseWhisperWords, normaliseModelWords, alignmentLanguage, buildAlignmentInput, applyForcedAlignment,
} = require('./transcript-timing');
const { createWhisperRunner } = require('./whisper-runner');
const { createTranscribeRunner } = require('./transcribe-runner');
const { createTranscribeWorkerClient } = require('./transcribe-worker-client');
const { validateJobOptions } = require('./models');
const { _runProcess, runJsonHelper } = require('./_subprocess');

// ---------------------------------------------------------------------------
// Internal: FFmpeg step
// ---------------------------------------------------------------------------

const VIDEO_EXTENSIONS = ['mp4', 'mov', 'avi', 'mkv', 'wmv', 'flv', '3gp'];

function _runFfmpeg(ffmpegBinary, filePath, tmpWav, deps, signal, onProgress) {
  const ext = path.extname(filePath).slice(1).toLowerCase();
  const isVideo = VIDEO_EXTENSIONS.includes(ext);
  onProgress(isVideo ? 'Extracting audio...' : 'Converting audio...');
  return _runProcess(ffmpegBinary, [
    '-i', filePath,
    '-ar', '16000',
    '-ac', '1',
    '-c:a', 'pcm_s16le',
    '-y', tmpWav,
  ], { ...deps, signal });
}

// ---------------------------------------------------------------------------
// Internal: Python helper output
// ---------------------------------------------------------------------------

function _isTimeline(list) {
  return Array.isArray(list) && list.every((s) => s && typeof s.start === 'number' &&
    typeof s.end === 'number' && s.speaker !== undefined && s.speaker !== null);
}

/**
 * Validate lib/diarize.py output (design decision D2). Returns
 * { regular, exclusive, info }. A bare array from an older helper is a
 * regular timeline; exclusive is never invented from the regular one.
 */
function _readDiarizeResult(parsed) {
  if (Array.isArray(parsed)) {
    if (!_isTimeline(parsed)) throw new Error('Malformed diarization output');
    return { regular: parsed, exclusive: null, info: { legacy: true } };
  }
  if (!parsed || parsed.format !== 'transcriber-diarization' || parsed.version !== 1) {
    throw new Error('Unrecognised diarization output format');
  }
  if (!_isTimeline(parsed.regular)) throw new Error('Malformed diarization output: regular timeline');
  const exclusive = parsed.exclusiveAvailable && parsed.exclusive !== null ? parsed.exclusive : null;
  if (exclusive !== null && !_isTimeline(exclusive)) {
    throw new Error('Malformed diarization output: exclusive timeline');
  }
  const { regular: _r, exclusive: _e, ...info } = parsed;
  return { regular: parsed.regular, exclusive, info };
}

// ---------------------------------------------------------------------------
// Internal: forced alignment (design decision D3)
// ---------------------------------------------------------------------------

const ALIGNMENT_VALUES = ['whisper', 'forced', 'model'];

function _readAlignmentResult(parsed, input) {
  if (!parsed || parsed.format !== 'transcriber-alignment' || parsed.version !== 1 || !Array.isArray(parsed.segments)) {
    throw new Error('Unrecognised alignment output format');
  }
  const expected = new Map(input.segments.map((seg) => [seg.index, seg.words.length]));
  for (const seg of parsed.segments) {
    if (!expected.has(seg.index) || !Array.isArray(seg.words) || seg.words.length !== expected.get(seg.index)) {
      throw new Error('Malformed alignment output: word count does not match input');
    }
  }
  return parsed;
}

/**
 * Run lib/align.py on the same WAV. Returns the validated alignment output.
 * Throws on any failure; the caller decides the fallback (Cancelled must
 * always propagate).
 */
async function _runAlignment(wavPath, input, python, alignScriptPath, tmpDir, deps, signal, onDiarizeProgress) {
  if (!python) throw new Error('Python not found');
  if (!fs.existsSync(alignScriptPath)) throw new Error('Alignment script not found');

  const inputJson = path.join(tmpDir, 'align-input.json');
  const outputJson = path.join(tmpDir, 'align-output.json');
  const args = [...python.args, alignScriptPath, '--audio', wavPath, '--input', inputJson, '--output', outputJson];

  try {
    fs.writeFileSync(inputJson, JSON.stringify(input), { mode: 0o600 });
    await runJsonHelper(python.command, args, {
      ...deps,
      signal,
      onMessage: (m) => {
        if (!m.error && m.message) onDiarizeProgress({ message: m.message, percent: m.percent });
      },
    });
    return _readAlignmentResult(JSON.parse(fs.readFileSync(outputJson, 'utf-8')), input);
  } finally {
    try { fs.unlinkSync(inputJson); } catch (_) {}
    try { fs.unlinkSync(outputJson); } catch (_) {}
  }
}

// ---------------------------------------------------------------------------
// Internal: diarization
// ---------------------------------------------------------------------------

async function _runDiarization(wavPath, options, python, diarizeScriptPath, tmpDir, deps, signal, onDiarizeProgress) {
  const { numSpeakers } = options;

  if (!python) throw new Error('Python not found');

  if (!fs.existsSync(diarizeScriptPath)) throw new Error('Diarization script not found');

  const outputJson = path.join(tmpDir, 'diarization.json');
  // Inference is cache-only (D2), so no token is passed to the helper.
  const args = [...python.args, diarizeScriptPath, '--audio', wavPath, '--output', outputJson];
  if (numSpeakers) args.push('--num-speakers', String(numSpeakers));

  try {
    await runJsonHelper(python.command, args, {
      ...deps,
      signal,
      onMessage: (m) => {
        if (m.error) onDiarizeProgress({ error: m.error, code: m.code });
        else if (m.message) onDiarizeProgress({ message: m.message, percent: m.percent });
      },
    });
    return _readDiarizeResult(JSON.parse(fs.readFileSync(outputJson, 'utf-8')));
  } finally {
    try { fs.unlinkSync(outputJson); } catch (_) {}
  }
}

// ---------------------------------------------------------------------------
// Public factory
// ---------------------------------------------------------------------------

/**
 * Create a transcription runner with long-lived dependencies bound once.
 *
 * @param {object}   opts
 * @param {object}   opts.capabilities - Capabilities instance (getActiveBackend, isDtwSupported, disableDtw, disableGpu, getPythonSpawn)
 * @param {object}   opts.paths        - path resolver (getWhisperBinary, getFfmpegBinary, getResourcePath, makeEnvWithLibPath)
 * @param {Function} opts.spawn        - child_process.spawn (or mock)
 * @param {Function} opts.log          - log writer
 * @param {string}   [opts.tmpDir]     - temp directory (defaults to os.tmpdir())
 * @param {object}   [opts.modelStore] - explicit model metadata/path lookup; default uses injected resource paths
 * @returns {{ runTranscription: Function }}
 */
function createTranscriptionRunner({ capabilities, paths, spawn, log, tmpDir, modelStore }) {
  const _tmpDir = tmpDir || os.tmpdir();
  const models = modelStore || createModelStore({ bundledDir: paths.getResourcePath('models') });
  const _deps = { spawn, makeEnvWithLibPath: paths.makeEnvWithLibPath, log };
  const whisperRunner = createWhisperRunner({ capabilities, paths, spawn, log, tmpDir: _tmpDir });
  let workerClient;
  let transcribeRunner;

  /**
   * Run the full transcription pipeline.
   *
   * @param {object}        params
   * @param {string}        params.filePath           - path to the input audio/video file
   * @param {string}        params.modelId            - model identifier (defaults to 'tiny.en')
   * @param {object}        [params.options]          - { diarization, antiCorruption, numSpeakers, outputJson,
   *                                                      alignment: 'whisper' (default) | 'forced', dtw: false (default) }
   * @param {AbortSignal}   [params.signal]           - abort signal
   * @param {Function}      params.onProgress         - status message callback (msg: string)
   * @param {Function}      params.onDiarizeProgress  - diarization progress callback (data: object)
   * @returns {Promise<{ text: string, json?: object, transcript: object }>} canonical text, optional evaluation JSON and GUI structure
   */
  async function runTranscription({ filePath, modelId, options, signal, onProgress, onDiarizeProgress }) {
    const resolvedId = modelId || 'tiny.en';
    const modelSpec = models.getModel(resolvedId);
    const modelPath = models.getModelPath(resolvedId);
    const useTranscribeCpp = modelSpec.engine === 'transcribe.cpp';
    if (modelSpec.runtimeAvailable === false) {
      throw new Error(`${modelSpec.displayName} is deferred in this release of Transcriber.`);
    }
    const customLanguageOptions = options && (options.sourceLanguage || options.targetLanguage || options.jobMode);
    let effectiveOptions = options;
    if (useTranscribeCpp || customLanguageOptions) {
      const validation = validateJobOptions(resolvedId, options);
      if (!validation.valid) {
        const { code, message } = validation.errors[0];
        throw Object.assign(new Error(message), { code });
      }
      effectiveOptions = { ...options, ...validation.effective };
    }

    const ffmpegBin = paths.getFfmpegBinary();
    const requiredPaths = [['ffmpeg', ffmpegBin], ['model', modelPath]];
    let workerLaunch;
    if (useTranscribeCpp) {
      workerLaunch = paths.getTranscribeWorkerLaunch();
      requiredPaths.push(['transcribe worker', workerLaunch.args[0]]);
    } else {
      const backend = capabilities.getActiveBackend();
      let whisperBin = paths.getWhisperBinary(backend);
      if (!fs.existsSync(whisperBin) && backend === 'vulkan') {
        whisperBin = paths.getWhisperBinary('cpu');
      }
      requiredPaths.splice(1, 0, ['whisper-cli', whisperBin]);
    }
    for (const [name, p] of requiredPaths) {
      if (!fs.existsSync(p) || (name === 'model' && (!fs.statSync(p).isFile() || fs.statSync(p).size === 0))) {
        throw new Error(`${name} not found at ${p}. Run "npm run setup" first.`);
      }
    }

    const diarization = !!(effectiveOptions?.speakerLabels ?? options?.diarization);
    const outputJson = !!(options && options.outputJson);
    const alignment = options?.alignment || (useTranscribeCpp ? 'model' : 'whisper');
    if (!ALIGNMENT_VALUES.includes(alignment)) {
      throw new Error(`Unknown alignment "${alignment}"`);
    }
    if (useTranscribeCpp !== (alignment === 'model')) {
      throw new Error(useTranscribeCpp ? 'This model uses its own word timings' : 'Use Whisper timing or forced alignment for this model');
    }
    if (alignment === 'forced' && !diarization) {
      throw new Error('Forced alignment needs speaker diarisation');
    }

    if (options && options.dtw) {
      if (useTranscribeCpp) throw new Error('DTW is only available for Whisper models');
      if (!diarization || alignment === 'forced') {
        throw new Error('DTW needs speaker diarisation with Whisper timing');
      }
      if (modelSpec.tdrz || !modelSpec.dtwPreset) {
        throw new Error('DTW needs a Whisper model with a DTW preset');
      }
    }

    const jobDir = fs.mkdtempSync(path.join(_tmpDir, 'transcriber-'));
    const tmpWav = path.join(jobDir, 'input.wav');
    const whisperJsonPrefix = path.join(jobDir, 'whisper');
    const transcript = {
      version: 1, kind: modelSpec.tdrz ? 'tinydiarize' : 'plain',
      blocks: [], speakers: [], attribution: null, alignment: null, warnings: [],
    };

    try {
      // Step 1: Convert to 16kHz mono WAV
      await _runFfmpeg(ffmpegBin, filePath, tmpWav, _deps, signal, onProgress);

      let output;
      let nativeResult;
      let dtw;
      if (useTranscribeCpp) {
        // Try Vulkan via the native worker, independently of whisper-cli.
        const preferVulkan = capabilities.getBackendPreference() !== 'cpu' && modelSpec.backends.includes('vulkan');
        const backend = preferVulkan ? 'vulkan' : 'cpu';
        if (!transcribeRunner) {
          workerClient = createTranscribeWorkerClient({ launch: workerLaunch, spawn, log });
          transcribeRunner = createTranscribeRunner({ workerClient });
        }
        ({ output, result: nativeResult } = await transcribeRunner.transcribe({
          modelSpec, modelPath, wavPath: tmpWav,
          options: { ...effectiveOptions, backend }, signal, onProgress,
        }));
      } else {
        if (workerClient) await workerClient.unload();

        // WhisperRunner owns backend selection and retry policy.
        ({ output, dtw } = await whisperRunner.transcribe({
          modelSpec, modelPath, wavPath: tmpWav,
          options: { ...effectiveOptions, diarization, outputJson, alignment },
          signal, onProgress, jsonPrefix: whisperJsonPrefix,
        }));
      }

      // Step 3: If diarization enabled, run pyannote and merge
      if (diarization && !(modelSpec && modelSpec.tdrz)) {
        try {
          const whisperJsonPath = whisperJsonPrefix + '.json';
          const whisperJson = useTranscribeCpp ? null : JSON.parse(fs.readFileSync(whisperJsonPath, 'utf-8'));
          let timed = useTranscribeCpp ? normaliseModelWords(nativeResult) : normaliseWhisperWords(whisperJson);
          // Release inference buffers before pyannote loads its own model.
          if (useTranscribeCpp) await workerClient.unload();

          const python = await capabilities.getPythonSpawn();
          let alignmentInfo = { requested: alignment, status: alignment === 'forced' ? 'pending' : 'not-requested' };

          // Step 3a: optional forced alignment of the same words. Failure keeps
          // Whisper timing and says so once; cancellation always propagates.
          if (alignment === 'forced') {
            const language = alignmentLanguage(whisperJson, resolvedId);
            try {
              if (!language) throw new Error('language-unknown');
              onProgress('Matching words to the audio...');
              const input = buildAlignmentInput(timed.words, whisperJson, { language });
              const alignScriptPath = paths.getResourcePath(path.join('lib', 'align.py'));
              const aligned = await _runAlignment(tmpWav, input, python, alignScriptPath,
                jobDir, _deps, signal, onDiarizeProgress);
              timed = applyForcedAlignment(timed.words, aligned);
              const { segments: _s, ...meta } = aligned;
              alignmentInfo = { requested: alignment, status: 'aligned', language, ...meta };
            } catch (err) {
              if (err.message === 'Cancelled') throw err;
              log(`[ALIGN-FAIL] ${err.message}`);
              const warning = `Word alignment failed (${err.message}), using Whisper word timings`;
              onProgress(warning);
              transcript.warnings.push(warning);
              alignmentInfo = { requested: alignment, status: 'failed', language, reason: err.message };
            }
          }
          transcript.alignment = alignmentInfo;

          onProgress('Identifying speakers...');
          const diarizeScriptPath = paths.getResourcePath(path.join('lib', 'diarize.py'));
          const diarized = await _runDiarization(tmpWav, {
            numSpeakers: effectiveOptions?.expectedSpeakers ?? options?.numSpeakers,
          },
            python, diarizeScriptPath, jobDir, _deps, signal, onDiarizeProgress);

          const attribution = assignSpeakers(timed, { regular: diarized.regular, exclusive: diarized.exclusive });
          const merged = attribution.text;
          const { text: _text, ...evidence } = attribution;
          Object.assign(transcript, {
            kind: 'speaker-labelled', blocks: attribution.blocks,
            speakers: attribution.speakers, attribution: evidence,
          });
          if (outputJson) {
            // `whisper`, `diarize` (regular timeline) and `merged` keep their
            // original meaning; the other keys are additive (D1, D2).
            return {
              text: merged,
              transcript,
              json: {
                ...(useTranscribeCpp ? nativeResult : { whisper: whisperJson }),
                diarize: diarized.regular,
                merged,
                diarizeExclusive: diarized.exclusive,
                diarizeInfo: diarized.info,
                speakerAttribution: {
                  ...evidence,
                  ...(useTranscribeCpp ? {} : { whisperDtw: dtw || null }),
                  alignment: alignmentInfo,
                },
              },
            };
          }
          return { text: merged, transcript };
        } catch (err) {
          log(`[DIARIZE-FAIL] ${err.message}\n${err.stack || ''}`);
          if (err.message === 'Cancelled') throw err;
          const warning = `Speaker labelling failed (${err.message}), using plain transcript`;
          onProgress(warning);
          transcript.warnings.push(warning);
          if (!useTranscribeCpp) return { text: output.trim(), transcript };
        }
      }

      if (outputJson && useTranscribeCpp) {
        const json = transcript.warnings.length ? { ...nativeResult, warnings: transcript.warnings } : nativeResult;
        return { text: output.trim(), json, transcript };
      }

      if (outputJson) {
        const whisperJsonPath = whisperJsonPrefix + '.json';
        const whisperJson = JSON.parse(fs.readFileSync(whisperJsonPath, 'utf-8'));
        return { text: output.trim(), json: whisperJson, transcript };
      }
      return { text: output.trim(), transcript };
    } finally {
      fs.rmSync(jobDir, { recursive: true, force: true });
    }
  }

  return { runTranscription, shutdown: () => workerClient?.shutdown() };
}

module.exports = { createTranscriptionRunner, _readDiarizeResult, _readAlignmentResult };
