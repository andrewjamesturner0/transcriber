const { createTranscriptResult } = require('./transcript-result');
const { getMonoWavDuration, monoWavRanges } = require('../worker/wav.cjs');

function checkCancelled(signal, result) {
  if (signal?.aborted || result?.aborted) {
    throw Object.assign(new Error('Cancelled'), { code: 'CANCELLED' });
  }
}

function truncatedOutput(modelSpec, part, cause) {
  const location = part == null ? '' : ` in part ${part} of the recording`;
  const error = new Error(`${modelSpec.displayName} stopped before finishing${location}.`, { cause });
  return Object.assign(error, { code: 'OUTPUT_TRUNCATED' });
}

function createTranscribeRunner({ workerClient }) {
  let nextJobId = 1;

  function normalizeTimedRecords(records) {
    if (!Array.isArray(records) || records.length === 0) return undefined;
    return records.map(({ t0Ms, t1Ms, ...record }) => ({
      ...record,
      ...(t0Ms != null ? { startMs: t0Ms } : {}),
      ...(t1Ms != null ? { endMs: t1Ms } : {}),
    }));
  }

  function mapOptions(modelSpec, options = {}) {
    const mapped = {
      task: options.jobMode || 'transcribe',
      timestamps: options.speakerLabels ? 'word' : modelSpec.timestampLevel,
    };
    if (options.sourceLanguage && options.sourceLanguage !== 'auto') mapped.language = options.sourceLanguage;
    if (options.targetLanguage) mapped.targetLanguage = options.targetLanguage;
    return mapped;
  }

  async function transcribeBounded(params, modelSpec, onProgress) {
    const text = [];
    const backends = new Set();
    let backend = params.backend;
    let part = 0;
    for (const sampleRange of monoWavRanges(params.wavPath, modelSpec.chunkLimitSeconds)) {
      checkCancelled(params.signal);
      part += 1;
      const step = sampleRange ? `Transcribing part ${part}` : 'Transcribing';
      onProgress(`${step} (${backend === 'vulkan' ? 'GPU' : 'CPU'})...`);
      let raw;
      try {
        raw = await workerClient.transcribe({ ...params, backend, sampleRange });
      } catch (error) {
        checkCancelled(params.signal, { aborted: error.code === 'Aborted' });
        if (error.code !== 'OutputTruncated') throw error;
        throw truncatedOutput(modelSpec, sampleRange ? part : null, error);
      }
      checkCancelled(params.signal, raw);
      if (raw.truncated) throw truncatedOutput(modelSpec, sampleRange ? part : null);
      if (!sampleRange) return raw;
      backend = raw.backend || backend;
      backends.add(backend);
      if (raw.text?.trim()) text.push(raw.text.trim());
    }
    return { text: text.join('\n'), backend: backends.size > 1 ? 'mixed' : backend };
  }

  async function transcribe({ modelSpec, modelPath, wavPath, options, signal, onProgress }) {
    if (modelSpec.runtimeAvailable === false) {
      const error = new Error(`${modelSpec.displayName} is deferred in this release of Transcriber.`);
      error.code = 'MODEL_DEFERRED';
      throw error;
    }
    if (modelSpec.audioLimitSeconds != null && getMonoWavDuration(wavPath) > modelSpec.audioLimitSeconds) {
      throw Object.assign(new Error(`${modelSpec.displayName} supports recordings up to ${modelSpec.audioLimitSeconds} seconds.`), {
        code: 'AUDIO_LIMIT_EXCEEDED',
      });
    }
    const backend = options && options.backend || 'cpu';
    const jobId = `transcribe-${nextJobId++}`;
    const params = {
      modelPath,
      backend,
      wavPath,
      options: mapOptions(modelSpec, options),
      jobId,
      signal,
      supportsCpu: modelSpec.backends.includes('cpu'),
    };
    let raw;
    if (modelSpec.chunkLimitSeconds) {
      checkCancelled(signal);
      raw = await transcribeBounded(params, modelSpec, onProgress);
    } else {
      onProgress(backend === 'vulkan' ? 'Transcribing with GPU...' : 'Transcribing (CPU)...');
      try {
        raw = await workerClient.transcribe(params);
      } catch (error) {
        checkCancelled(signal, { aborted: error.code === 'Aborted' });
        if (error.code !== 'OutputTruncated') throw error;
        throw truncatedOutput(modelSpec, null, error);
      }
      checkCancelled(signal, raw);
      if (raw.truncated) throw truncatedOutput(modelSpec, null);
    }
    const hasTranscriptTiming = modelSpec.timestampLevel !== 'none';
    const result = createTranscriptResult({
      text: raw.text || '',
      model: modelSpec.id,
      engine: 'transcribe.cpp',
      backend: raw.backend || backend,
      selectedLanguage: options && options.sourceLanguage && options.sourceLanguage !== 'auto'
        ? options.sourceLanguage : undefined,
      detectedLanguage: typeof raw.language === 'string' && raw.language.length > 0 ? raw.language : undefined,
      segments: hasTranscriptTiming ? normalizeTimedRecords(raw.segments) : undefined,
      words: hasTranscriptTiming ? normalizeTimedRecords(raw.words) : undefined,
      tokens: hasTranscriptTiming ? normalizeTimedRecords(raw.tokens) : undefined,
      timings: raw.timings,
      truncated: typeof raw.truncated === 'boolean' ? raw.truncated : undefined,
    });
    return { output: result.text, backend: result.backend, result, rawResult: raw };
  }

  return {
    transcribe,
    shutdown: () => workerClient.shutdown(),
  };
}

module.exports = { createTranscribeRunner };
