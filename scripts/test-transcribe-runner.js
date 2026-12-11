#!/usr/bin/env node

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { deepStrictEqual, rejects } = require('node:assert/strict');
const { createTranscribeRunner } = require('../lib/transcribe-runner');
const { getCatalogueModel } = require('../lib/model-catalogue');
const { readMonoWav } = require('../worker/wav.cjs');

let passed = 0;
let failed = 0;

async function test(name, fn) {
  try {
    await fn();
    console.log(`  PASS: ${name}`);
    passed += 1;
  } catch (error) {
    console.log(`  FAIL: ${name} -- ${error.message}`);
    failed += 1;
  }
}

function assert(condition, message) {
  if (!condition) throw new Error(message || 'assertion failed');
}

function makeRunner(handler) {
  const calls = [];
  const workerClient = {
    transcribe: async (params) => {
      calls.push(params);
      return handler ? handler(params) : { text: 'hello', backend: params.backend };
    },
    shutdown: async () => {},
  };
  return { runner: createTranscribeRunner({ workerClient }), calls };
}

async function withWav(samples, testWav, { float = false } = {}) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'transcriber-chunk-test-'));
  const wavPath = path.join(directory, 'recording.wav');
  const sampleSize = float ? 4 : 2;
  const data = Buffer.alloc(44 + samples.length * sampleSize);
  data.write('RIFF', 0);
  data.writeUInt32LE(data.length - 8, 4);
  data.write('WAVEfmt ', 8);
  data.writeUInt32LE(16, 16);
  data.writeUInt16LE(float ? 3 : 1, 20);
  data.writeUInt16LE(1, 22);
  data.writeUInt32LE(16000, 24);
  data.writeUInt32LE(16000 * sampleSize, 28);
  data.writeUInt16LE(sampleSize, 32);
  data.writeUInt16LE(sampleSize * 8, 34);
  data.write('data', 36);
  data.writeUInt32LE(samples.length * sampleSize, 40);
  for (let i = 0; i < samples.length; i += 1) {
    const offset = 44 + i * sampleSize;
    if (float) data.writeFloatLE(samples[i], offset);
    else data.writeInt16LE(samples[i] * 32768, offset);
  }
  fs.writeFileSync(wavPath, data);
  try {
    await testWav(wavPath);
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
}

function cohereParams(wavPath, overrides = {}) {
  return {
    modelSpec: { ...getCatalogueModel('cohere-transcribe-03-2026'), chunkLimitSeconds: 0.1 },
    modelPath: '/cohere.gguf',
    wavPath,
    options: { backend: 'vulkan', sourceLanguage: 'en' },
    onProgress: () => {},
    ...overrides,
  };
}

(async () => {
  await test('Parakeet maps catalogue timing and returns a normal result', async () => {
    const { runner, calls } = makeRunner(() => ({ text: 'hello', backend: 'cpu', language: 'en', words: [{ text: 'hello', t0Ms: 0, t1Ms: 1000 }] }));
    const result = await runner.transcribe({ modelSpec: getCatalogueModel('parakeet-tdt-ctc-110m'), modelPath: '/model.gguf', wavPath: '/audio.wav', options: { sourceLanguage: 'en', backend: 'cpu' }, onProgress: () => {} });
    assert(calls[0].options.timestamps === 'word');
    assert(result.result.engine === 'transcribe.cpp');
    assert(result.result.words.length === 1);
    assert(result.result.words[0].startMs === 0 && result.result.words[0].endMs === 1000);
    assert(!('t0Ms' in result.result.words[0]) && !('t1Ms' in result.result.words[0]));
  });

  await test('Parakeet v3 requests words for speaker labelling and keeps tokens for plain jobs', async () => {
    const { runner, calls } = makeRunner();
    const job = {
      modelSpec: getCatalogueModel('parakeet-tdt-0.6b-v3'),
      modelPath: '/model.gguf', wavPath: '/audio.wav', onProgress: () => {},
    };
    await runner.transcribe({ ...job, options: { speakerLabels: true } });
    await runner.transcribe(job);
    deepStrictEqual(calls.map(({ options }) => options.timestamps), ['word', 'token']);
  });

  await test('Moonshine omits transcript timestamps but preserves native performance timings', async () => {
    const { runner, calls } = makeRunner(() => ({
      text: 'hello',
      backend: 'cpu',
      language: '',
      segments: [{ text: 'hello', t0Ms: 0, t1Ms: 0 }],
      timings: { loadMs: 10, melMs: 2, encodeMs: 30, decodeMs: 40 },
    }));
    const result = await runner.transcribe({ modelSpec: getCatalogueModel('moonshine-tiny'), modelPath: '/model.gguf', wavPath: '/audio.wav', options: { backend: 'cpu' }, onProgress: () => {} });
    assert(calls[0].options.timestamps === 'none');
    assert(!('segments' in result.result) && !('words' in result.result));
    assert(!('detectedLanguage' in result.result));
    assert(result.result.timings.loadMs === 10 && result.result.timings.decodeMs === 40);
    assert(Object.getPrototypeOf(result.result.timings) === Object.prototype);
  });

  await test('worker cancellation uses the shared cancellation error', async () => {
    const error = Object.assign(new Error('Cancelled'), { code: 'Aborted' });
    const { runner } = makeRunner(async () => { throw error; });
    let caught;
    try { await runner.transcribe({ modelSpec: getCatalogueModel('moonshine-tiny'), modelPath: '/model.gguf', wavPath: '/audio.wav', options: {}, onProgress: () => {} }); } catch (value) { caught = value; }
    assert(caught.code === 'CANCELLED' && caught.message === 'Cancelled');
  });

  await test('deferred MOSS fails before calling the worker', async () => {
    const { runner, calls } = makeRunner();
    let error;
    try { await runner.transcribe({ modelSpec: getCatalogueModel('moss-transcribe-diarize'), modelPath: '/model.gguf', wavPath: '/audio.wav', options: {}, onProgress: () => {} }); } catch (caught) { error = caught; }
    assert(error && error.code === 'MODEL_DEFERRED');
    assert(calls.length === 0);
  });

  await test('Cohere Transcribe 2 variants return native word timings in automatic mode', async () => {
    for (const modelId of ['cohere-transcribe-2.0', 'cohere-transcribe-2.0-nano']) {
      const { runner, calls } = makeRunner(() => ({
        text: 'Hello.',
        words: [{ text: 'Hello.', t0Ms: 100, t1Ms: 500 }],
      }));
      const { result } = await runner.transcribe({
        modelSpec: getCatalogueModel(modelId),
        modelPath: '/cohere-v2.gguf',
        wavPath: '/recording.wav',
        options: { sourceLanguage: 'auto' },
        onProgress: () => {},
      });
      deepStrictEqual(calls[0].options, { task: 'transcribe', timestamps: 'word' });
      deepStrictEqual(result.words, [{ text: 'Hello.', startMs: 100, endMs: 500 }]);
      assert(!('detectedLanguage' in result));
    }
  });

  await test('Cohere short audio makes one call and preserves native performance timings', async () => {
    await withWav([0, -0.25, 0.5], async (wavPath) => {
      const { runner, calls } = makeRunner(() => ({ text: 'Short.', backend: 'cpu', timings: { decodeMs: 5 } }));
      const { result } = await runner.transcribe(cohereParams(wavPath));
      assert(calls.length === 1 && calls[0].sampleRange === undefined);
      deepStrictEqual(calls[0].options, { task: 'transcribe', timestamps: 'none', language: 'en' });
      assert(result.backend === 'cpu' && result.selectedLanguage === 'en' && result.text === 'Short.');
      deepStrictEqual(result.timings, { decodeMs: 5 });
    }, { float: true });
  });

  await test('Cohere prefers a quiet boundary and reads each sample once, including the final part', async () => {
    const samples = Array(3600).fill(0.5);
    samples.fill(0, 1280, 1600);
    await withWav(samples, async (wavPath) => {
      const processed = [];
      const { runner, calls } = makeRunner(({ sampleRange }) => {
        processed.push(...readMonoWav(wavPath, sampleRange));
        return { text: ` Part ${processed.length}. `, backend: 'cpu', words: [{ text: 'fake' }] };
      });
      const { result } = await runner.transcribe(cohereParams(wavPath));
      deepStrictEqual(calls.map((call) => call.sampleRange), [
        { start: 0, end: 1440 }, { start: 1440, end: 2880 }, { start: 2880, end: 3600 },
      ]);
      deepStrictEqual(processed, samples);
      assert(result.text === 'Part 1440.\nPart 2880.\nPart 3600.');
      assert(!('words' in result) && !('segments' in result) && !('tokens' in result));
    });
  });

  await test('Cohere keeps the same model and uses CPU for the remaining parts after a fallback', async () => {
    await withWav(Array(3500).fill(0), async (wavPath) => {
      let part = 0;
      const { runner, calls } = makeRunner(() => ({ text: 'Part.', backend: part++ === 0 ? 'vulkan' : 'cpu' }));
      const { result } = await runner.transcribe(cohereParams(wavPath));
      deepStrictEqual(calls.map((call) => call.backend), ['vulkan', 'vulkan', 'cpu']);
      assert(calls.every((call) => call.modelPath === '/cohere.gguf' && call.wavPath === wavPath));
      assert(result.backend === 'mixed');
    });
  });

  await test('Cohere stops after a cancelled, failed or truncated middle part', async () => {
    await withWav(Array(3600).fill(0.5), async (wavPath) => {
      for (const code of ['CANCELLED', 'Aborted', 'WORKER_EXIT', 'OutputTruncated', 'OUTPUT_TRUNCATED']) {
        const controller = new AbortController();
        let part = 0;
        const { runner, calls } = makeRunner(() => {
          part += 1;
          if (part === 2 && code === 'CANCELLED') controller.abort();
          if (part === 2 && ['Aborted', 'WORKER_EXIT', 'OutputTruncated'].includes(code)) {
            throw Object.assign(new Error('Worker failed'), { code });
          }
          return { text: 'Part.', truncated: part === 2 && code === 'OUTPUT_TRUNCATED' };
        });
        const expectedCode = { OutputTruncated: 'OUTPUT_TRUNCATED', Aborted: 'CANCELLED' }[code] || code;
        await rejects(runner.transcribe(cohereParams(wavPath, { signal: controller.signal })), { code: expectedCode });
        assert(calls.length === 2);
      }
    });
  });

  console.log(`\n${passed} passed, ${failed} failed`);
  process.exit(failed > 0 ? 1 : 0);
})();
