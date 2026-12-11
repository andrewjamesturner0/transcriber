const fs = require('node:fs');

const SAMPLE_RATE = 16000;

function invalidWav(message) {
  return Object.assign(new Error(message), { code: 'INVALID_AUDIO' });
}

function readBytes(fd, offset, length) {
  const data = Buffer.allocUnsafe(length);
  let bytesRead = 0;
  while (bytesRead < length) {
    const count = fs.readSync(fd, data, bytesRead, length - bytesRead, offset + bytesRead);
    if (count === 0) throw invalidWav('Input WAV ends before its declared size');
    bytesRead += count;
  }
  return data;
}

function readLayout(fd) {
  const header = readBytes(fd, 0, 12);
  if (header.toString('ascii', 0, 4) !== 'RIFF' || header.toString('ascii', 8, 12) !== 'WAVE') {
    throw invalidWav('Input must be a RIFF WAVE file');
  }
  const fileSize = fs.fstatSync(fd).size;
  let format;
  let payload;
  let offset = 12;
  while (offset + 8 <= fileSize && !(format && payload)) {
    const chunk = readBytes(fd, offset, 8);
    const kind = chunk.toString('ascii', 0, 4);
    const size = chunk.readUInt32LE(4);
    const start = offset + 8;
    if (start + size > fileSize) throw invalidWav('Input WAV ends before its declared size');
    if (kind === 'fmt ' && size >= 16) format = readBytes(fd, start, 16);
    if (kind === 'data') payload = { start, size };
    offset = start + size + (size % 2);
  }
  if (!format || !payload || format.readUInt16LE(2) !== 1 || format.readUInt32LE(4) !== SAMPLE_RATE) {
    throw invalidWav('Input must be 16 kHz mono WAV');
  }
  const encoding = format.readUInt16LE(0);
  const bits = format.readUInt16LE(14);
  const isPcm16 = encoding === 1 && bits === 16;
  if (!isPcm16 && !(encoding === 3 && bits === 32)) {
    throw invalidWav('Input WAV must contain PCM16 or float32 samples');
  }
  const sampleSize = bits / 8;
  if (payload.size % sampleSize !== 0) throw invalidWav('Input WAV contains a partial sample');
  return { ...payload, sampleSize, isPcm16 };
}

function openMonoWav(path) {
  const fd = fs.openSync(path, 'r');
  try {
    const { start, size, sampleSize, isPcm16 } = readLayout(fd);
    const sampleCount = size / sampleSize;
    return {
      sampleCount,
      readSamples(first, end) {
        if (!Number.isInteger(first) || !Number.isInteger(end) || first < 0 || first > end || end > sampleCount) {
          throw invalidWav('Requested sample range falls outside the WAV');
        }
        const data = readBytes(fd, start + first * sampleSize, (end - first) * sampleSize);
        const samples = new Float32Array(end - first);
        for (let i = 0; i < samples.length; i += 1) {
          const offset = i * sampleSize;
          samples[i] = isPcm16 ? data.readInt16LE(offset) / 32768 : data.readFloatLE(offset);
        }
        return samples;
      },
      close: () => fs.closeSync(fd),
    };
  } catch (error) {
    fs.closeSync(fd);
    throw error;
  }
}

function getMonoWavDuration(path) {
  const wav = openMonoWav(path);
  try {
    return wav.sampleCount / SAMPLE_RATE;
  } finally {
    wav.close();
  }
}

function readMonoWav(path, range) {
  const wav = openMonoWav(path);
  try {
    return wav.readSamples(range?.start ?? 0, range?.end ?? wav.sampleCount);
  } finally {
    wav.close();
  }
}

function chooseBoundary(wav, start, limit) {
  const windowSize = Math.round(SAMPLE_RATE * 0.02);
  const searchSize = Math.min(SAMPLE_RATE, Math.floor((limit - start) / 4));
  if (searchSize < windowSize) return limit;

  const search = wav.readSamples(limit - searchSize, limit);
  let lowestEnergy = Infinity;
  let boundary = limit;
  for (let end = search.length; end >= windowSize; end -= windowSize) {
    let energy = 0;
    for (let i = end - windowSize; i < end; i += 1) energy += search[i] ** 2;
    if (energy < lowestEnergy) {
      lowestEnergy = energy;
      boundary = limit - searchSize + end - Math.floor(windowSize / 2);
    }
  }
  return boundary;
}

function* monoWavRanges(path, limitSeconds) {
  const limitSamples = Math.max(1, Math.floor(limitSeconds * SAMPLE_RATE));
  const wav = openMonoWav(path);
  try {
    if (wav.sampleCount <= limitSamples) {
      yield undefined;
      return;
    }
    let start = 0;
    while (start < wav.sampleCount) {
      const limit = start + limitSamples;
      const end = limit >= wav.sampleCount ? wav.sampleCount : chooseBoundary(wav, start, limit);
      yield { start, end };
      start = end;
    }
  } finally {
    wav.close();
  }
}

module.exports = { getMonoWavDuration, monoWavRanges, readMonoWav };
