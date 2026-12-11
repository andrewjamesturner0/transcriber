// Engine-neutral transcript results.

const OPTIONAL_ARRAY_FIELDS = ['segments', 'words', 'tokens'];
const TIMING_FIELD_PATTERN = /^[A-Za-z][A-Za-z0-9]*Ms$/;

function assertString(value, field) {
  if (typeof value !== 'string' || value.length === 0) {
    throw new Error(`Transcript result ${field} must be a non-empty string`);
  }
}

function copyOptional(target, source, field, predicate) {
  if (source[field] == null) return;
  if (!predicate(source[field])) throw new Error(`Transcript result ${field} is invalid`);
  target[field] = source[field];
}

function normalizeTimings(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error('Transcript result timings is invalid');
  }
  const prototype = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) {
    throw new Error('Transcript result timings is invalid');
  }

  const descriptors = Object.getOwnPropertyDescriptors(value);
  const entries = Object.entries(descriptors).filter(([, descriptor]) => descriptor.enumerable);
  if (entries.length === 0 || Object.getOwnPropertySymbols(value).length > 0) {
    throw new Error('Transcript result timings is invalid');
  }

  const timings = {};
  for (const [field, descriptor] of entries) {
    const duration = descriptor.value;
    if (!TIMING_FIELD_PATTERN.test(field)
      || !Object.prototype.hasOwnProperty.call(descriptor, 'value')
      || typeof duration !== 'number'
      || !Number.isFinite(duration)
      || duration < 0) {
      throw new Error('Transcript result timings is invalid');
    }
    timings[field] = duration;
  }
  return timings;
}

function createTranscriptResult(input) {
  if (!input || typeof input !== 'object') throw new Error('Transcript result must be an object');
  if (typeof input.text !== 'string') throw new Error('Transcript result text must be a string');
  assertString(input.model, 'model');
  assertString(input.engine, 'engine');
  assertString(input.backend, 'backend');

  const result = {
    text: input.text,
    model: input.model,
    engine: input.engine,
    backend: input.backend,
  };

  copyOptional(result, input, 'selectedLanguage', (value) => typeof value === 'string' && value.length > 0);
  copyOptional(result, input, 'detectedLanguage', (value) => typeof value === 'string' && value.length > 0);
  for (const field of OPTIONAL_ARRAY_FIELDS) {
    copyOptional(result, input, field, Array.isArray);
  }
  if (input.timings != null) result.timings = normalizeTimings(input.timings);
  copyOptional(result, input, 'truncated', (value) => typeof value === 'boolean');
  return result;
}

module.exports = { createTranscriptResult };
