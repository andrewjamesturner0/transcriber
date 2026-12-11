// Transcriber - local audio/video transcription
// Copyright (C) 2026 Andrew James Turner
// Licensed under the GNU General Public License v3.0
// See LICENSE for the full licence text.

/** Model lookup and bundled file paths. */

const path = require('path');
const fs = require('fs');
const paths = require('./paths');

// ---------------------------------------------------------------------------
// Model definitions
// ---------------------------------------------------------------------------

const { MODELS, getCatalogueModel, validateJobOptions } = require('./model-catalogue');

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Return every model with its download status.
 * @returns {Array<{ id, fileName, label, size, tdrz?, hfRepo?, dtwPreset?, downloaded: boolean }>}
 */
function listModels() {
  return MODELS.map((m) => ({
    ...m,
    downloaded: fs.existsSync(getModelPath(m.id)),
  }));
}

/**
 * Return the raw spec for a model, or throw.
 * @param {string} id
 * @returns {{ id, fileName, label, size, tdrz?, hfRepo?, dtwPreset? }}
 */
function getModel(id) {
  return getCatalogueModel(id);
}

/** Model metadata without probing storage or requiring path initialisation. */
function getCatalogue() {
  return MODELS.map((model) => ({ ...model }));
}

/**
 * Return the absolute filesystem path to a model's .bin file.
 * @param {string} id
 * @returns {string}
 */
function getModelPath(id) {
  const model = getModel(id);
  return paths.getResourcePath(path.join('models', model.fileName));
}

/**
 * Return the Hugging Face download URL for a model.
 * @param {string} id
 * @returns {string}
 */
function getDownloadUrl(id) {
  const model = getModel(id);
  return `https://huggingface.co/${model.repository}/resolve/${model.revision}/${model.fileName}`;
}

module.exports = {
  getCatalogue,
  validateJobOptions,
  listModels,
  getModel,
  getModelPath,
  getDownloadUrl,
};
