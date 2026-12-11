// Pure model chooser helpers. Model facts always come from the IPC catalogue.
(function initModelChooser(root) {
  const TASKS = Object.freeze([
    { label: 'Everyday', modelId: 'parakeet-tdt-0.6b-v3' },
    { label: 'Highest accuracy', modelId: 'cohere-transcribe-03-2026' },
    { label: 'Translation and speaker labels', modelId: 'large-v3' },
  ]);
  const INSTALLED_PREFERENCE = [TASKS[0].modelId, 'small', 'tiny.en'];

  function suggestions(models) {
    return TASKS.map(({ label, modelId }) => ({ label, model: models.find((model) => model.id === modelId) }))
      .filter((entry) => entry.model);
  }

  function installedModels(models) {
    return models.filter((model) => model.downloaded);
  }

  function taskLabel(modelId) {
    return TASKS.find((task) => task.modelId === modelId)?.label;
  }

  function chooseInitialModel(models, selectedId) {
    const available = models.filter((model) => model.runtimeAvailable);
    const current = available.find((model) => model.id === selectedId);
    if (current && (current.downloaded || taskLabel(current.id))) return current;

    const installed = installedModels(available);
    for (const modelId of INSTALLED_PREFERENCE) {
      const model = installed.find((entry) => entry.id === modelId);
      if (model) return model;
    }
    return installed[0] || suggestions(available)[0]?.model;
  }

  function filterModels(models, query) {
    const needle = query.trim().toLowerCase();
    if (!needle) return models;
    return models.filter((model) => [
      model.displayName,
      model.practicalDescription,
      model.size,
      ...(model.languages || []),
    ].some((value) => String(value || '').toLowerCase().includes(needle)));
  }

  root.modelChooser = {
    suggestions,
    installedModels,
    chooseInitialModel,
    filterModels,
    taskLabel,
  };
}(window));
