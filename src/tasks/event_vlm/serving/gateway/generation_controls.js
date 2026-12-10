function generationControls(container, config) {
  const label = document.createElement('label');
  const preset = document.createElement('select');
  for (const [key, name] of Object.entries(config.labels)) {
    if (key !== 'auto' || config.default === 'auto') preset.add(new Option(name, key));
  }
  preset.value = config.default;
  label.append('生成条件', preset);
  const summary = document.createElement('p');
  const fields = document.createElement('div');
  fields.className = 'fields';
  const inputs = new Map();
  for (const [key, name, min, max, step] of [
    ['temperature', 'temperature', 0, 2, 'any'],
    ['top_p', 'top-p', 0, 1, 'any'],
    ['top_k', 'top-k', 0, config.max_top_k, 1],
    ['presence_penalty', 'presence_penalty', -2, 2, 'any'],
    ['seed', 'seed', 0, config.max_seed, 1],
  ]) {
    const field = document.createElement('label');
    const input = document.createElement('input');
    input.name = key;
    if (key === 'seed') {
      input.type = 'text';
      input.inputMode = 'numeric';
      input.pattern = '[0-9]{1,19}';
    } else {
      input.type = 'number';
      input.min = min;
      input.max = max;
      input.step = step;
    }
    field.append(name, input);
    fields.append(field);
    inputs.set(key, input);
  }
  container.append(label, summary, fields);
  const output = document.createElement('input');
  if (config.default === 'auto') {
    const outputLabel = document.createElement('label');
    output.type = 'number';
    output.name = 'max_new_tokens';
    output.min = 1;
    output.max = config.context_limit - 1;
    output.step = 1;
    outputLabel.append('出力上限（token）', output);
    container.append(outputLabel);
  }

  function basePreset() {
    return preset.value === 'custom' ? config.default : preset.value;
  }

  function show() {
    const choice = preset.value;
    const custom = choice === 'custom';
    fields.hidden = !custom;
    for (const input of inputs.values()) input.disabled = !custom;
    const settings = config.values[choice];
    const thinking = settings?.enable_thinking ? 'あり' : 'なし';
    summary.textContent = custom ? `空欄には「${config.labels[config.default]}」の値を使います。`
      : settings ? `思考 ${thinking} · temperature ${settings.temperature} · top-p ${settings.top_p} · top-k ${settings.top_k} · presence_penalty ${settings.presence_penalty}`
      : '';
    if (settings) {
      for (const [key, input] of inputs) input.value = settings[key] ?? '';
    } else if (!custom) {
      for (const input of inputs.values()) input.value = '';
    }
  }

  function read() {
    const result = {};
    if (preset.value !== config.default) result.generation_preset = preset.value;
    if (!output.checkValidity()) throw new Error('出力上限の値が範囲外です。');
    if (output.value) result.max_new_tokens = output.valueAsNumber;
    if (preset.value !== 'custom') return result;
    for (const [key, input] of inputs) {
      if (!input.checkValidity()) throw new Error(`${key} の値が範囲外です。`);
      if (!input.value) continue;
      if (key === 'seed') {
        if (BigInt(input.value) > BigInt(config.max_seed)) throw new Error('seed の値が範囲外です。');
        result.seed = input.value;
      } else {
        result[key] = input.valueAsNumber;
      }
    }
    const {temperature, top_p: topP, top_k: topK, seed} = result;
    if (temperature > 0 && temperature < 0.01) {
      throw new Error('temperature は 0 または 0.01 以上を指定してください。');
    }
    if (topP === 0) throw new Error('top-p は 0 より大きい値を指定してください。');
    if (temperature === 0 && (seed !== undefined || (topP ?? 1) !== 1 || (topK ?? 0) !== 0)) {
      throw new Error('temperature が 0 のときは top-p=1、top-k=0、seed は空欄にしてください。');
    }
    if (Object.keys(result).length === 1) throw new Error('生成条件を1項目以上入力してください。');
    return result;
  }

  preset.addEventListener('input', show);
  show();
  return {
    read,
    basePreset,
    fixedThinking: () => config.values[basePreset()]?.enable_thinking,
    fixesThinking: () => basePreset() in config.values
      || (config.default === 'auto' && basePreset() === 'evaluation'),
  };
}
