// Small DOM helpers, notices and the in-page confirmation.
export const $ = id => document.getElementById(id);

export function h(tag, {classes = {}, dataset = {}, ...properties} = {}, ...children) {
  const element = Object.assign(document.createElement(tag), properties);
  for (const [name, on] of Object.entries(classes)) element.classList.toggle(name, Boolean(on));
  Object.assign(element.dataset, dataset);
  element.append(...children.filter(child => child !== null && child !== undefined));
  return element;
}

export function on(element, handler, event = 'click') {
  element.addEventListener(event, details => {
    if (event === 'submit') details.preventDefault();
    Promise.resolve().then(() => handler(details)).catch(error => notice(error.message, {error: true}));
  });
}

// A short message in the top bar, where it covers neither the pictures nor the controls.
// `action` is {label, run}. An error replaces an earlier one with the same key.
export function notice(message, {error = false, action = null, key = null} = {}) {
  const area = $('notices'), lasting = error ? 9000 : action ? 6000 : 3500;
  // The latest message matters; an error stays beside it until it has been readable for a while.
  for (const old of area.querySelectorAll(error ? `[data-key="${key}"]` : '.notice:not(.error)')) old.remove();
  const item = h('div', {className: 'notice', classes: {error}, role: error ? 'alert' : 'status', dataset: key ? {key} : {}}, h('span', {}, message));
  if (action) {
    const button = h('button', {type: 'button'}, action.label);
    on(button, () => { item.remove(); return action.run(); });
    item.append(button);
  }
  item.append(h('button', {type: 'button', className: 'close', ariaLabel: '閉じる', onclick: () => item.remove()}, '×'));
  area.append(item);
  while (area.children.length > 2) area.firstElementChild.remove();
  setTimeout(() => item.remove(), lasting);
}

// Resolves to true only when the person agrees. Enter agrees, Escape does not.
export function ask({title, lines = [], accept, danger = false}) {
  const dialog = $('confirm'), button = $('confirm-accept');
  $('confirm-title').textContent = title;
  $('confirm-lines').replaceChildren(...lines.map(line => h('p', {}, line)));
  button.textContent = accept; button.classList.toggle('danger', danger);
  dialog.returnValue = ''; dialog.showModal(); button.focus();
  return new Promise(resolve => dialog.addEventListener('close', () => resolve(dialog.returnValue === 'accept'), {once: true}));
}
