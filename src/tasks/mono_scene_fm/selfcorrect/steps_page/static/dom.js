// Small helpers for the elements of the page. Text goes in as text, never as markup.
export const $ = (id) => document.getElementById(id);

export const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

export const svg = (tag, props = {}, text) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(props)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
};

// Every generation has one colour, wherever it stands: the variable with its name.
export const tint = (node, key) => (node.style.setProperty("--of", `var(--${key})`), node);
export const swatch = (key) => tint(el("span", { className: `swatch ${key}` }), key);

export function choices(box, name, options, chosen, act) {
  for (const [key, label] of Object.entries(options)) {
    const input = el("input", { type: "radio", name, id: `${name}-${key}`, value: key, checked: key === chosen });
    input.addEventListener("change", () => act(key));
    $(box).append(el("label", {}, input, label));
  }
}
