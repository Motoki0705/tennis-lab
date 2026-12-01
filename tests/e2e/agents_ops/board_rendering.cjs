"use strict";

// Run the complete production script against a small in-memory DOM, with no
// packages or live server. Python supplies real /api/changes data on stdin.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

class Element {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.dataset = {};
    this.text = "";
    this.value = "";
    this.style = {};
    this.scrollHeight = 38;
    this.classList = { toggle() {}, add() {} };
    this.listeners = new Map();
  }
  set textContent(value) {
    this.text = String(value);
    this.children = [];
  }
  get textContent() {
    return this.text + this.children.map((child) => child.textContent).join("");
  }
  append(...children) {
    this.children.push(...children);
  }
  replaceChildren(...children) {
    this.text = "";
    this.children = [...children];
  }
  addEventListener(event, handler) {
    this.listeners.set(event, handler);
  }
  dispatch(event) {
    this.listeners.get(event)?.({ target: this });
  }
  setAttribute(name, value) {
    this[name] = value;
  }
  querySelectorAll() {
    return [];
  }
  removeAttribute(name) {
    delete this[name];
  }
}

const elements = new Map();
const tabs = Object.fromEntries(
  ["timeline", "execution", "questions", "waiting", "issues"].map((view) => {
    const tab = new Element("button");
    tab.dataset.view = view;
    return [view, tab];
  }),
);
const document = {
  // Suppress the initial poll; rendering and thread loading run explicitly.
  visibilityState: "hidden",
  createElement: (tag) => new Element(tag),
  createTextNode: (text) => {
    const node = new Element("#text");
    node.textContent = text;
    return node;
  },
  getElementById: (id) => {
    if (!elements.has(id)) elements.set(id, new Element("div"));
    return elements.get(id);
  },
  querySelectorAll: (selector) =>
    selector === "[data-view]" ? Object.values(tabs) : [],
  addEventListener() {},
};

const input = JSON.parse(fs.readFileSync(0, "utf8"));
const changes = input.initial ? [input.initial, input.partial, input.resolved] : [];
let cursor = null;
const context = vm.createContext({
  document,
  window: { addEventListener() {} },
  location: { hash: "" },
  clearTimeout() {},
  setTimeout() {},
  AbortSignal,
  URLSearchParams,
  ResizeObserver: class {
    observe() {}
  },
  post: input,
  fetch: async (url) => {
    const request = new URL(url, "http://127.0.0.1");
    if (request.pathname === "/api/changes") {
      assert.equal(request.searchParams.get("cursor"), cursor);
      assert.equal(request.searchParams.get("include_questions"), cursor ? "true" : null);
      const data = changes.shift();
      assert.ok(data, "unexpected poll");
      cursor = data.cursor;
      return { ok: true, json: async () => data };
    }
    if (input.thread) {
      assert.equal(url, `/api/thread/${input.ids.multiple}`);
      return { ok: true, json: async () => input.thread };
    }
    assert.equal(url, `/api/thread/${input.id}`);
    return { ok: true, json: async () => ({ thread_id: input.thread_id, posts: [input] }) };
  },
});
vm.runInContext(
  fs.readFileSync(
    require("node:path").join(
      require("node:path").dirname(process.argv[2]),
      "execution.js",
    ),
    "utf8",
  ),
  context,
);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), context);

const descendants = (node) => [node, ...node.children.flatMap(descendants)];
function checkCard(card, post) {
  assert.equal(card.tagName, "ARTICLE");
  assert.equal(card.dataset.postId, post.id);
  assert.ok(card.textContent.includes(post.body));
  const parties = descendants(card).filter(
    (node) => node.className === "party",
  );
  assert.equal(parties.length, 1, "only the author remains in the header");
  const humans = parties.filter((node) => node.textContent === "human");
  assert.equal(humans.length, post.sender.name === "human" ? 1 : 0);
  for (const human of humans) {
    assert.equal(
      descendants(human).filter((node) => node.tagName === "A").length,
      0,
    );
  }
  const parents = parties.filter((node) => !humans.includes(node));
  assert.equal(parents.length, post.sender.name === "human" ? 0 : 1);
  const parent =
    post.sender.name === "human" ? post.recipients[0] : post.sender;
  for (const party of parents) {
    const links = descendants(party).filter((node) => node.tagName === "A");
    assert.equal(links.length, 1);
    assert.equal(
      links[0].href,
      `https://github.com/${parent.repo}/issues/${parent.parent}`,
    );
  }
  assert.ok(!card.textContent.includes("#null"));
  assert.ok(
    descendants(card).some(
      (node) =>
        (node.className || "").includes("mention") &&
        node.textContent === `@${post.recipients[0].name}`,
    ),
  );
  assert.equal(
    descendants(card).filter((node) =>
      ["route", "delivery-summary", "post-footer"].includes(node.className),
    ).length,
    0,
  );
}

async function checkHumanPost() {
  vm.runInContext("state.posts.set(post.id, post)", context);
  context.renderFeed();
  const cards = elements
    .get("feed")
    .children.filter((node) => node.tagName === "ARTICLE");
  assert.equal(cards.length, 1);
  checkCard(cards[0], input);

  await context.openThread(input.id);
  assert.equal(elements.get("thread").children.length, 1);
  checkCard(elements.get("thread").children[0], input);
  assert.ok(!elements.get("error")?.textContent);

  const parent =
    input.sender.name === "human" ? input.recipients[0] : input.sender;
  for (const key of ["repo", "parent"]) {
    const invalid = { ...parent, [key]: null };
    const error = {
      name: "Error",
      message: "親のリポジトリまたはissue番号が不正です。",
    };
    assert.throws(() => context.party(invalid), error);
    delete invalid[key];
    assert.throws(() => context.party(invalid), error);
  }
}

async function checkAttention() {
  const { human, multiple, retry, held, uncertain } = input.ids;
  const feed = document.getElementById("feed");
  const history = document.getElementById("feed-history");
  const direction = elements.get("direction");
  const search = elements.get("search");
  direction.value = "both";
  const postIds = (container) => descendants(container)
    .filter((node) => node.tagName === "ARTICLE")
    .map((node) => node.dataset.postId);
  const checkBadges = (waiting, issues) => {
    assert.equal(elements.get("waiting-count").textContent, String(waiting));
    assert.equal(elements.get("issues-count").textContent, String(issues));
  };
  const checkView = (view, open, archived = []) => {
    tabs[view].dispatch("click");
    assert.deepEqual(postIds(feed), open);
    assert.equal(elements.get(`${view}-count`).textContent, String(open.length));
    assert.equal(history.hidden, archived.length === 0);
    if (archived.length) {
      assert.equal(elements.get("feed-history-summary").textContent, `履歴（${archived.length}件）`);
      assert.deepEqual(postIds(elements.get("feed-history-posts")), archived);
    }
  };
  const poll = async () => {
    document.visibilityState = "visible";
    await context.poll();
    document.visibilityState = "hidden";
    assert.equal(elements.get("error").hidden, true, elements.get("error").textContent);
  };

  await poll();
  checkBadges(3, 4);
  checkView("waiting", [human, multiple, held]);
  checkView("issues", [multiple, retry, held, uncertain]);

  context.setChannel(input.participant);
  checkBadges(1, 2);
  checkView("waiting", [multiple]);
  checkView("issues", [multiple, retry]);
  direction.value = "sent";
  direction.dispatch("change");
  checkBadges(0, 0);
  checkView("issues", []);
  direction.value = "received";
  direction.dispatch("change");
  search.value = "折り返し";
  search.dispatch("input");
  checkBadges(1, 1);
  checkView("waiting", [multiple]);
  checkView("issues", [multiple]);

  context.setChannel("");
  search.value = "";
  search.dispatch("input");
  tabs.questions.dispatch("click");
  await poll();
  assert.equal(tabs.questions["aria-pressed"], "true");
  assert.deepEqual(postIds(feed), [human]);
  checkBadges(3, 4);

  await poll();
  assert.equal(tabs.questions["aria-pressed"], "true");
  assert.deepEqual(postIds(feed), [human]);
  checkBadges(2, 2);
  assert.equal(changes.length, 0);
  checkView("waiting", [human, held]);
  checkView("issues", [held, uncertain], [multiple]);
  assert.equal(history.open, false);
  history.open = true;
  const card = descendants(elements.get("feed-history-posts")).find(
    (node) => node.dataset.postId === multiple,
  );
  assert.match(card.textContent, /既読・応答済み/);
  assert.match(card.textContent, /配送失敗.*通知経路が利用できません.*試行 1回/);
  descendants(card).find((node) => node.className === "reply-action").dispatch("click");
  assert.equal(context.location.hash, `post=${multiple}`);
  await context.openThread(multiple);
  assert.deepEqual(postIds(elements.get("thread")), input.thread.posts.map((post) => post.id));

  context.setChannel(input.participant);
  search.value = "折り返し";
  search.dispatch("input");
  checkBadges(0, 0);
  checkView("issues", [], [multiple]);
  assert.equal(history.open, true);
}

(input.initial ? checkAttention() : checkHumanPost()).catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
