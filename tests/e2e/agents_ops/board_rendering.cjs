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
    return this.listeners.get(event)?.({ target: this, preventDefault() {} });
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
  querySelector: (selector) => {
    assert.equal(selector, 'meta[name="board-csrf-token"]');
    return { content: "test-token" };
  },
  querySelectorAll: (selector) =>
    selector === "[data-view]" ? Object.values(tabs) : [],
  addEventListener() {},
};

const input = JSON.parse(fs.readFileSync(0, "utf8"));
const changes = input.changes ?? (input.initial ? [input.initial, input.partial, input.resolved] : []);
const response = (data) => ({ ok: true, json: async () => data });
let cursor = null;
let deliverReaction;
const context = vm.createContext({
  document,
  window: {
    addEventListener() {},
    matchMedia: () => ({ matches: false, addEventListener() {} }),
  },
  location: { hash: "" },
  clearTimeout() {},
  setTimeout() {},
  AbortSignal,
  URLSearchParams,
  ResizeObserver: class {
    observe() {}
  },
  post: input,
  fetch: async (url, options) => {
    const request = new URL(url, "http://127.0.0.1");
    if (request.pathname === "/api/changes") {
      assert.equal(request.searchParams.get("cursor"), cursor);
      assert.equal(request.searchParams.get("include_questions"), input.initial && cursor ? "true" : null);
      const data = changes.shift();
      if (data === null) return { ok: false, status: 503 };
      assert.ok(data, "unexpected poll");
      cursor = data.cursor;
      return response(data);
    }
    if (input.writes) {
      if (url === `/api/posts/${input.root}/reactions/%2B1`) {
        assert.equal(options.method, "PUT");
        return new Promise((resolve) => {
          deliverReaction = () => resolve(response(input.writes.reaction));
        });
      }
      if (url === "/api/posts" || url === `/api/posts/${input.root}/replies`) {
        assert.equal(options.method, "POST");
        return response(url === "/api/posts" ? input.writes.created : input.writes.reply);
      }
      assert.equal(url, `/api/thread/${input.root}`);
      const thread = input.threads.shift();
      assert.ok(thread, "unexpected thread request");
      return response(thread);
    }
    if (input.thread) {
      assert.equal(url, `/api/thread/${input.ids.multiple}`);
      return response(input.thread);
    }
    assert.equal(url, `/api/thread/${input.id}`);
    return response({ thread_id: input.thread_id, posts: [input] });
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
const postIds = (id) => descendants(document.getElementById(id))
  .filter((node) => node.tagName === "ARTICLE")
  .map((node) => node.dataset.postId);
const checkBadges = (waiting, issues) => {
  assert.equal(elements.get("waiting-count").textContent, String(waiting));
  assert.equal(elements.get("issues-count").textContent, String(issues));
};
const checkAttentionList = (view, open, archived = []) => {
  const history = document.getElementById("feed-history");
  assert.deepEqual(postIds("feed"), open);
  assert.equal(elements.get(`${view}-count`).textContent, String(open.length));
  assert.equal(history.hidden, archived.length === 0);
  if (archived.length) {
    assert.equal(elements.get("feed-history-summary").textContent, `履歴（${archived.length}件）`);
    assert.deepEqual(postIds("feed-history-posts"), archived);
  }
};
const checkView = (view, open, archived) => {
  tabs[view].dispatch("click");
  checkAttentionList(view, open, archived);
};
const poll = async (expectError = false) => {
  document.visibilityState = "visible";
  await context.poll();
  document.visibilityState = "hidden";
  assert.equal(elements.get("error").hidden, !expectError, elements.get("error").textContent);
};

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
  const history = document.getElementById("feed-history");
  const direction = elements.get("direction");
  const search = elements.get("search");
  direction.value = "both";

  await poll();
  checkBadges(3, 3);
  checkView("waiting", [human, multiple, retry], [held]);
  checkView("issues", [multiple, retry, uncertain], [held]);

  context.setChannel(input.participant);
  checkBadges(2, 2);
  checkView("waiting", [multiple, retry]);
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
  assert.deepEqual(postIds("feed"), [human]);
  checkBadges(3, 3);

  await poll();
  assert.equal(tabs.questions["aria-pressed"], "true");
  assert.deepEqual(postIds("feed"), [human]);
  checkBadges(1, 1);
  assert.equal(changes.length, 0);
  checkView("waiting", [human], [multiple, retry, held]);
  assert.match(elements.get("feed-history-posts").textContent, /応答済み/);
  checkView("issues", [uncertain], [multiple, held]);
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
  assert.deepEqual(postIds("thread"), input.thread.posts.map((post) => post.id));

  context.setChannel(input.participant);
  search.value = "折り返し";
  search.dispatch("input");
  checkBadges(0, 0);
  checkView("issues", [], [multiple]);
  assert.equal(history.open, true);
  checkView("waiting", [], [multiple]);
}

async function checkRecipientPresence() {
  const { held, failed, retired, mixed, human } = input.presence;
  const archived = [retired, held, failed];
  await poll();
  checkBadges(2, 1);
  for (const [view, open] of [["waiting", [mixed, human]], ["issues", [mixed]]]) {
    checkView(view, open, archived);
    const cards = descendants(elements.get("feed-history-posts"));
    for (const id of [held, failed]) {
      const card = cards.find((node) => node.dataset.postId === id);
      assert.match(card.textContent, /宛先の会話が停止中/);
    }
    const card = cards.find((node) => node.dataset.postId === retired);
    assert.match(card.textContent, /宛先の担当終了/);
  }

  elements.get("refresh-roster").dispatch("click");
  await poll();
  checkBadges(4, 3);
  checkAttentionList("issues", [held, failed, mixed], [retired]);
  checkView("waiting", [held, failed, mixed, human], [retired]);

  elements.get("refresh-roster").dispatch("click");
  await poll();
  checkBadges(2, 1);
  checkAttentionList("waiting", [mixed, human], archived);
  checkView("issues", [mixed], archived);
  assert.equal(changes.length, 0);
}

async function checkRosterOutage() {
  await poll(true);
  await poll(true);
  assert.equal(elements.get("roster-count").textContent, "—");
  assert.equal(elements.get("roster-summary").textContent, "担当セッション 未確認 · human 1");
  assert.equal(elements.get("roster-observed").textContent, "名簿未取得");
  checkView("waiting", [input.roster_outage]);
  checkBadges(1, 1);

  elements.get("refresh-roster").dispatch("click");
  await poll();
  assert.equal(elements.get("roster-count").textContent, "1");
  assert.equal(elements.get("roster-summary").textContent, "担当セッション 0 · human 1");
  checkAttentionList("waiting", [], [input.roster_outage]);
  checkBadges(0, 0);
}

async function checkWriteRace() {
  const { root } = input;
  await poll();
  checkView("waiting", [root]);
  checkBadges(1, 1);

  const writingReaction = context.react(root, "+1", false);
  assert.equal(typeof deliverReaction, "function");
  await poll();
  checkBadges(0, 0);
  checkAttentionList("waiting", [], [root]);

  deliverReaction();
  await writingReaction;
  checkBadges(0, 0);
  checkAttentionList("waiting", [], [root]);
  assert.equal(vm.runInContext("state.forcePoll", context), true);
  await poll();
  checkBadges(0, 0);
  checkAttentionList("waiting", [], [root]);
  checkView("issues", [], [root]);
  assert.equal(changes.length, 1);

  await context.openThread(root);
  elements.get("reply-body").value = input.writes.reply.post.body;
  await elements.get("reply").dispatch("submit");
  const reply = input.writes.reply.post.id;
  assert.deepEqual(postIds("thread"), [root, reply]);

  elements.get("compose-body").value = input.writes.created.post.body;
  document.getElementById("compose-kind").value = input.writes.created.post.kind;
  await elements.get("compose").dispatch("submit");
  const created = input.writes.created.post.id;
  assert.deepEqual(postIds("feed"), [root, created]);
  assert.equal(changes.length, 1, "compose and reply are visible before polling");
  checkBadges(0, 0);

  await poll();
  assert.equal(changes.length, 0);
  assert.deepEqual(postIds("feed"), [root, created]);
  assert.deepEqual(postIds("thread"), [root, reply]);
  checkBadges(1, 0);
  checkView("waiting", [created], [root]);
}

async function checkSessionRoster() {
  const { name, parent, question } = input.sessionRoster;
  vm.runInContext("state.roster = post.agents; state.questions = post.questions", context);
  context.renderRoster();
  const cards = descendants(elements.get("roster")).filter(
    (node) => node.className === "roster-title" && node.textContent === name,
  );
  assert.equal(cards.length, 1);
  assert.ok(
    descendants(elements.get("roster")).some(
      (node) => node.className === "roster-sub" && node.textContent.split(" / ").includes(`#${parent}`),
    ),
  );
  const composer = elements.get("compose-body");
  composer.value = `@${name}`;
  composer.selectionStart = composer.value.length;
  composer.dispatch("input");
  const suggestions = elements.get("compose-suggestions").children;
  assert.equal(suggestions.length, 1);
  assert.match(suggestions[0].textContent, new RegExp(`@${name}`));

  context.renderQuestions();
  const card = descendants(elements.get("feed")).find((node) => node.dataset.postId === question);
  assert.ok(card.textContent.includes(name));
  assert.equal(
    descendants(card).find((node) => node.tagName === "A").href,
    `https://github.com/o/r/issues/${parent}`,
  );
  assert.ok(!card.textContent.includes("#null"));
}

const check = input.writes ? checkWriteRace
  : input.initial ? checkAttention
  : input.presence ? checkRecipientPresence
  : input.roster_outage ? checkRosterOutage
  : input.sessionRoster ? checkSessionRoster
  : checkHumanPost;
check().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
