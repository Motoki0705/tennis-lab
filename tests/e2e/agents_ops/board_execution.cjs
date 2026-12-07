"use strict";

// Run the production scripts, advancing timers without a browser or a server.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));

class Element {
  constructor(tag = "div") {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.dataset = {};
    this.text = "";
    this.value = "";
    this.hidden = false;
    this.style = {};
    this.events = {};
    this.classList = { toggle() {}, add() {} };
  }
  set textContent(value) {
    this.text = String(value);
    this.children = [];
  }
  get textContent() {
    return this.text + this.children.map((node) => node.textContent).join("");
  }
  append(...nodes) {
    this.children.push(...nodes);
  }
  replaceChildren(...nodes) {
    this.text = "";
    this.children = nodes;
  }
  addEventListener(name, callback) {
    this.events[name] = callback;
  }
  setAttribute(name, value) {
    this[name] = value;
  }
  removeAttribute(name) {
    delete this[name];
  }
  querySelectorAll(selector) {
    return descendants(this).filter((node) => node.tagName === selector.toUpperCase());
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
  contains(node) {
    return descendants(this).includes(node);
  }
  focus() {
    document.activeElement = this;
  }
}
const elements = new Map();
const tabs = ["timeline", "execution", "questions", "waiting", "issues"].map((view) => {
  const node = new Element("button");
  node.dataset.view = view;
  return node;
});
const document = {
  visibilityState: "hidden",
  events: {},
  createElement: (tag) => new Element(tag),
  createTextNode(text) {
    const node = new Element("#text");
    node.textContent = text;
    return node;
  },
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  },
  querySelectorAll: (query) => query === "[data-view]" ? tabs : [],
  querySelector: () => ({ content: "test-csrf" }),
  addEventListener(name, callback) {
    this.events[name] = callback;
  },
};
const element = (id) => document.getElementById(id);
element("execution-empty").hidden = true;
element("execution-observed").textContent = "最終更新 未取得";
element("execution-groups").append(element("execution-counts"), element("execution-grouped-children"));
element("execution-list").append(
  element("execution-parents"), element("execution-sessions"), element("execution-groups"),
);

let now = Date.parse(input.local.observed_at);
class VirtualDate extends Date {
  constructor(...args) {
    super(...(args.length ? args : [now]));
  }
  static now() {
    return now;
  }
}
let serial = 0;
let fail = false;
let holdRefresh = false;
let finishRefresh;
let holdLocal = false;
let finishLocal;
let expireLocal;
let busyLocal = false;
let local = structuredClone(input.local);
let serverRefresh = structuredClone(local.github_refresh);
const timers = new Map();
const requests = [];
const deadlines = new WeakMap();
const response = (body, status = 200) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => structuredClone(body),
});
const localResponse = () => response({
  ...local, observed_at: new Date(now).toISOString(), github_refresh: serverRefresh,
}, fail ? 503 : 200);
const completeRefresh = () => {
  serverRefresh = {
    ...serverRefresh, status: "idle", revision: serverRefresh.revision + 1,
    result: fail ? "failed" : "succeeded",
  };
  if (!fail) {
    // The next local poll sees the updated GitHub cache with live local state.
    local.github = input.refreshed.github;
    local.parents.forEach((parent, index) => {
      parent.children.forEach((child, childIndex) => {
        child.github = input.refreshed.parents[index]?.children[childIndex]?.github ?? child.github;
      });
    });
  }
  return response({ ...input.refreshed, github_refresh: serverRefresh }, fail ? 503 : 200);
};
const context = vm.createContext({
  pendingSubmission: null,
  document,
  Date: VirtualDate,
  URLSearchParams,
  AbortSignal: {
    timeout(delay) {
      const controller = new AbortController();
      deadlines.set(controller.signal, {
        delay,
        expire: () => controller.abort(new DOMException("deadline", "TimeoutError")),
      });
      return controller.signal;
    },
  },
  window: {
    addEventListener() {},
    matchMedia: () => ({ matches: false, addEventListener() {} }),
  },
  location: { hash: "" },
  ResizeObserver: class {
    observe() {}
  },
  setTimeout(callback, delay) {
    const id = ++serial;
    timers.set(id, { callback, delay, due: now + delay });
    return id;
  },
  clearTimeout(id) {
    timers.delete(id);
  },
  fetch: async (url, options) => {
    requests.push(url);
    if (url === "/api/execution?refresh=true") {
      assert.equal(options.signal, undefined);
      if (serverRefresh.status === "running")
        return response({ github_refresh: serverRefresh }, 202);
      serverRefresh = { ...serverRefresh, status: "running", revision: serverRefresh.revision + 1 };
      if (holdRefresh)
        return new Promise((resolve) => { finishRefresh = () => resolve(completeRefresh()); });
      return completeRefresh();
    }
    if (url === "/api/execution") {
      const deadline = deadlines.get(options.signal);
      assert.equal(deadline.delay, 15_000);
      if (holdLocal)
        return new Promise((resolve, reject) => {
          finishLocal = () => resolve(localResponse());
          expireLocal = deadline.expire;
          options.signal.addEventListener("abort", () => reject(options.signal.reason), { once: true });
        });
      if (busyLocal) return response({ github_refresh: serverRefresh }, 202);
      return localResponse();
    }
    assert.ok(url.startsWith("/api/changes?"), `unexpected request ${url}`);
    return response({
      reset: true,
      cursor: "cursor",
      posts: [],
      agents: [],
      human: { name: "human", unread_count: 0 },
      changed_threads: [],
      roster_verified: true,
      roster_observed_at: local.observed_at,
    });
  },
});
for (const name of ["execution.js", "app.js"])
  vm.runInContext(fs.readFileSync(path.join(process.argv[2], name), "utf8"), context);

const settle = async () => {
  await new Promise(setImmediate);
  await new Promise(setImmediate);
};
async function advance(ms) {
  const end = now + ms;
  for (;;) {
    const next = [...timers.entries()].sort(([, a], [, b]) => a.due - b.due)[0];
    if (!next || next[1].due > end) break;
    const [id, timer] = next;
    timers.delete(id);
    now = timer.due;
    timer.callback();
    await settle();
  }
  now = end;
}
const descendants = (node) => [node, ...node.children.flatMap(descendants)];
const view = (name) => tabs.find((node) => node.dataset.view === name).events.click();
const executionRequests = () => requests.filter((url) => url.startsWith("/api/execution"));
const poll = () => advance(10_000);
const list = element("execution-list");
const drawer = element("execution-drawer-content");
const update = element("refresh-execution");
const status = element("execution-refresh");
const error = element("execution-error");
const parents = element("execution-parents");
const sessions = element("execution-sessions");
const groups = element("execution-groups");
const entries = (root) => descendants(root).filter((node) => node.dataset.entry);
const row = (key) => entries(list).find((node) => node.dataset.entry === key);
const keys = (root) => entries(root).map((node) => node.dataset.entry);
const child = (number) => `child:o/r#1/${number}`;
const shortMessage = (text, kind = "action") => ({
  text, kind, status: text ? "visible" : "hidden",
  received_at: text ? input.local.observed_at : null,
});

async function testRows() {
  const [first, second, third] = local.parents;
  const session = local.sessions[1];
  const sessionKey = `session:${session.key}`;
  first.roster.identifier = "運用の確認";
  first.summary.messages = [
    shortMessage("準備を確認します"),
    shortMessage("子の進捗を調べています"),
    shortMessage("この思考は詳細で読む", "reasoning"),
  ];
  second.summary.messages = [shortMessage("連携の動作を確認しています")];
  third.summary.messages = [shortMessage(null)];
  session.summary.messages = [shortMessage("ブラウザを確認しています")];
  assert.deepEqual(requests, [], "hidden pages do not request data");
  document.visibilityState = "visible";

  holdLocal = true;
  fail = true;
  view("execution");
  assert.equal(status.textContent, "実行状況を取得中");
  assert.equal(element("execution-observed").textContent, "最終更新 未取得");
  assert.equal(element("execution-empty").hidden, true);
  finishLocal();
  await settle();
  assert.equal(error.hidden, false);
  assert.doesNotMatch(error.textContent, /前回の表示を保持/);
  holdLocal = false;
  fail = false;
  await poll();
  assert.deepEqual(executionRequests(), ["/api/execution", "/api/execution"]);
  assert.equal(error.hidden, true);
  assert.match(element("execution-observed").textContent, /^最終更新 /);
  assert.doesNotMatch(element("execution-observed").textContent, /GitHub|ローカル|Herdr/);

  assert.equal(element("feed-composer").hidden, true);
  assert.equal(element("execution-panel").hidden, false);
  assert.equal(tabs[1]["aria-pressed"], "true");
  assert.deepEqual(parents.children.map((node) => node.dataset.row),
    ["parent:o/r#2", "parent:o/r#3", "parent:o/r#1"]);
  assert.deepEqual(sessions.children.map((node) => node.dataset.row),
    local.sessions.map((session) => `session:${session.key}`));
  const parent = row("parent:o/r#1");
  assert.ok(parent.textContent.includes(`${first.roster.name}　#1　運用の確認`));
  assert.match(parent.textContent, /待機中.*子の進捗を調べています/);
  assert.doesNotMatch(parent.textContent, /子の進行管理|この思考|準備を確認/);
  assert.equal(parent.querySelectorAll("time")[0].dateTime, input.local.observed_at);
  assert.match(row("parent:o/r#2").textContent, /作業中.*連携の動作を確認/);
  assert.match(row("parent:o/r#3").textContent, /確認待ち.*行動非表示.*時刻未取得/);
  assert.match(row(sessionKey).textContent, /CI確認.*ブラウザを確認/);

  const active = keys(parents).filter((key) => key.startsWith("child:"));
  assert.deepEqual(active, [11, 13, 14, 20].map(child));
  for (const [number, label] of [[11, "実行中"], [13, "失敗"], [14, "停止中"], [20, "更新途絶"]]) {
    const node = row(child(number));
    assert.ok(node.textContent.includes(`#${number}　子${number === 20 ? 11 : number}の作業`));
    assert.ok(node.textContent.includes(label));
    assert.ok(node.textContent.includes("<img src=x onerror=alert(1)>"));
    assert.doesNotMatch(node.textContent, /gpt-6/);
  }
  assert.match(row(child(11)).textContent, /開始 12分前/);
  assert.ok(row(child(20)).querySelectorAll("time")[0].dateTime);
  const grouped = keys(element("execution-grouped-children"));
  assert.deepEqual(grouped, [12, 15, 16, 17, 19, 18].map(child));
  assert.equal(new Set([...active, ...grouped]).size, first.children.length);
  assert.deepEqual(element("execution-counts").children.map((node) => node.textContent), [
    "ターン終了 1", "依存待ち 1", "委任予約済み・未起動 1", "未委任 2", "状態不明 1",
  ]);
  assert.ok(!groups.open);
  groups.open = true;

  assert.equal(element("execution-drawer").hidden, true);
  parent.events.click();
  assert.equal(element("execution-drawer").hidden, false);
  assert.match(drawer.textContent, /子の進行管理.*照合/);
  assert.match(drawer.textContent, /行動説明・思考サマリー.*準備を確認.*この思考/);
  assert.equal(drawer.querySelectorAll("a")[0].href, "https://github.com/o/r/issues/1");
  element("close-execution-drawer").events.click();
  assert.equal(document.activeElement, parent);

  row(sessionKey).events.click();
  assert.match(drawer.textContent, /作業ディレクトリを確認したHerdrの会話.*ブラウザを確認/);
  element("execution-panel").events.keydown({ key: "Escape" });
  assert.equal(element("execution-drawer").hidden, true);

  row(child(14)).events.click();
  assert.match(drawer.textContent, /停止記録.*依存PRを待っています.*親が差分を確認/);
  row(child(20)).events.click();
  assert.match(drawer.textContent, /更新途絶.*300秒.*判定根拠/);
  assert.match(drawer.textContent, /gpt-6.1-sol · max.*runner.result/);
  assert.match(drawer.textContent, /先に入力を確認.*時刻未取得.*非表示（秘匿検査）.*<img src=x onerror=alert\(1\)>/);
  assert.equal(drawer.querySelectorAll("img").length, 0);

  drawer.scrollTop = 27;
  list.scrollTop = 48;
  const changed = first.children.find((child) => child.child === 20);
  changed.summary.messages.push(shortMessage("更新を待ちながらログを確認"));
  first.herdr.session.state = "working";
  second.herdr.session.state = "idle";
  first.summary.messages.push(shortMessage("回帰テストを実行しています"));
  await poll();
  assert.deepEqual(parents.children.map((node) => node.dataset.row),
    ["parent:o/r#1", "parent:o/r#3", "parent:o/r#2"]);
  assert.match(row("parent:o/r#1").textContent, /作業中.*回帰テストを実行/);
  assert.equal(row(child(20))["aria-expanded"], "true");
  assert.equal(groups.open, true);
  assert.equal(list.scrollTop, 48);
  assert.equal(drawer.scrollTop, 27);
  assert.match(drawer.textContent, /更新を待ちながらログを確認/);
  element("close-execution-drawer").events.click();
}

async function testRefreshAndFailures() {
  holdRefresh = true;
  update.events.click();
  await settle();
  assert.equal(update.disabled, true);
  assert.match(status.textContent, /GitHub・Herdrを取得中/);
  const before = executionRequests().length;
  const action = local.parents[0].summary.messages;
  action.push(shortMessage("GitHub取得中も新しいローカル観測"));
  await poll();
  update.events.click();
  await poll();
  assert.deepEqual(executionRequests().slice(before), ["/api/execution", "/api/execution"]);
  assert.match(list.textContent, /GitHub取得中も新しいローカル観測/);
  finishRefresh();
  await settle();
  holdRefresh = false;
  assert.equal(update.disabled, false);
  assert.match(list.textContent, /GitHub取得中も新しいローカル観測/);
  assert.ok(element("execution-counts").textContent.includes("完了 2"));
  assert.ok(element("execution-counts").textContent.includes("未委任 1"));
  assert.deepEqual(keys(parents).filter((key) => key.startsWith("child:")), [11, 13, 14, 20].map(child));
  row(child(12)).events.click();
  assert.match(drawer.textContent, /PR #88.*gpt-6.1-sol（指定値）/);
  assert.equal(drawer.querySelectorAll("a")[1].href, "https://github.com/o/r/pull/88");
  element("close-execution-drawer").events.click();

  // A different browser already requested GitHub. An older response cannot
  // enable the button while that newer revision is running.
  serverRefresh = { ...serverRefresh, status: "running", revision: serverRefresh.revision + 1 };
  update.events.click();
  await settle();
  assert.equal(update.disabled, true);
  context.olderRefresh = { ...serverRefresh, status: "idle", revision: 0 };
  vm.runInContext("executionView.observeRefresh(olderRefresh)", context);
  assert.equal(update.disabled, true);
  serverRefresh = { epoch: "new-web-process", status: "idle", revision: 0, result: null };
  await poll();
  assert.equal(update.disabled, false);

  fail = true;
  update.events.click();
  await settle();
  assert.match(error.textContent, /更新に失敗.*前回の表示を保持.*ローカル.*GitHub.*Herdr.*自律dispatcher未使用/);
  fail = false;
  await poll();
  assert.equal(error.hidden, false, "a manual error survives a local success");
  update.events.click();
  await settle();
  assert.equal(error.hidden, true);

  const previous = list.textContent;
  const observed = element("execution-observed").textContent;
  busyLocal = true;
  await advance(30_000);
  assert.equal(list.textContent, previous);
  assert.equal(element("execution-observed").textContent, observed);
  assert.match(status.textContent, /更新が遅れています.*サーバーで取得中/);
  assert.equal(error.hidden, true);
  busyLocal = false;
  holdLocal = true;
  await poll();
  const inFlight = executionRequests().length;
  await vm.runInContext("executionView.load()", context);
  update.events.click();
  await advance(3000);
  assert.equal(executionRequests().length, inFlight);
  assert.match(status.textContent, /実行状況の応答を待っています/);
  expireLocal();
  await settle();
  holdLocal = false;
  assert.match(error.textContent, /取得に失敗.*15秒以内に応答がありません.*前回の表示を保持/);
  assert.equal(list.textContent, previous);
  await poll();
  assert.equal(error.hidden, true);
  assert.equal(status.textContent, "");

  const parentsBefore = local.parents;
  local.parents = [];
  await poll();
  assert.equal(element("execution-empty").hidden, false);
  assert.ok(sessions.children.length, "empty parents do not hide unregistered sessions");
  local.parents = parentsBefore;
  await poll();
  assert.equal(element("execution-empty").hidden, true);
}

async function testTabSwitches() {
  document.visibilityState = "hidden";
  document.events.visibilitychange();
  assert.equal(timers.size, 0);
  const count = executionRequests().length;
  update.events.click();
  assert.equal(executionRequests().length, count);
  document.visibilityState = "visible";
  document.events.visibilitychange();
  await settle();
  assert.equal(executionRequests().length, count + 1);
  view("timeline");
  await settle();
  assert.equal(element("execution-panel").hidden, true);
  assert.equal(element("feed-composer").hidden, false);
  assert.ok(![...timers.values()].some((timer) => timer.delay === 10_000));

  // A conversation POST that finishes after switching tabs must leave the
  // execution view selected and keep the conversation poll stopped.
  vm.runInContext(
    "writeJSON = async () => new Promise(resolve => { pendingSubmission = resolve; })",
    context,
  );
  element("compose-body").value = "送信中の投稿";
  const submission = element("compose").events.submit({ preventDefault() {} });
  view("execution");
  await settle();
  context.pendingSubmission({ post: input.post });
  await submission;
  await settle();
  assert.equal(vm.runInContext("state.view", context), "execution");
  assert.ok(![...timers.values()].some((timer) => timer.delay === 3000));
  view("timeline");
  await settle();
  const before = executionRequests().length;
  await vm.runInContext("executionView.load()", context);
  assert.equal(executionRequests().length, before);
  holdLocal = true;
  view("execution");
  view("timeline");
  finishLocal();
  await settle();
  assert.ok(![...timers.values()].some((timer) => timer.delay === 10_000));
}

async function main() {
  await testRows();
  await testRefreshAndFailures();
  await testTabSwitches();
}
main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
