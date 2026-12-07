"use strict";

const EXECUTION_POLL_MS = 10_000;
const EXECUTION_TIMEOUT_MS = 15_000;
const EXECUTION_SLOW_MS = 3_000;
const EXECUTION_STALE_MS = 30_000;

const HERDR_MATCH = {
  owner: "Herdrの担当表示を照合",
  native: "Herdrの会話参照を照合",
  owner_native: "Herdrの担当表示と会話参照を照合",
};
const ACTIVE_CHILDREN = new Set(["running", "failed", "stopped", "stalled"]);
const GROUPED_CHILDREN = new Map([
  ["turn_completed", "ターン終了"],
  ["completed", "完了"],
  ["dependency_wait", "依存待ち"],
  ["not_started", "委任予約済み・未起動"],
  ["not_delegated", "未委任"],
  ["unknown", "状態不明"],
]);
const EVIDENCE_LABELS = {
  contract_verified: "現在の委任と実行記録を照合",
  identity_verified: "runnerの生存を照合",
  turn_result_only_not_task_acceptance: "共通ランナーのターン終了結果",
  explicit_stop_record: "明示された停止記録",
  dependency_unavailable: "依存先の準備待ち",
  reserved: "現在の委任に実行記録なし",
  not_delegated: "委任予約なし",
};
const ACTION_HEADING = /^#{1,6}(?:\s+|$)/;
const ACTION_PREFIX = /^(?:>\s*|(?:[-+*]|\d+[.)])\s+(?:\[[ xX]\]\s+)?)+/;
const TABLE_SEPARATOR = /^\|?\s*:?-+:?(?:\s*\|\s*:?-+:?)+\s*\|?$/;
const INLINE_MARKUP = /(`+)(.*?)\1|(\*{1,3})(?!\s)(.+?)(?<!\s)\3|(?<!\w)(_{1,3})(?!\s)(.+?)(?<!\s)\5(?!\w)/g;

function actionLead(text) {
  const lines = text.trim().split(/\r?\n/);
  const paragraph = [];
  let heading = "";
  for (const [index, raw] of lines.entries()) {
    const line = raw.trim().replace(ACTION_PREFIX, "");
    if (!line || TABLE_SEPARATOR.test(line) || /^(?:`{3,}|~{3,})/.test(line)) {
      if (paragraph.length) break;
      continue;
    }
    if (ACTION_HEADING.test(line)) {
      if (paragraph.length) break;
      heading ||= line.replace(ACTION_HEADING, "").replace(/\s+#+$/, "");
      continue;
    }
    const table = line.startsWith("|") || line.endsWith("|") ||
      TABLE_SEPARATOR.test(lines[index + 1]?.trim() ?? "");
    paragraph.push(table ? line.replace(/(?<!\\)\|/g, " ") : line);
  }
  return (paragraph.join(" ") || heading)
    .replace(INLINE_MARKUP, (_, _ticks, code, _stars, emphasis, _underscores, italic) =>
      code ?? emphasis ?? italic,
    )
    .replace(/`+/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function actionPreview(messages) {
  let hidden = 0;
  let unavailable = 0;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message.status === "hidden") {
      hidden += 1;
      continue;
    }
    const text = message.status === "visible" ? actionLead(message.text) : "";
    if (text) {
      const omitted = [];
      if (hidden) omitted.push(`${hidden}件非表示`);
      if (unavailable) omitted.push(`${unavailable}件未取得`);
      return {
        text,
        receivedAt: message.received_at,
        notice: omitted.length ? `以降${omitted.join("・")}` : "",
      };
    }
    unavailable += 1;
  }
  return {
    text: hidden ? "行動非表示" : "行動未取得",
    receivedAt: messages.at(-1)?.received_at,
  };
}

function workerActions({ message, messages }) {
  if (message.status === "visible" && actionLead(message.text)) return [message];

  // The worker history mixes speech and summaries. Use its recorded order
  // up to the last known speech, with the separate latest message counted once.
  const latest = messages.findLastIndex((entry) =>
    entry.received_at === message.received_at &&
    entry.status === message.status &&
    entry.text === message.text,
  );
  if (latest !== -1) return [...messages.slice(0, latest), message];
  const before = Date.parse(message.received_at);
  const earlier = Number.isFinite(before)
    ? messages.filter((entry) => !entry.received_at || Date.parse(entry.received_at) <= before)
    : messages;
  return [...earlier, message];
}

class ExecutionView {
  constructor() {
    this.active = false;
    this.busy = false;
    this.localSlow = false;
    this.localDeferred = false;
    this.timer = null;
    this.staleTimer = null;
    this.data = null;
    this.error = null;
    this.refreshError = null;
    this.refreshBusy = false;
    this.refreshState = "idle";
    this.refreshRevision = -1;
    this.refreshEpoch = null;
    this.needsLocal = false;
    this.selected = null;
    this.items = new Map();
    this.rows = new Map();
    this.drawerSignature = null;
    this.narrow = window.matchMedia("(max-width: 1150px)");
    this.narrow.addEventListener("change", () => this.updateOverlay());
    byId("refresh-execution").addEventListener("click", () => this.refreshGithub());
    byId("close-execution-drawer").addEventListener("click", () => this.select(null));
    byId("execution-panel").addEventListener("keydown", (event) => {
      if (event.key === "Escape" && this.selected) this.select(null);
    });
  }

  setActive(active) {
    this.active = active;
    clearTimeout(this.timer);
    this.scheduleStaleNotice();
    if (active) this.load();
  }

  scheduleStaleNotice() {
    clearTimeout(this.staleTimer);
    if (!this.active || document.visibilityState !== "visible" || !this.data) return;
    const remaining = Date.parse(this.data.observed_at) + EXECUTION_STALE_MS - Date.now();
    this.renderRefresh();
    if (remaining > 0)
      this.staleTimer = setTimeout(() => this.renderRefresh(), remaining);
  }

  async load() {
    clearTimeout(this.timer);
    if (!this.active || document.visibilityState !== "visible" || this.busy)
      return;
    this.busy = true;
    this.needsLocal = false;
    this.renderRefresh();
    const progress = setTimeout(() => {
      this.localSlow = true;
      this.renderRefresh();
    }, EXECUTION_SLOW_MS);
    try {
      // The server keeps its collection lock even if this browser times out.
      const data = await getJSON("/api/execution", EXECUTION_TIMEOUT_MS);
      this.localDeferred = !data.observed_at;
      this.observeRefresh(data.github_refresh);
      if (data.observed_at) {
        this.data = data;
        this.error = null;
        this.render();
        this.scheduleStaleNotice();
      }
      this.renderError();
    } catch (error) {
      this.localDeferred = false;
      this.error = error.name === "TimeoutError"
        ? new Error("15秒以内に応答がありませんでした。")
        : error;
      this.renderError();
    } finally {
      clearTimeout(progress);
      this.busy = false;
      this.localSlow = false;
      this.renderRefresh();
      if (this.active && document.visibilityState === "visible")
        this.timer = setTimeout(() => this.load(), this.needsLocal ? 0 : EXECUTION_POLL_MS);
    }
  }

  async refreshGithub() {
    if (
      !this.active ||
      document.visibilityState !== "visible" ||
      this.busy ||
      this.localDeferred ||
      this.refreshBusy ||
      this.refreshState === "running"
    )
      return;
    this.refreshBusy = true;
    this.renderRefresh();
    try {
      // GitHub can take minutes. Local observations keep their own timer.
      const data = await getJSON("/api/execution?refresh=true", null);
      this.observeRefresh(data.github_refresh);
    } catch (error) {
      this.refreshError = error;
      // A network failure does not prove the server operation has finished.
      this.refreshState = "running";
    } finally {
      this.refreshBusy = false;
      this.renderRefresh();
      this.renderError();
      this.needsLocal = true;
      // The manual response's local data may predate a newer poll.
      this.load();
    }
  }

  observeRefresh(meta) {
    if (meta.epoch !== this.refreshEpoch) {
      this.refreshEpoch = meta.epoch;
      this.refreshRevision = -1;
    }
    if (meta.revision < this.refreshRevision) return;
    const advanced = meta.revision > this.refreshRevision;
    this.refreshRevision = meta.revision;
    this.refreshState = meta.status;
    if (advanced && meta.status === "idle") {
      if (meta.result === "succeeded") this.refreshError = null;
      if (meta.result === "failed" && !this.refreshError)
        this.refreshError = new Error("次の更新で再試行できます。");
    }
    this.renderRefresh();
  }

  renderRefresh() {
    const running = this.refreshBusy || this.refreshState === "running";
    const parts = [];
    if (this.data && Date.now() - Date.parse(this.data.observed_at) >= EXECUTION_STALE_MS)
      parts.push("更新が遅れています");
    if (running) parts.push("GitHub・Herdrを取得中");
    if (this.localSlow) parts.push("実行状況の応答を待っています");
    else if (this.localDeferred) parts.push("サーバーで取得中");
    else if (this.busy && !this.data) parts.push("実行状況を取得中");
    const status = byId("execution-refresh");
    const text = parts.join(" · ");
    if (status.textContent !== text) status.textContent = text;
    const update = byId("refresh-execution");
    update.disabled = running || this.busy || this.localDeferred;
    update.textContent = running || this.localDeferred ? "取得中…" : "更新";
  }

  renderError() {
    const parts = [];
    if (this.refreshError)
      parts.push(`GitHub・Herdrの更新に失敗しました。${this.refreshError.message}`);
    if (this.error)
      parts.push(`実行状況の取得に失敗しました。${this.error.message}`);
    const node = byId("execution-error");
    node.hidden = !parts.length;
    if (parts.length) {
      const previous = this.data;
      if (previous) parts.push("前回の表示を保持しています。");
      parts.push(`前回取得 ローカル ${this.time(previous?.observed_at)} · GitHub ${this.time(previous?.github.fetched_at)} · Herdr ${this.time(previous?.herdr.observed_at)} · ${previous?.dispatcher.label ?? "dispatcher 未取得"}`);
    }
    node.textContent = parts.join(" ");
  }

  time(value) {
    return value ? formatTime(value) : "未取得";
  }

  timeNode(value, { seconds = false, missing = "時刻未取得" } = {}) {
    if (!value) return element("span", missing, "execution-time");
    const date = new Date(value);
    const time = date.toLocaleTimeString("ja-JP", {
      hour: "2-digit", minute: "2-digit", ...(seconds ? { second: "2-digit" } : {}),
      hour12: false,
    });
    const day = date.toDateString() === new Date().toDateString()
      ? "" : `${date.getMonth() + 1}/${date.getDate()} `;
    const node = element("time", day + time, "execution-time");
    node.dateTime = value;
    node.title = this.time(value);
    return node;
  }

  text(value) {
    if (!value || value.status === "unavailable") return "未取得";
    if (value.status === "hidden") return "非表示（秘匿検査）";
    return `${value.text}${value.truncated ? "…（一部省略）" : ""}`;
  }

  link(repo, number, kind = "issues", label = `#${number}`) {
    const [owner, name] = repo.split("/");
    const link = element("a", label);
    link.href = `https://github.com/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/${kind}/${encodeURIComponent(number)}`;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
  }

  childStatus(child) {
    if (child.updates_stalled) return "stalled";
    if (ACTIVE_CHILDREN.has(child.status)) return child.status;
    const github = child.github;
    if (github.status === "observed" &&
        (github.issue.state === "closed" || github.pull_requests.some((pr) => pr.merged)))
      return "completed";
    return child.status;
  }

  childTitle(child) {
    const title = child.title;
    if (title.status === "visible") return `${title.text}${title.truncated ? "…" : ""}`;
    return title.status === "hidden" ? "題名非表示" : "題名未取得";
  }

  parentTitle(parent) {
    return [parent.roster.name || "未割当", `#${parent.parent}`, parent.roster.identifier]
      .filter(Boolean).join("　");
  }

  sessionTitle(session) {
    if (session.title_status === "redacted") return "端末題名非表示";
    return session.title || "端末題名未取得";
  }

  childTime(child, status, actionTime) {
    if (status === "running" && child.run?.started_at) {
      const seconds = Math.max(0, Math.floor(
        (Date.parse(this.data.observed_at) - Date.parse(child.run.started_at)) / 1000,
      ));
      return element("span", `開始 ${elapsedTime(seconds)}`, "execution-time");
    }
    if (!child.last_activity_at || child.last_activity_at === actionTime) return null;
    const activity = element("span", "", "execution-time");
    activity.append(document.createTextNode("最終活動 "), this.timeNode(child.last_activity_at));
    return activity;
  }

  row(item, title, status, label, activity = null, workerTime = null) {
    const node = button("", "execution-row", () => this.select(
      this.selected === item.key ? null : item.key,
    ));
    node.dataset.entry = item.key;
    node.setAttribute("aria-controls", "execution-drawer");
    node.setAttribute("aria-expanded", String(this.selected === item.key));
    const state = element("span", label, `execution-state state-${status}`);
    const stateMeta = element("span", "", "execution-state-meta");
    stateMeta.append(state);
    if (workerTime) stateMeta.append(workerTime);
    node.append(element("strong", title, "execution-title"), stateMeta);
    if (activity) {
      const meta = element("span", "", "execution-action-meta");
      meta.append(this.timeNode(activity.receivedAt));
      if (activity.notice) meta.append(element("span", activity.notice, "execution-action-note"));
      node.append(element("span", activity.text, "execution-action"), meta);
    }
    this.items.set(item.key, item);
    this.rows.set(item.key, node);
    return node;
  }

  childRow(parent, child, status, grouped = false) {
    const key = `child:${parent.repo}#${parent.parent}/${child.child}`;
    const item = { key, kind: "child", parent, child, status };
    const label = status === "stalled" ? "更新途絶" : GROUPED_CHILDREN.get(status) ?? child.label;
    const activity = grouped ? null : actionPreview(workerActions(child.summary));
    const row = element("li");
    row.append(this.row(
      item, `#${child.child}　${this.childTitle(child)}`, status, label,
      activity, activity ? this.childTime(child, status, activity.receivedAt) : null,
    ));
    return row;
  }

  parentRow(parent, children) {
    const state = parent.herdr.session.state;
    const key = `parent:${parent.repo}#${parent.parent}`;
    const row = element("li", "", "execution-parent");
    row.dataset.row = key;
    row.append(this.row(
      { key, kind: "parent", parent }, this.parentTitle(parent), state, labels[state],
      actionPreview(parent.summary.messages.filter((message) => message.kind === "action")),
    ));
    if (children.children.length) row.append(children);
    return row;
  }

  sessionRow(session) {
    const key = `session:${session.key}`;
    const row = element("li");
    row.dataset.row = key;
    row.append(this.row(
      { key, kind: "session", session }, this.sessionTitle(session), session.state,
      labels[session.state],
      actionPreview(session.summary.messages.filter((message) => message.kind === "action")),
    ));
    return row;
  }

  parentPriority(parent, children) {
    const state = parent.herdr.session.state;
    if (state === "working" || children.some(({ status }) => status === "running")) return 0;
    if (state === "blocked" || children.some(({ status }) => ACTIVE_CHILDREN.has(status))) return 1;
    return 2;
  }

  render() {
    const data = this.data;
    byId("execution-observed").replaceChildren(
      document.createTextNode("最終更新 "),
      this.timeNode(data.observed_at, { seconds: true }),
    );

    const list = byId("execution-list");
    const scrolled = list.scrollTop;
    const focused = document.activeElement?.dataset.entry;
    this.items.clear();
    this.rows.clear();
    const parents = data.parents.map((parent) => {
      const children = parent.children.map((child) => ({ child, status: this.childStatus(child) }));
      return { parent, children, priority: this.parentPriority(parent, children) };
    }).sort((a, b) => a.priority - b.priority);
    const counts = new Map([...GROUPED_CHILDREN.keys()].map((status) => [status, 0]));
    const parentRows = [];
    const grouped = [];
    for (const { parent, children } of parents) {
      const active = element("ul", "", "execution-children");
      const remaining = element("ul", "", "execution-grouped-rows");
      for (const { child, status } of children) {
        if (ACTIVE_CHILDREN.has(status)) {
          active.append(this.childRow(parent, child, status));
        } else {
          counts.set(status, counts.get(status) + 1);
          remaining.append(this.childRow(parent, child, status, true));
        }
      }
      parentRows.push(this.parentRow(parent, active));
      if (remaining.children.length) {
        const group = element("li", "", "execution-grouped-parent");
        group.append(element("h3", this.parentTitle(parent)), remaining);
        grouped.push(group);
      }
    }
    byId("execution-parents").replaceChildren(...parentRows);
    byId("execution-empty").hidden = Boolean(parents.length);
    byId("execution-unregistered").hidden = !data.sessions.length;
    byId("execution-sessions").replaceChildren(...data.sessions.map((session) =>
      this.sessionRow(session),
    ));

    const labels = [...counts].filter(([, count]) => count > 0).map(([status, count]) =>
      element("span", `${GROUPED_CHILDREN.get(status)} ${count}`),
    );
    byId("execution-groups").hidden = !grouped.length;
    byId("execution-counts").replaceChildren(...labels);
    byId("execution-grouped-children").replaceChildren(...grouped);

    this.renderDrawer();
    list.scrollTop = scrolled;
    if (focused) this.focusRow(focused);
  }

  focusRow(key) {
    const row = this.rows.get(key);
    const group = byId("execution-groups");
    const target = row && (!group.contains(row) || group.open)
      ? row : !group.hidden ? byId("execution-counts") : byId("refresh-execution");
    target.focus({ preventScroll: true });
  }

  updateOverlay() {
    byId("execution-list").inert = Boolean(this.selected && this.narrow.matches);
  }

  select(key) {
    const previous = this.selected;
    this.selected = key;
    this.rows.get(previous)?.setAttribute("aria-expanded", "false");
    this.rows.get(key)?.setAttribute("aria-expanded", "true");
    this.renderDrawer();
    if (key) {
      byId("execution-drawer-content").scrollTop = 0;
      byId("close-execution-drawer").focus({ preventScroll: true });
    } else if (previous) {
      this.focusRow(previous);
    }
  }

  renderDrawer() {
    const open = Boolean(this.selected);
    byId("execution-drawer").hidden = !open;
    byId("execution-body").classList.toggle("drawer-open", open);
    this.updateOverlay();
    if (!open) {
      this.drawerSignature = null;
      return;
    }
    const item = this.items.get(this.selected);
    const detail = item?.child ?? item?.session ?? (item?.parent && {
      roster: item.parent.roster,
      herdr: item.parent.herdr,
      summary: item.parent.summary,
    });
    const signature = JSON.stringify(
      [this.selected, detail, this.data.stale_after_seconds],
      (key, value) => key === "observed_at" ? undefined : value,
    );
    if (signature === this.drawerSignature) return;
    this.drawerSignature = signature;

    const content = byId("execution-drawer-content");
    const scroll = content.scrollTop;
    const links = () => [...content.querySelectorAll("a")];
    const focused = links().indexOf(document.activeElement);
    let title = "詳細";
    let nodes;
    if (!item) {
      nodes = [element("p", "選択した行は今回の観測にありません。", "execution-note")];
    } else if (item.kind === "child") {
      title = `#${item.child.child}　${this.childTitle(item.child)}`;
      nodes = this.childDetail(item);
    } else if (item.kind === "parent") {
      title = this.parentTitle(item.parent);
      nodes = this.parentDetail(item.parent);
    } else {
      title = this.sessionTitle(item.session);
      nodes = this.sessionDetail(item.session);
    }
    byId("execution-drawer-heading").textContent = title;
    content.replaceChildren(...nodes);
    content.scrollTop = scroll;
    if (focused >= 0) links()[focused]?.focus({ preventScroll: true });
  }

  detailFacts(facts) {
    const list = element("dl", "", "execution-facts");
    for (const [label, value] of facts) {
      list.append(element("dt", label), element("dd", value));
    }
    return list;
  }

  actionSummaries(summary) {
    const box = element("section", "", "execution-summary");
    box.append(element("h3", "行動説明・思考サマリー"));
    const messages = summary?.messages || [];
    if (!messages.length) {
      box.append(element("p", "未取得", "execution-note"));
    } else {
      const list = element("ol", "", "execution-steps");
      for (const msg of messages) {
        const step = element("li", "", "execution-step");
        const meta = element("div", "", "execution-step-meta");
        if (msg.kind)
          meta.append(element("span", msg.kind === "reasoning" ? "思考サマリー" : "行動説明"));
        meta.append(this.timeNode(msg.received_at));
        step.append(meta, element("p", this.text(msg), "execution-step-text"));
        list.append(step);
      }
      box.append(list);
    }
    if (summary?.tail_truncated)
      box.append(element("p", "読取上限により過去の要約を省略しています。", "execution-note"));
    return box;
  }

  sessionDetail(session) {
    return [
      this.detailFacts([
        ["セッション", session.label],
        ["状態", labels[session.state]],
        ["判定根拠", "作業ディレクトリを確認したHerdrの会話"],
      ]),
      this.actionSummaries(session.summary),
    ];
  }

  parentDetail(parent) {
    const { method, session } = parent.herdr;
    return [
      this.link(parent.repo, parent.parent, "issues", `Issue #${parent.parent}`),
      this.detailFacts([
        ["セッション", session.label],
        ["端末題名", this.sessionTitle(session)],
        ["状態", labels[session.state]],
        ["判定根拠", HERDR_MATCH[method]],
      ]),
      this.actionSummaries(parent.summary),
    ];
  }

  workerLine(worker) {
    if (worker.model.basis === "not_started") return "未起動";
    const settings = [worker.model, worker.effort].map(({ value, basis }) =>
      value ? value + (basis === "selected" ? "（指定値）" : "") : "未取得",
    );
    return [worker.agent, ...settings].filter(Boolean).join(" · ");
  }

  stopRecord(record, label) {
    const node = element("section", "", "execution-stop");
    const fields = {
      reason: "理由",
      facts: "確認事実",
      impact: "影響",
      resume_condition: "再開条件",
      next_action: "次の対応",
    };
    node.append(element("h3", label));
    node.append(this.detailFacts(Object.entries(record).map(([key, value]) =>
      [fields[key] || key, this.text(value)],
    )));
    return node;
  }

  childDetail({ parent, child, status }) {
    const github = child.github;
    const issueState = github.status === "observed" ? github.issue?.state : null;
    const issueLabel = issueState === "open"
      ? "Issue 未完了（OPEN）"
      : issueState === "closed" ? "Issue 完了（CLOSED）" : "Issue 未取得";
    const links = element("div", "", "execution-detail-links");
    links.append(this.link(parent.repo, child.child, "issues", `Issue #${child.child}`));
    if (github.status === "observed") {
      for (const pr of github.pull_requests)
        links.append(this.link(parent.repo, pr.number, "pull", `PR #${pr.number}`));
    }
    const facts = [
      ["親", this.parentTitle(parent)],
      ["状態", status === "stalled" ? `${child.label} · 更新途絶` : GROUPED_CHILDREN.get(status) ?? child.label],
      ["ワーカー", this.workerLine(child.worker)],
      ["GitHub", issueLabel],
    ];
    if (child.run?.turn_end_reason) facts.push(["ターン終了理由", child.run.turn_end_reason]);
    const nodes = [links, this.detailFacts(facts)];
    if (child.updates_stalled)
      nodes.push(element(
        "p", `更新途絶 · ${this.data.stale_after_seconds}秒を超えてイベントの受信がありません。`,
        "execution-warning",
      ));
    const remoteStop = github.status === "observed" && github.stopped
      ? github.stop_record : null;
    if (remoteStop && Object.keys(remoteStop).length)
      nodes.push(this.stopRecord(remoteStop, "GitHubの停止記録"));
    // The collector may already have projected this same GitHub record.
    if (Object.keys(child.stop_record).length &&
        JSON.stringify(child.stop_record) !== JSON.stringify(remoteStop))
      nodes.push(this.stopRecord(child.stop_record, "停止記録"));

    const evidence = element("section", "", "execution-evidence");
    evidence.append(element("h3", "判定根拠"));
    const reasons = element("ul");
    for (const { source, fields, code } of child.evidence) {
      const reason = element("li");
      reason.append(
        element("strong", EVIDENCE_LABELS[code] || code),
        element("p", [source, ...fields].join(" · "), "execution-note"),
      );
      reasons.append(reason);
    }
    evidence.append(reasons);
    nodes.push(evidence, this.actionSummaries(child.summary));
    return nodes;
  }
}
