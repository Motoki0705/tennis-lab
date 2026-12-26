import { ImageViewer } from "./viewer.mjs";
import { FrameBuffer, SequentialClock } from "./playback.mjs";
import { fillIcons, icon } from "./icons.mjs";
import { PlayTimeline } from "./play_intervals.mjs";
import {
  renderReviewFilters, renderSceneReview, renderFrameReview,
  renderJumpOptions, updateJumpButtons, jumpTarget, renderDatasetOverview,
  sourceLabels,
} from "./review.mjs";
const $ = (id) => document.getElementById(id);
let statisticsPanel = null;
let inspection = null;
fillIcons();
const state = {
  catalog: null,
  dataset: "",
  scene: null,
  review: null,
  frame: 0,
  displayedFrame: 0,
  total: 0,
  page: 0,
  sceneTotal: 0,
  visible: [],
  sceneToken: 0,
  listToken: 0,
  catalogToken: 0,
  frameToken: 0,
  checkpoint: "",
  prediction: new Map(),
  buffer: null,
  retiredBuffers: [],
  playerDataset: "",
  playToken: 0,
  busyToken: null,
  paintTimes: [],
  running: false,
  playing: false,
  scrub: null,
  resumeClip: false,
  timer: null,
};
const viewer = new ImageViewer(
  $("view"),
  (scale) => ($("zoom").textContent = `${Math.round(scale * 100)}%`),
);
const playTimeline = new PlayTimeline($("play-intervals"), seekTo);
let courtReview = null;
const query = (values) =>
  new URLSearchParams(
    Object.entries(values).filter(([, v]) => v !== null && v !== undefined),
  ).toString();
function status(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}
async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok)
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail),
    );
  return data;
}
function showWarnings(messages) {
  $("warnings").replaceChildren(
    ...messages.map((text) => {
      const p = document.createElement("p");
      p.textContent = text;
      return p;
    }),
  );
}
function checkpoint() {
  return state.catalog?.checkpoints.find((c) => c.id === state.checkpoint);
}
function updateRun() {
  $("infer").disabled =
    state.running ||
    !state.scene ||
    !checkpoint() ||
    Boolean(checkpoint()?.error);
  $("infer-label").textContent = state.running ? "推論中..." : "推論を実行";
  for (const id of ["start", "count", "threshold", "device"])
    $(id).disabled = state.running;
}
function stop() {
  if (state.scrub) {
    clearTimeout(state.scrub.previewTimer);
    clearTimeout(state.scrub.finishTimer);
    state.scrub = null;
  }
  state.playing = false;
  state.resumeClip = false;
  state.replay = null;
  if (inspection) {
    $("replay").textContent = "前後を再生";
    $("mark-panel").inert = false;
  }
  cancelAnimationFrame(state.timer);
  state.playToken++;
  state.frameToken++;
  viewer.token++;
  $("buffer-status").textContent = "";
  $("play").innerHTML = icon("play");
}
function resetScene() {
  stop();
  playTimeline.clear();
  inspection?.clear();
  state.sceneToken++;
  state.frameToken++;
  state.scene = null;
  state.review = null;
  renderSceneReview(null);
  renderFrameReview(null);
  courtReview?.clear();
  renderJumpOptions(null);
  state.total = 0;
  state.frame = 0;
  state.displayedFrame = 0;
  state.resultWarnings = [];
  viewer.clear();
  for (const key of ["scene", "frame", "people", "playerMode"])
    delete $("view").dataset[key];
  state.buffer?.dispose();
  for (const buffer of state.retiredBuffers) buffer.dispose();
  state.retiredBuffers = [];
  state.buffer = null;
  $("player-status").textContent = "";
  $("actual-fps").textContent = "実測 — fps";
  state.prediction.clear();
  $("empty").hidden = false;
  $("frame-name").textContent = "";
  $("scene-title").textContent = "未選択";
  $("resolution").textContent = "";
  $("seek").max = "0";
  $("seek").value = "0";
  $("frame-position").textContent = "0 / 0";
  $("metrics").replaceChildren();
  updateRun();
}
function renderCheckpoints() {
  const term = $("checkpoint-search").value.toLowerCase();
  const select = $("checkpoint");
  select.replaceChildren(new Option("未選択", ""));
  for (const item of state.catalog.checkpoints) {
    if (
      item.id !== state.checkpoint &&
      !`${item.label} ${item.path}`.toLowerCase().includes(term)
    )
      continue;
    const opt = new Option(
      `${item.error ? "[非対応] " : ""}${item.label}`,
      item.id,
    );
    opt.disabled = Boolean(item.error);
    opt.title = item.error || item.path;
    select.append(opt);
  }
  select.value = state.checkpoint;
  const rejected = state.catalog.checkpoints.filter(
    (c) => c.error && `${c.label} ${c.path}`.toLowerCase().includes(term),
  );
  $("checkpoint-errors").hidden = !rejected.length;
  $("checkpoint-errors")
    .querySelector("div")
    .replaceChildren(
      ...rejected.map((c) => {
        const p = document.createElement("p");
        p.className = "muted";
        p.textContent = `${c.label}: ${c.error}`;
        return p;
      }),
    );
}
function renderDatasets() {
  const cp = checkpoint();
  const items = state.catalog.datasets.filter(
    (d) => !cp || cp.compatible_datasets.includes(d.id),
  );
  const previous = state.dataset;
  if (!items.some((d) => d.id === state.dataset && d.available))
    state.dataset = items.find((d) => d.available)?.id || "";
  if (state.dataset !== previous) {
    state.page = 0;
    resetScene();
  }
  $("datasets").replaceChildren(
    ...items.map((d) => {
      const b = document.createElement("button");
      b.className = `dataset ${d.id === state.dataset ? "selected" : ""}`;
      b.disabled = !d.available;
      b.title = d.reason || d.path;
      b.innerHTML = icon("folder");
      const span = document.createElement("span");
      span.className = "name";
      span.textContent = d.label;
      const count = document.createElement("span");
      count.className = "count";
      count.textContent = d.available ? String(d.count ?? "") : "未配置";
      b.append(span, count);
      b.onclick = () => {
        if (inspection) {
          $("source-filter").value = $("scene-search").value = $("player-status-filter").value = "";
          $("split-filter").value = $("review-state-filter").value = "";
        }
        state.dataset = d.id;
        state.page = 0;
        resetScene();
        renderDatasets();
        loadScenes();
      };
      return b;
    }),
  );
  renderPlayerDatasets();
  renderReviewFilters(items.find((d) => d.id === state.dataset), state.catalog.task === "ball_detection");
  courtReview?.dataset(items.find((d) => d.id === state.dataset));
  $("dataset-label").textContent =
    items.find((d) => d.id === state.dataset)?.label || "該当データセットなし";
}
function renderPlayerDatasets() {
  const items = (state.catalog.player_datasets || []).filter(
    (d) =>
      d.ball_dataset === state.dataset || !d.available,
  );
  $("player-settings").hidden = state.catalog.task !== "ball_detection";
  if (!items.some((d) => d.id === state.playerDataset && d.available))
    state.playerDataset = items.find((d) => d.available)?.id || "";
  $("player-dataset").replaceChildren(
    new Option("なし", ""),
    ...items.map((d) => {
      const option = new Option(
        `${d.available ? "" : "[利用不可] "}${d.label}`,
        d.id,
      );
      option.disabled = !d.available;
      option.title = d.error || d.label;
      return option;
    }),
  );
  $("player-dataset").value = state.playerDataset;
  const selected = items.find((d) => d.id === state.playerDataset);
  $("player-dataset-scope").textContent = selected?.available
    ? `元データ ${selected.clips} clips · 採用 ${selected.reviewed_clips} / raw ${selected.raw_clips}。ボール教師とは別の推定結果です。`
    : "";
  const failures = items.filter((d) => !d.available);
  $("player-dataset-errors").hidden = !failures.length;
  $("player-dataset-errors").textContent = failures
    .map((d) => `${d.label}: ${d.error}`)
    .join("\n");
  $("player-status-filter").hidden = !state.playerDataset;
  if (!state.playerDataset) $("player-status-filter").value = "";
}
function makeBuffer() {
  return new FrameBuffer({
    scene: state.scene.id,
    total: state.total,
    playerDataset: state.playerDataset,
    mode: $("player-mode").value,
    json: async (url, options) => {
      const data = await api(url, options);
      if (inspection && data.digest && data.digest !== state.review?.digest) {
        throw new Error("注釈の版が変わりました。カタログを更新してください。");
      }
      return data;
    },
  });
}
function reportPlayers(payload, people) {
  if (!payload) {
    $("player-status").textContent = "Playerデータセット未選択";
    return;
  }
  const kind =
    payload.mode === "reviewed"
      ? "採用後の姿勢"
      : payload.raw_kind === "boxes"
        ? "raw ID・人物枠のみ（関節点の記録なし）"
        : "選別前（全人物・raw ID）";
  $("player-status").textContent =
    `${payload.label} · ${kind} · ${payload.available ? `${people.length}人観測` : "この結果は未提供"}`;
}
async function changePlayerSource() {
  if (!state.scene) return;
  stop();
  if (state.buffer) {
    state.buffer.retire();
    state.retiredBuffers.push(state.buffer);
  }
  state.buffer = makeBuffer();
  viewer.people = [];
  viewer.draw();
  await showFrame(state.frame);
}
async function loadCatalog(refresh = false) {
  const token = ++state.catalogToken;
  // カタログ更新中は古い一覧応答を破棄し、選択中sceneを一度リセットする。
  state.listToken++;
  clearTimeout(searchTimer);
  resetScene();
  status("カタログを読み込み中...");
  try {
    $("empty").textContent = "データセットを読み込み中…";
    const firstLoad = !state.catalog;
    const catalog = await api(refresh && inspection ? "/api/catalog?refresh=true" : "/api/catalog");
    if (token !== state.catalogToken) return;
    if (catalog.browse && !inspection) {
      const { Inspection } = await import("./inspection.mjs");
      if (token !== state.catalogToken) return;
      inspection = new Inspection(state, seekTo, selectScene, api);
    }
    // Discard selections and requests made while this catalog was loading.
    state.listToken++;
    clearTimeout(searchTimer);
    resetScene();
    state.catalog = catalog;
    $("statistics-open").hidden = !catalog.statistics_ui;
    if (catalog.task === "court_detection" && !courtReview) {
      const { createCourtReview } = await import("/task-static/review.mjs");
      if (token !== state.catalogToken) return;
      courtReview = createCourtReview(viewer, () => {
        state.page = 0;
        resetScene();
        loadScenes();
      });
    }
    $("ball-size-control").hidden = catalog.task !== "ball_detection";
    viewer.configure({
      ballPoints: catalog.task === "ball_detection",
      ballDiameter: Number($("ball-size").value),
    });
    $("ball-state-legend").hidden = catalog.task !== "ball_detection";
    $("gt-legend-label").textContent = catalog.task === "ball_detection" ? "観測" : "保存KP / 派生target";
    $("gt-layer-label").textContent = catalog.task === "ball_detection" ? "保存ball注釈" : "保存KP + 派生target";
    document.title = catalog.title;
    $("title").textContent = catalog.title;
    $("mode").textContent =
      catalog.mode === "review" ? "Dataset Review" : "Inference";
    const review = catalog.mode === "review";
    for (const id of [
      "checkpoint-section",
      "inference-settings",
      "pred-toggle",
      "pred-legend",
    ])
      $(id).hidden = review;
    $("device-status").textContent = inspection ? "注釈は読み取り専用" : catalog.task === "court_detection" && review
      ? "保存データを確認"
      : catalog.cuda_available ? "CUDA available" : "CPU only";
    if (!catalog.checkpoints.some((c) => c.id === state.checkpoint && !c.error))
      state.checkpoint = "";
    renderCheckpoints();
    const params = new URLSearchParams(location.search);
    const initial = firstLoad && inspection && params.has("clip");
    if (initial) state.dataset = params.get("dataset");
    renderDatasets();
    showWarnings(catalog.warnings || []);
    if (initial) {
      if (!params.get("clip") || params.get("dataset") !== state.dataset || !/^\d+$/.test(params.get("frame")))
        throw new Error("リンクのデータセット、クリップ ID またはフレーム番号が無効です。");
      $("scene-search").value = params.get("clip");
    }
    await loadScenes(false, initial ? params : null);
    if (!inspection && token === state.catalogToken) status("カタログ更新完了");
  } catch (error) {
    if (token === state.catalogToken) {
      $("empty").textContent = error.message;
      status(error.message, true);
    }
  }
}
function renderSceneButton(item) {
  const b = document.createElement("button");
  b.className = `scene ${item.id === state.scene?.id ? "selected" : ""}`;
  b.dataset.scene = item.id;
  const name = document.createElement("span");
  name.textContent = item.label;
  if (inspection && item.review?.title) {
    const title = document.createElement("strong");
    title.textContent = item.review.title;
    b.append(title);
    const range = item.id.match(/__f(\d+)-(\d+)/);
    if (range) name.textContent = item.review.group_id + "　f" + Number(range[1]) + "–" + Number(range[2]);
  }
  const meta = document.createElement("small");
  meta.textContent = `${item.review ? `${sourceLabels[item.review.source] || item.review.source} · ` : ""}${item.frames} frame${item.frames === 1 ? "" : "s"}${item.player_status ? ` · ${item.player_status.label}` : ""}`;
  const filter = $("review-state-filter").value;
  if (inspection && item.review) meta.textContent = item.review.split + " · " + item.frames + " コマ" + (item.player_status ? " · 選手 " + item.player_status.label : "");
  if (inspection && filter && item.review?.counts) {
    const hits = document.createElement("em");
    hits.textContent = "該当 " + item.review.counts[filter] + " コマ";
    meta.append(hits);
  }
  b.append(name, meta);
  b.title = item.label;
  b.onclick = () => {
    if (!inspection || state.scene?.id !== item.id || $("status").classList.contains("error")) selectScene(item);
  };
  return b;
}
function updateClipButtons() {
  const at = state.visible.findIndex(item => item.id === state.scene?.id);
  $("prev-clip").disabled = at < 0 || (at === 0 && !state.page);
  $("next-clip").disabled = at < 0 || (state.page * 100 + at + 1 >= state.sceneTotal);
}
async function loadScenes(pickLast = false, link = null, resume = false) {
  clearTimeout(searchTimer);
  const token = ++state.listToken;
  const catalogToken = state.catalogToken;
  const dataset = state.dataset;
  const stale = () => token !== state.listToken || dataset !== state.dataset || catalogToken !== state.catalogToken;
  const scan = $("scan");
  scan.hidden = true;
  state.visible = [];
  updateClipButtons();
  $("scenes").replaceChildren();
  $("scene-count").textContent = dataset ? "…" : "0";
  $("page-prev").disabled = $("page-next").disabled = true;
  if (!dataset) {
    if (inspection) $("empty").textContent = "利用可能なデータセットがありません。";
    return;
  }
  if (!state.scene) {
    const info = state.catalog.datasets.find(d => d.id === dataset);
    $("empty").textContent = inspection
      ? info.label + "　" + info.count.toLocaleString() + " クリップの一覧を確認中…"
      : "クリップを読み込み中…";
  }
  const filters = {dataset, search: $("scene-search").value, offset: state.page * 100,
    limit: 100, checkpoint: state.checkpoint || null, player_dataset: state.playerDataset || null,
    player_status: $("player-status-filter").value || null, source: $("source-filter").value || null,
    split: $("split-filter").value || null, review_state: $("review-state-filter").value || null,
    sample_state: $("court-sample-filter")?.value || null, browse: inspection ? true : null};
  try {
    let digest = null;
    do {
      const result = await api("/api/scenes?" + query(filters));
      if (stale()) return;
      if (digest && result.digest !== digest) throw new Error("データセットの版が変わりました。カタログを更新してください。");
      digest = result.digest;
      const {progress} = result;
      const pending = progress && progress.completed < progress.total;
      scan.hidden = !pending;
      if (pending) {
        const bar = scan.querySelector("progress");
        bar.max = progress.total;
        bar.value = progress.completed;
        scan.querySelector("span").textContent = `確認中　${progress.completed.toLocaleString()} / ${progress.total.toLocaleString()}`;
        if (!state.scene) $("empty").textContent = "該当するクリップを検索中…";
      }
      state.sceneTotal = result.total;
      $("scene-count").textContent = result.total.toLocaleString() + (pending ? " 件以上" : "");
      $("page-label").textContent = `${state.page + 1} / ${Math.max(1, Math.ceil(result.total / 100))}`;
      $("page-prev").disabled = state.page === 0;
      $("page-next").disabled = (state.page + 1) * 100 >= result.total;
      // The server only extends the inspected prefix. Keep focus and scroll position.
      const added = result.items.slice(state.visible.length);
      state.visible = result.items;
      if (digest) for (const item of result.items) item.digest = digest;
      $("scenes").append(...added.map(renderSceneButton));
      updateClipButtons();
      if (link) {
        const requested = result.items.find(item => item.id === dataset + "::" + link.get("clip"));
        const frame = Number(link.get("frame"));
        if (!requested || frame >= requested.frames)
          throw new Error("リンク先のクリップまたはフレームが見つかりません。");
        if (link.has("digest") && link.get("digest") !== digest)
          throw new Error("リンクのデータセットと現在の版が異なります。");
        await selectScene(requested, frame);
        return;
      }
      if (!state.scene && result.items.length && (!pickLast || !pending || result.items.length === 100)) {
        await selectScene(pickLast ? result.items.at(-1) : result.items[0], null, resume);
        if (stale()) return;
      }
      if (!pending) {
        if (!state.scene && !result.items.length) {
          $("empty").textContent = "条件に合うクリップがありません";
          status("条件に合うクリップがありません");
        }
        return;
      }
    } while (!stale());
  } catch (error) {
    if (!stale()) {
      scan.hidden = true;
      status(error.message, true);
      if (!state.scene) $("empty").textContent = error.message;
    }
  }
}
async function selectScene(item, startFrame = null, resume = false) {
  resetScene();
  state.resumeClip = resume;
  state.scene = item;
  updateClipButtons();
  $("empty").textContent = "映像と注釈を読み込み中…";
  state.total = item.frames;
  state.frame = 0;
  state.buffer = makeBuffer();
  $("scene-title").textContent = item.label;
  renderSceneReview(item);
  if (inspection) $("scene-title").title = item.label;
  courtReview?.dataset(state.catalog.datasets.find((d) => d.id === state.dataset));
  $("start").value = "0";
  $("start").max = String(Math.max(0, item.frames - 1));
  $("seek").max = String(Math.max(0, item.frames - 1));
  configureWindow();
  for (const b of $("scenes").children)
    b.classList.toggle("selected", b.dataset.scene === item.id);
  updateRun();
  const selection = state.sceneToken;
  if (state.catalog.task === "ball_detection" && (inspection || item.review || state.catalog.datasets.find((d) => d.id === state.dataset)?.overview)) {
    try {
      const review = await api(`/api/review?${query({ scene: item.id })}`);
      if (selection !== state.sceneToken) return;
      if (inspection && (review.counts.frames !== item.frames || (item.digest && item.digest !== review.digest))) {
        throw new Error("クリップの版が変わりました。カタログを更新してください。");
      }
      state.review = review;
      renderSceneReview({ ...item, review });
      renderJumpOptions(review);
      if (inspection) {
        inspection.bind(item, review);
        $("scene-title").textContent = review.title || item.label;
      }
    } catch (error) {
      if (selection !== state.sceneToken) return;
      status(error.message, true);
      $("empty").textContent = error.message;
      return;
    }
  }
  const first = startFrame ?? state.review?.positions[$("review-state-filter").value]?.[0] ?? 0;
  const timeline = !inspection || $("timeline-detail").open ? loadPlayIntervals() : null;
  const shown = await showFrame(first, true);
  if (selection !== state.sceneToken) return;
  if (shown && state.resumeClip && !state.playing) startPlayback();
  state.resumeClip = false;
  await timeline;
}
async function loadPlayIntervals() {
  if (!state.catalog.play_intervals_available) return;
  const selection = state.sceneToken;
  const scene = state.scene.id;
  playTimeline.message("プレイ区間の候補を計算中...");
  try {
    const result = await api(`/api/play-intervals?${query({ scene })}`);
    if (selection !== state.sceneToken || scene !== state.scene?.id) return;
    if (result.scene !== scene || result.frames !== state.total)
      throw new Error("区間候補と選択clipのフレーム列が一致しません。");
    playTimeline.render(result);
    playTimeline.setFrame(state.displayedFrame);
  } catch (error) {
    if (selection === state.sceneToken)
      playTimeline.message(`区間候補を表示できません: ${error.message}`);
  }
}
function configureWindow() {
  const cp = checkpoint();
  if (!cp || !state.scene) return;
  const dataset = state.catalog.datasets.find((d) => d.id === state.dataset);
  const staticFrame = dataset?.mode === "static";
  const min = staticFrame ? cp.settings.count : (cp.window?.min ?? 1);
  const max = staticFrame
    ? cp.settings.count
    : Math.min(cp.window?.max ?? cp.settings.count, state.total);
  $("count").min = String(min);
  $("count").max = String(Math.min(64, max));
  $("count").value = String(
    Math.max(min, Math.min(max, Number($("count").value))),
  );
}
function renderLayers(gt, pred) {
  const previous = $("raster").value;
  const rasters = [...(gt?.rasters || []), ...(pred?.rasters || [])];
  const names = [...new Set(rasters.map((r) => r.name))];
  const signature = JSON.stringify(
    rasters.map((r) => [r.name, r.legend || []]),
  );
  if ($("raster").dataset.signature === signature) return;
  $("raster").dataset.signature = signature;
  $("raster").replaceChildren(
    new Option("なし", ""),
    ...names.map((name) => new Option(name, name)),
  );
  $("raster").value = names.includes(previous) ? previous : "";
  viewer.configure({ raster: $("raster").value });
  renderRasterLegend(rasters);
}
function renderRasterLegend(rasters) {
  const r = rasters.find((r) => r.name === $("raster").value);
  $("raster-legend").replaceChildren(
    ...(r?.legend || []).map((entry) => {
      const span = document.createElement("span");
      const color = document.createElement("i");
      color.style.background = entry.color;
      span.append(color, document.createTextNode(entry.label));
      return span;
    }),
  );
}
async function showFrame(frame, reset = false) {
  if (!state.scene || !state.buffer || (inspection && !state.review)) return false;
  frame = Math.max(0, Math.min(state.total - 1, frame));
  const token = ++state.frameToken;
  viewer.token++;
  const selection = state.sceneToken;
  const buffer = state.buffer;
  if (!state.scrub && !buffer.ready(frame))
    $("buffer-status").textContent = "読み込み待ち（全フレーム表示）";
  try {
    const { image, item, preview, players, people } = await buffer.get(frame, { seek: !state.playing });
    if (selection !== state.sceneToken || token !== state.frameToken)
      return false;
    const pred = state.prediction.get(frame)?.pred;
    const applied = await viewer.setFrame(image, item.gt, pred, reset, people);
    if (
      !applied ||
      selection !== state.sceneToken ||
      token !== state.frameToken
    )
      return false;
    state.frame = frame;
    buffer.pin(frame, { playing: state.playing });
    for (const retired of state.retiredBuffers) retired.dispose();
    state.retiredBuffers = [];
    if (!state.scrub) $("seek").value = String(frame);
    $("frame-position").textContent = inspection ? "/ " + (state.total - 1) : `${frame + 1} / ${state.total}`;
    $("empty").hidden = true;
    $("frame-name").textContent = inspection ? "f " + frame + "　" + item.review.time_seconds.toFixed(2) + " 秒" : item.name;
    $("frame-name").title = item.name;
    if (inspection && state.review) {
      $("frame-link").hidden = false;
      $("frame-link").href = "/?" + query({dataset: state.dataset,
        clip:state.scene.id.slice(state.dataset.length + 2), frame, digest:state.review.digest});
    }
    state.displayedFrame = frame;
    playTimeline.setFrame(frame);
    $("resolution").textContent = `${preview.width} × ${preview.height}`;
    if (!state.scrub) $("buffer-status").textContent = "";
    renderLayers(item.gt, pred);
    reportPlayers(players, people);
    renderFrameReview(item);
    if (inspection && state.review) inspection.present(item);
    courtReview?.frame(item, state.scene.id);
    updateJumpButtons(state.review, frame);
    showWarnings([
      ...(item.warnings || preview.warnings || []),
      ...(state.resultWarnings || []),
    ]);
    const annotationLabel = item.review ? "保存ball注釈" : "保存Court KP / 派生target";
    status(
      pred
        ? `${annotationLabel} + Prediction`
        : state.prediction.size
          ? `${annotationLabel} / このフレームは推論範囲外`
          : item.review
            ? `${annotationLabel} · ${item.supervised ? "採点対象" : "採点対象外"}`
            : annotationLabel,
    );
    // Committed frame identity is also used by browser regression/performance tests.
    $("view").dataset.frame = String(frame);
    $("view").dataset.scene = state.scene.id;
    $("view").dataset.people = String(people.length);
    $("view").dataset.playerMode = players?.mode || "none";
    $("view").dataset.supervision = item.review?.supervision || "none";
    $("view").dispatchEvent(
      new CustomEvent("frame-presented", {
        detail: { scene: state.scene.id, frame, at: performance.now() },
      }),
    );
    return true;
  } catch (error) {
    if (token === state.frameToken) {
      status(error.message, true);
      if (!$("empty").hidden) $("empty").textContent = error.message;
      stop();
      $("seek").value = String(state.frame);
      inspection?.strip();
    }
    return false;
  }
}
async function playTick(now) {
  if (!state.playing) return;
  state.timer = requestAnimationFrame(playTick);
  if (now - state.lastFpsUpdate >= 250) {
    const since = Math.max(state.playStarted, now - 2000);
    state.paintTimes = state.paintTimes.filter((time) => time >= since);
    $("actual-fps").textContent =
      `実測 ${((state.paintTimes.length * 1000) / (now - since)).toFixed(1)} fps`;
    state.lastFpsUpdate = now;
  }
  const token = state.playToken;
  if (state.busyToken === token || !state.clock.due(now)) return;
  state.busyToken = token;
  try {
    if (state.replay && state.frame >= state.replay.end) {
      const target = state.replay.target;
      stop();
      await showFrame(target);
      return;
    }
    const applied = await showFrame((state.frame + 1) % state.total);
    if (!applied || !state.playing || token !== state.playToken) return;
    const painted = performance.now();
    state.clock.commit(painted);
    state.paintTimes.push(painted);
  } finally {
    if (state.busyToken === token) state.busyToken = null;
  }
}
function renderMetrics(metrics) {
  $("metrics").title = typeof metrics?.note === "string" ? metrics.note : "";
  $("metrics").replaceChildren(
    ...Object.entries(metrics || {})
      .filter(([name]) => name !== "note")
      .map(([name, value]) => {
        const row = document.createElement("div");
        const dt = document.createElement("dt");
        dt.textContent = name;
        const dd = document.createElement("dd");
        dd.textContent =
          name === "window" && value && typeof value === "object"
            ? `${value.start}..${value.end} / ${value.count} frames${value.repeat > 1 ? ` (repeat ${value.repeat})` : ""}`
            : value === null
              ? "N/A"
              : typeof value === "number"
                ? Number(value.toFixed(5)).toString()
                : typeof value === "object"
                  ? JSON.stringify(value)
                  : String(value);
        row.append(dt, dd);
        return row;
      }),
  );
}
async function infer() {
  if (state.running || !state.scene || !checkpoint()) return;
  const request = {
    checkpoint: state.checkpoint,
    scene: state.scene.id,
    start: Number($("start").value),
    count: Number($("count").value),
    threshold: Number($("threshold").value),
    device: $("device").value,
  };
  const selection = state.sceneToken;
  const selectedCheckpoint = state.checkpoint;
  state.running = true;
  updateRun();
  $("run-status").textContent =
    request.device === "cuda" ? "GPUキュー待機 / 実行中" : "CPU実行中";
  try {
    const result = await api("/api/infer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    if (
      selection !== state.sceneToken ||
      selectedCheckpoint !== state.checkpoint
    ) {
      $("run-status").textContent = "推論完了（選択変更済み）";
      return;
    }
    state.prediction = new Map(result.items.map((i) => [i.index, i]));
    state.resultWarnings = result.warnings || [];
    renderMetrics(result.metrics);
    $("run-status").textContent = `完了 / ${result.items.length} frames`;
    stop();
    await showFrame(result.start);
  } catch (error) {
    $("run-status").textContent = error.message;
    if (selection === state.sceneToken) status(error.message, true);
  } finally {
    state.running = false;
    updateRun();
  }
}
$("checkpoint-search").oninput = renderCheckpoints;
$("checkpoint").onchange = () => {
  state.checkpoint = $("checkpoint").value;
  const cp = checkpoint();
  $("checkpoint-meta").textContent = cp ? `${cp.model} · ${cp.path}` : "";
  if (cp) {
    $("count").value = String(cp.settings.count);
    $("threshold").value = String(cp.settings.threshold);
    $("threshold-value").textContent = Number(cp.settings.threshold).toFixed(2);
  }
  resetScene();
  state.resultWarnings = [];
  state.page = 0;
  renderDatasets();
  loadScenes();
};
let searchTimer;
$("scene-search").oninput = () => {
  clearTimeout(searchTimer);
  state.listToken++;
  if (inspection) {
    resetScene();
    $("scenes").replaceChildren();
    $("empty").textContent = "クリップを検索中…";
  }
  searchTimer = setTimeout(() => {
    state.page = 0;
    loadScenes();
  }, 200);
};
$("page-prev").onclick = () => {
  state.page--;
  if (inspection) resetScene();
  loadScenes();
};
$("page-next").onclick = () => {
  state.page++;
  if (inspection) resetScene();
  loadScenes();
};
// loadCatalog が冒頭で scene をリセットするため、ここでは再読込だけを行う。
$("refresh").onclick = () => loadCatalog(true);
$("timeline-detail").ontoggle = () => {
  if ($("timeline-detail").open && state.review && !playTimeline.data) loadPlayIntervals();
};
$("scan").querySelector("button").onclick = () => {
  state.listToken++;
  $("scan").hidden = true;
  if (!state.scene) $("empty").textContent = "検索を停止しました";
  status("検索を停止しました。確認済みの結果だけを表示しています。");
};
$("reset-search").onclick = () => {
  for (const id of ["scene-search", "source-filter", "split-filter", "review-state-filter", "player-status-filter"]) $(id).value = "";
  state.page = 0;
  resetScene();
  loadScenes();
};
for (const [id, step] of [["prev-clip",-1], ["next-clip",1]]) {
  $(id).onclick = () => {
    const index = state.visible.findIndex(item => item.id === state.scene?.id);
    if (index < 0) return;
    const item = state.visible[index + step];
    const resume = shouldResume();
    if (item) {
      selectScene(item, null, resume);
      $("scenes").children[index + step].scrollIntoView({block:"nearest"});
    } else {
      state.page += step;
      resetScene();
      loadScenes(step < 0, null, resume);
    }
  };
}
$("statistics-open").onclick = async () => {
  try {
    if (!statisticsPanel) {
      const { StatisticsPanel } = await import(state.catalog.statistics_ui);
      statisticsPanel = new StatisticsPanel($("statistics-dialog"), async (clip, frame) => {
        if (clip.dataset !== state.dataset) {
          state.dataset = clip.dataset;
          state.page = 0;
          resetScene();
          renderDatasets();
        }
        await selectScene({id: `${clip.dataset}::${clip.clip_id}`, label: clip.clip_id, frames: clip.frame_count});
        stop();
        await showFrame(frame);
      });
    }
    await statisticsPanel.open(state.dataset);
  } catch (error) { status(error.message, true); }
};
$("infer").onclick = infer;
$("first").onclick = () => seekTo(0);
$("previous").onclick = () => {
  stop();
  showFrame(state.frame - 1);
};
$("next").onclick = () => {
  stop();
  showFrame(state.frame + 1);
};
// One preview at a time while dragging. Never let a late preview move the
// slider back or resume an old clip. A release bypasses the preview throttle.
function previewSeek(scrub) {
  const frame = scrub.frame;
  if (scrub.requested !== frame) {
    scrub.requested = frame;
    scrub.paint = showFrame(frame);
  }
  return scrub.paint;
}
function schedulePreview(scrub) {
  scrub.previewTimer = setTimeout(async () => {
    if (state.scrub !== scrub || scrub.finishing) return;
    await previewSeek(scrub);
    scrub.previewTimer = null;
    if (state.scrub === scrub && !scrub.finishing && scrub.frame !== scrub.requested)
      schedulePreview(scrub);
  }, 75);
}
function shouldResume() {
  return state.scrub?.resume ?? (state.resumeClip || (state.playing && !state.replay));
}
function moveSeek(frame) {
  if (!state.scene || !state.buffer || (inspection && !state.review)) return;
  frame = Math.max(0, Math.min(state.total - 1, frame));
  if (!state.scrub || state.scrub.finishing) {
    const resume = shouldResume();
    stop();
    state.scrub = { resume };
    // Discard the old playback queue before the first preview timer fires.
    state.buffer.focusOn(frame);
    $("play").innerHTML = icon(resume ? "pause" : "play");
    if (inspection) $("mark-panel").inert = true;
  }
  const scrub = state.scrub;
  scrub.frame = frame;
  $("seek").value = String(scrub.frame);
  $("buffer-status").textContent = "移動先 f" + scrub.frame;
  if (!scrub.previewTimer) schedulePreview(scrub);
  clearTimeout(scrub.finishTimer);
  // Keyboard and programmatic input may arrive without a change event.
  if (!dragging) scrub.finishTimer = setTimeout(finishSeek, 110);
}
async function finishSeek() {
  const scrub = state.scrub;
  if (!scrub || scrub.finishing) return;
  scrub.finishing = true;
  clearTimeout(scrub.finishTimer);
  clearTimeout(scrub.previewTimer);
  const applied = await previewSeek(scrub);
  if (!applied || state.scrub !== scrub) return;
  state.scrub = null;
  $("buffer-status").textContent = "";
  if (scrub.resume) startPlayback();
  else if (inspection) {
    $("mark-panel").inert = false;
    inspection.strip();
  }
}
function seekTo(frame) {
  moveSeek(frame);
  return finishSeek();
}
let dragging = false;
$("seek").onpointerdown = () => { dragging = true; };
for (const event of ["pointerup", "pointercancel"]) {
  window.addEventListener(event, () => {
    if (dragging) {
      dragging = false;
      finishSeek();
    }
  });
}
$("seek").oninput = () => moveSeek(Number($("seek").value));
$("seek").onchange = finishSeek;
$("seek").onkeydown = event => {
  if (event.key === " ") {
    event.preventDefault();
    if (!event.repeat) $("play").click();
  }
};
$("replay").onclick = async () => {
  if (!state.review || state.total < 2) return;
  const previous = state.replay;
  stop();
  if (previous) {
    await showFrame(previous.target);
    return;
  }
  const target = state.frame;
  const token = state.playToken;
  if (await showFrame(Math.max(0,target - 8)) && token === state.playToken) {
    state.replay = {target, end:Math.min(target + 8, state.total - 1)};
    $("replay").textContent = "元に戻る";
    $("play").click();
  }
};
$("play").onclick = () => {
  if (state.scrub) {
    state.scrub.resume = !state.scrub.resume;
    $("play").innerHTML = icon(state.scrub.resume ? "pause" : "play");
    finishSeek();
    return;
  }
  if (state.playing) {
    stop();
    inspection?.strip();
    return;
  }
  startPlayback();
};
function startPlayback() {
  if (document.hidden || state.total < 2 || (inspection && !inspection.ready)) return;
  state.playing = true;
  if (inspection) $("mark-panel").inert = true;
  $("play").innerHTML = icon("pause");
  state.paintTimes = [];
  state.playStarted = state.lastFpsUpdate = performance.now();
  state.clock = new SequentialClock(Number($("fps").value), performance.now());
  state.buffer.prefetch(state.frame);
  state.timer = requestAnimationFrame(playTick);
}
$("ball-size").onchange = () => {
  viewer.configure({ ballDiameter: Number($("ball-size").value) });
};
$("zoom-in").onclick = () => viewer.zoom(1.25);
$("zoom-out").onclick = () => viewer.zoom(0.8);
$("fit").onclick = () => viewer.fit();
$("download").onclick = () => {
  if (state.scene) viewer.download(`${state.scene.label}_${state.frame}`);
};
for (const [id, key] of [
  ["show-gt", "gt"],
  ["show-pred", "pred"],
  ["show-labels", "labels"],
  ["show-players", "players"],
  ["show-pose", "pose"],
  ["show-boxes", "boxes"],
  ["show-identities", "identities"],
  ["show-trails", "trails"],
])
  $(id).onchange = () => viewer.configure({ [key]: $(id).checked });
$("raster").onchange = () => {
  viewer.configure({ raster: $("raster").value });
  renderRasterLegend([
    ...(viewer.gt?.rasters || []),
    ...(viewer.pred?.rasters || []),
  ]);
};
$("opacity").oninput = () =>
  viewer.configure({ opacity: Number($("opacity").value) });
$("threshold").oninput = () =>
  ($("threshold-value").textContent = Number($("threshold").value).toFixed(2));
$("player-mode").onchange = changePlayerSource;
$("player-dataset").onchange = () => {
  state.playerDataset = $("player-dataset").value;
  $("player-status-filter").value = "";
  $("player-status-filter").hidden = !state.playerDataset;
  state.page = 0;
  changePlayerSource();
  loadScenes();
};
$("player-status-filter").onchange = () => {
  state.page = 0;
  resetScene();
  loadScenes();
};
for (const id of ["source-filter", "split-filter", "review-state-filter"])
  $(id).onchange = () => {
    state.page = 0;
    resetScene();
    loadScenes();
  };
$("review-jump-state").onchange = () => updateJumpButtons(state.review, state.frame);
for (const [id, direction] of [["review-jump-prev", -1], ["review-jump-next", 1]])
  $(id).onclick = () => {
    const target = jumpTarget(state.review?.positions[$("review-jump-state").value] || [], state.frame, direction);
    if (target !== null) { stop(); showFrame(target); }
  };
for (const id of ["marks-open", "gallery-open", "statistics-open", "dataset-overview-open"])
  $(id).addEventListener("click", () => {
    if (inspection && (state.playing || state.scrub)) { stop(); inspection.strip(); }
  });
let overviewToken = 0;
$("dataset-overview-open").onclick = async () => {
  if (courtReview) {
    courtReview.overview(state.catalog);
    $("dataset-overview").showModal();
    return;
  }
  const selected = state.catalog.datasets.find(d => d.id === state.dataset);
  const dialog = $("dataset-overview");
  dialog.showModal();
  if (inspection) {
    const token = ++overviewToken;
    const content = $("dataset-overview-content");
    const bar = document.createElement("progress");
    const label = document.createElement("p");
    content.replaceChildren(label, bar);
    label.textContent = selected.label + " の注釈を集計中…";
    try {
      let digest = null;
      while (dialog.open && token === overviewToken) {
        const result = await api("/api/review-overview?" + query({dataset:selected.id}));
        if (!dialog.open || token !== overviewToken) return;
        if (digest && result.digest !== digest) throw new Error("集計中にデータの版が変わりました。再度開いてください。");
        digest = result.digest;
        if (result.overview) {
          selected.overview = result.overview;
          break;
        }
        bar.max = result.total;
        bar.value = result.completed;
        label.textContent = `${selected.label}　${result.completed} / ${result.total} クリップを集計済み。閉じると中断し、再度開くと続きから集計します。`;
      }
    } catch (error) {
      if (token === overviewToken) content.textContent = error.message;
      return;
    }
  }
  renderDatasetOverview(
    selected,
    (state.catalog.player_datasets || []).filter((d) => d.ball_dataset === state.dataset || !d.available),
  );
};
$("dataset-overview-close").onclick = () => $("dataset-overview").close();
$("fps").onchange = () => {
  if (state.playing)
    state.clock = new SequentialClock(
      Number($("fps").value),
      performance.now(),
    );
};
window.addEventListener("pagehide", resetScene);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    dragging = false;
    stop();
    $("seek").value = String(state.frame);
  }
  else inspection?.strip();
});
loadCatalog();
