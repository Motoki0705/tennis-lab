import { promises as fs } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { stringify } from "yaml";

export const readingFixtureRoot = fileURLToPath(new URL("../.reading-e2e/", import.meta.url));
export const readingIds = {
  newest: "paper-2024-fixed-camera-tracking",
  older: "paper-2026-trajectory-interpolation",
  unknownDate: "paper-2023-evaluation-protocol",
  unverified: "paper-2025-moving-camera-tracking",
  rawNote: `note-${"f".repeat(32)}`,
  editedNote: `note-${"a".repeat(32)}`,
  aiNote: `note-${"1".repeat(32)}`,
  node: "run-reading-library-fixture",
  visibleNode: "run-reading-scope-fixture",
};
export const readingTitles = {
  newest: "固定カメラでのボール追跡",
  older: "欠測を含む軌道補間の評価",
  unknownDate: "追跡精度の計測設計",
  unverified: "移動カメラでの追跡比較",
  node: "固定カメラの追跡精度を計測",
  visibleNode: "表示範囲内のボール検出実験",
};

function saveDocument(file: string, data: Record<string, unknown>, body = "") {
  return fs.writeFile(
    path.join(readingFixtureRoot, file),
    `---\n${stringify(data, { defaultStringType: "QUOTE_DOUBLE" })}---\n${body}\n`,
  );
}

function saveReadingDocument(type: string, id: string, data: Record<string, unknown>, body?: string) {
  return saveDocument(`reading_library/${type}s/${id}.md`, { id, type, schema_version: 1, ...data }, body);
}

export function saveRawNote() {
  return saveReadingDocument("note", readingIds.rawNote, {
    author: "user",
    edited_by_ai: false,
    recorded_at: "2026-12-03T09:20:00Z",
    papers: [readingIds.newest],
  }, "カメラを固定すると、**速い打球**でもボールの位置を追いやすそう。");
}

export const rawNotePath = path.join(readingFixtureRoot, "reading_library/notes", `${readingIds.rawNote}.md`);

export async function prepareReadingFixture({ allUnverified = false } = {}) {
  await fs.rm(readingFixtureRoot, { recursive: true, force: true });
  await Promise.all(["papers", "notes", "relations"].map((collection) =>
    fs.mkdir(path.join(readingFixtureRoot, "reading_library", collection), { recursive: true }),
  ));
  await Promise.all(["ball_detection", "plcs"].map((task) =>
    fs.mkdir(path.join(readingFixtureRoot, "nodes", task), { recursive: true }),
  ));
  await fs.writeFile(path.join(readingFixtureRoot, "summary.md"), "# Papers UI fixture\n");
  const read = (date?: string) => ({ status: "read", author: "user", ...(date ? { date } : {}) });
  const unverified = { status: "unverified", author: "ai" };
  const cards = [
    {
      id: readingIds.newest, title: readingTitles.newest, year: 2024,
      reading: [read("2026-11-10"), read("2026-12-03"), read()],
      summaries: ["固定カメラ映像を使い、ボールの位置をフレームごとに推定した。"],
      adoptions: { ball_detection: [{ author: "ai", reason: "固定カメラの評価条件を比較するため。" }] },
    },
    {
      id: readingIds.older, title: readingTitles.older, year: 2026,
      reading: [read("2026-11-22")],
      summaries: ["短い遮蔽区間のボール軌道を推定した。"],
      adoptions: { event_vlm: [{ author: "user", reason: "欠測区間の評価指標を参照するため。" }] },
    },
    {
      id: readingIds.unknownDate, title: readingTitles.unknownDate, year: 2023,
      reading: [read()],
      summaries: ["追跡の失敗を区分して集計する手順を示した。"],
    },
    {
      id: readingIds.unverified, title: readingTitles.unverified, year: 2025,
      reading: [unverified],
      summaries: ["カメラが移動するときの追跡精度を計測した。"],
      adoptions: { ball_detection: [{ author: "ai", reason: "固定カメラでの精度との比較候補。" }] },
    },
  ];
  await Promise.all(cards.map(({ id, ...card }) => saveReadingDocument("paper", id, {
    ...card,
    reading: allUnverified ? [unverified] : card.reading,
    authors: ["Fixture Author"],
    source: `https://example.org/${id}`,
    external_ids: { doi: `10.5555/${id}` },
    author: "ai",
    registrations: [{ source: "user_request" }],
  })));
  await Promise.all([
    saveReadingDocument("note", readingIds.aiNote, {
      author: "ai",
      edited_by_ai: false,
      recorded_at: "2026-12-05T08:00:00Z",
      papers: [readingIds.newest, readingIds.older],
    }, "カメラ位置をそろえて比較し、欠測の長さごとに結果を集計する。"),
    saveReadingDocument("note", readingIds.editedNote, {
      author: "user",
      edited_by_ai: true,
      recorded_at: "2026-12-03T12:10:00Z",
      papers: [readingIds.newest],
    }, "打球の速さごとに誤差を比べ、ネット付近の遮蔽は別に確認したい。"),
    saveDocument(`nodes/plcs/000001-${readingIds.node}.md`, {
      id: readingIds.node,
      type: "run",
      task: "plcs",
      sequence: 1,
      title: readingTitles.node,
      recorded_at: "2026-12-04",
      papers: [readingIds.older],
    }, "固定カメラからの検出結果。"),
    saveDocument(`nodes/ball_detection/000001-${readingIds.visibleNode}.md`, {
      id: readingIds.visibleNode,
      type: "run",
      task: "ball_detection",
      sequence: 1,
      title: readingTitles.visibleNode,
      recorded_at: "2026-12-04",
    }),
  ]);

  function paperTarget(id: string) { return { type: "paper", id }; }
  const fromPaper = paperTarget(readingIds.newest);
  const relations = [
    {
      from: fromPaper, to: paperTarget(readingIds.older), kind: "comparison", author: "ai",
      evidence: "検出が欠けた区間の評価方法を比較する。",
    },
    {
      from: { type: "note", id: readingIds.editedNote }, to: { type: "node", id: readingIds.node },
      kind: "evaluated_in", author: "user", evidence: "相談した条件で実験を記録した。",
    },
    {
      from: fromPaper, to: { type: "code", id: "src/lib/nodes.ts" },
      kind: "implemented_in", author: "ai", evidence: "実験の読み込みに使うコード。",
    },
    {
      from: fromPaper, to: { type: "issue", id: 2520 },
      kind: "discussed_in", author: "ai", evidence: "関連する議論を参照する。",
    },
    {
      from: fromPaper, to: { type: "pr", id: 4417 },
      kind: "implemented_in", author: "ai", evidence: "実装の記録を参照する。",
    },
  ];
  await Promise.all(relations.map((relation, index) =>
    saveReadingDocument("relation", `relation-${String(index + 1).padStart(32, "0")}`, {
      ...relation, status: "confirmed",
    }),
  ));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await prepareReadingFixture();
