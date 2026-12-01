/**
 * Display grouping for the most frequent node tags.
 *
 * This is an explicit, hand-checked table: a tag is listed only when its use
 * across tasks has one clear meaning. Everything else stays in "その他". The
 * table never rewrites, merges or aliases tags — `meiji_4cam` and `meiji-4cam`
 * stay separate chips, and `dino` (model) is unrelated to `no-dino` (other).
 * Node frontmatter is the source of truth; this only decides where a raw tag
 * is shown in the filter UI. The one explicit exception is
 * `TASK_TAG_ALIASES`, which points a few hyphenated task-name tags at their
 * task condition without changing how the raw tag is selected or matched.
 */
export type TagGroupId =
  "model" | "data" | "training" | "evaluation" | "runtime" | "outcome";

export interface TagGroup {
  id: TagGroupId;
  label: string;
  description: string;
  tags: readonly string[];
}

export const TAG_GROUPS: readonly TagGroup[] = [
  {
    id: "model",
    label: "モデル・構造",
    description: "アーキテクチャ・backbone・head・容量",
    tags: [
      "split-trunk",
      "shared-trunk",
      "trunk-allocation",
      "capacity",
      "capacity-frontier",
      "asymmetric",
      "coordinate-refiner",
      "shared-blcs",
      "mhc",
      "gan",
      "reid",
      "rope",
      "dino",
      "dinov3",
      "dinov3_rope",
      "tracknet",
      "gvhmr",
      "vitpose",
      "convnext-v2",
      "htd-refine",
      "frozen-backbone",
      "shared-downstream",
      "lora",
      "camera-view-v2",
      "axial",
      "hybrid-cswa",
    ],
  },
  {
    id: "data",
    label: "データ・入力",
    description: "データセット・撮影条件・入力の種類",
    tags: [
      "meiji",
      "meiji_4cam",
      "meiji-4cam",
      "real-rgb",
      "real_clip",
      "real-clip",
      "real-video-v1",
      "broadcast",
      "synthetic-data",
      "synthetic-only",
      "synthetic",
      "sim-to-real",
      "data-rich",
      "chunked",
      "multiview",
      "monocular",
      "smpl_motion",
      "court-kp-14",
      "scene-pairs",
      "scene-diversity",
      "viewpoint-diversity",
      "clay",
    ],
  },
  {
    id: "training",
    label: "学習条件",
    description: "seed・損失・batch・更新数などの学習設定",
    tags: [
      "seed42",
      "seed-731",
      "single-seed",
      "loss-tuning",
      "loss-ablation",
      "progressive-loss-ablation",
      "position-weight",
      "aux-off",
      "effective-batch-32",
      "fixed-budget",
      "u4000",
      "finetune",
    ],
  },
  {
    id: "evaluation",
    label: "評価・診断",
    description: "検証・比較・アブレーション・品質確認",
    tags: [
      "validation",
      "validation-only",
      "evaluation",
      "common-evaluation",
      "qualification",
      "ablation",
      "baseline",
      "paired-comparison",
      "diagnostic",
      "diagnosis",
      "integrity",
      "quality",
      "quality-audit",
      "smoke",
      "gpu-smoke",
      "visualization",
      "visual-review",
    ],
  },
  {
    id: "runtime",
    label: "実行環境・性能",
    description: "CPU/GPU・Colab・計算精度・速度計測",
    tags: [
      "cpu",
      "gpu",
      "cuda",
      "colab",
      "colab-l4",
      "nvjpeg",
      "tensorrt",
      "bf16",
      "fp16",
      "torch-compile",
      "throughput",
      "input-performance",
      "cpu-diagnosis",
      "cuda-diagnostic",
    ],
  },
  {
    id: "outcome",
    label: "結果・判断",
    description: "失敗・中断・不採用・否定的な結果",
    tags: [
      "negative-result",
      "negative_result",
      "failed",
      "failed_hypothesis",
      "interrupted",
      "not-adopted",
    ],
  },
];

/**
 * Tags that spell a task name with hyphens. Each entry is listed by hand after
 * checking the library; nothing is normalised by rule. Such a tag is shown with
 * the task-name tags and offers the task condition, while the raw tag stays
 * selectable and `?tag=` stays an exact match.
 */
export const TASK_TAG_ALIASES: readonly (readonly [
  tag: string,
  task: string,
])[] = [
  ["ball-detection", "ball_detection"],
  ["court-detection", "court_detection"],
  ["player-detection", "player_detection"],
];

/** Task directory names, as enforced when nodes are loaded. */
const TASK_NAME_PATTERN = /^[a-z][a-z0-9_]*$/;

/**
 * Issue references written as tags (`issue1044`, `issue-983`, `i2520`). The
 * number is exposed so the UI can point to the Issue condition; the raw tag
 * keeps its own meaning and stays selectable.
 */
export const ISSUE_TAG_PATTERN = /^(?:issue[-_]?|i)(\d+)$/i;

export type TagKind =
  | { kind: "group"; group: TagGroupId }
  /** The tag spells a task name exactly; the task condition is the primary route. */
  | { kind: "task"; task: string }
  /** The tag encodes an Issue number; the Issue condition is the primary route. */
  | { kind: "issue"; issue: string }
  | { kind: "other" };

/** Index the table, rejecting entries that would make a tag's group ambiguous. */
export function buildTagGroupIndex(
  groups: readonly TagGroup[],
): ReadonlyMap<string, TagGroupId> {
  const index = new Map<string, TagGroupId>();
  for (const group of groups)
    for (const tag of group.tags) {
      if (index.has(tag))
        throw new Error(
          `tag "${tag}" is listed in both ${index.get(tag)} and ${group.id}`,
        );
      if (ISSUE_TAG_PATTERN.test(tag))
        throw new Error(`tag "${tag}" is an Issue reference, not a group tag`);
      index.set(tag, group.id);
    }
  return index;
}

const TAG_GROUP_INDEX = buildTagGroupIndex(TAG_GROUPS);

/** Index the task aliases, rejecting entries that could route a tag two ways. */
export function buildTaskTagAliasIndex(
  aliases: readonly (readonly [tag: string, task: string])[],
  groupIndex: ReadonlyMap<string, TagGroupId>,
): ReadonlyMap<string, string> {
  const index = new Map<string, string>();
  for (const [tag, task] of aliases) {
    if (index.has(tag)) throw new Error(`task alias "${tag}" is listed twice`);
    if (!TASK_NAME_PATTERN.test(task))
      throw new Error(
        `task alias "${tag}" points to "${task}", not a task name`,
      );
    if (tag === task)
      throw new Error(`task alias "${tag}" is the task name itself`);
    if (groupIndex.has(tag))
      throw new Error(
        `tag "${tag}" is listed in both ${groupIndex.get(tag)} and the task aliases`,
      );
    if (ISSUE_TAG_PATTERN.test(tag))
      throw new Error(`tag "${tag}" is an Issue reference, not a task alias`);
    index.set(tag, task);
  }
  return index;
}

const TASK_TAG_ALIAS_INDEX = buildTaskTagAliasIndex(
  TASK_TAG_ALIASES,
  TAG_GROUP_INDEX,
);

/**
 * Decide where a raw tag is shown. Exact task names, listed task aliases and
 * Issue references come first because they duplicate a dedicated condition;
 * then the explicit table; anything else is "other". An alias is a task tag
 * even when its task has no loaded node; the route is then withheld by
 * `linkedCondition`, as for an unrecorded Issue number.
 */
export function classifyTag(
  tag: string,
  taskNames: ReadonlySet<string>,
): TagKind {
  if (taskNames.has(tag)) return { kind: "task", task: tag };
  const aliased = TASK_TAG_ALIAS_INDEX.get(tag);
  if (aliased) return { kind: "task", task: aliased };
  const issue = ISSUE_TAG_PATTERN.exec(tag);
  if (issue) return { kind: "issue", issue: String(Number(issue[1])) };
  const group = TAG_GROUP_INDEX.get(tag);
  return group ? { kind: "group", group } : { kind: "other" };
}
