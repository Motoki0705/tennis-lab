import { promises as fs } from "node:fs";
import path from "node:path";
import { parse } from "yaml";
import { KNOWLEDGE_DIR } from "./content";
import type { TaskInfo } from "./types";

export const TASK_REGISTRY_FILE = path.join(KNOWLEDGE_DIR, "registry", "tasks.yaml");

function optionalText(value: unknown, field: string, task: string): string | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || !value.trim())
    throw new Error(`registry/tasks.yaml: ${task}.${field} must be non-empty text. Run kg_validate.py.`);
  return value.trim();
}

/**
 * Topic status, module and notes from `registry/tasks.yaml`, for display only.
 * A knowledge root without the file (such as a test fixture) has no topic
 * information, and the UI then shows none; a present but malformed registry
 * is an error, like any other malformed knowledge file.
 */
export async function readTaskRegistry(file = TASK_REGISTRY_FILE): Promise<Record<string, TaskInfo>> {
  let raw: string;
  try {
    raw = await fs.readFile(file, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return {};
    throw error;
  }
  const data: unknown = parse(raw);
  const tasks = (data as { tasks?: unknown } | null)?.tasks;
  if (
    !data || typeof data !== "object" || (data as { schema_version?: unknown }).schema_version !== 1 ||
    !tasks || typeof tasks !== "object" || Array.isArray(tasks)
  ) throw new Error("registry/tasks.yaml: expected schema_version 1 and a tasks mapping. Run kg_validate.py.");
  const registry = new Map<string, TaskInfo>();
  for (const [id, entry] of Object.entries(tasks as Record<string, unknown>)) {
    if (!/^[a-z][a-z0-9_]*$/.test(id) || !entry || typeof entry !== "object" || Array.isArray(entry))
      throw new Error(`registry/tasks.yaml: invalid task entry ${JSON.stringify(id)}. Run kg_validate.py.`);
    const fields = entry as Record<string, unknown>;
    if (fields.status !== "active" && fields.status !== "retired")
      throw new Error(`registry/tasks.yaml: ${id}.status must be active or retired. Run kg_validate.py.`);
    const info: TaskInfo = { id, status: fields.status };
    for (const field of ["module", "since", "successor", "note"] as const) {
      const value = optionalText(fields[field], field, id);
      if (value !== undefined) info[field] = value;
    }
    registry.set(id, info);
  }
  return Object.fromEntries(registry);
}
