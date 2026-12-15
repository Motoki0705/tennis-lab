import type { TaskInfo } from "./types";

/** Registry entry of a task; own keys only, so `constructor` is never inherited. */
export function taskInfo(tasks: Record<string, TaskInfo>, id: string): TaskInfo | undefined {
  return Object.hasOwn(tasks, id) ? tasks[id] : undefined;
}
