/** The public repository the knowledge store belongs to; links never point at local paths. */
export const REPO_URL = "https://github.com/Motoki0705/tennis-lab";
const REPO_REMOTES = new Set([
  "git@github.com:Motoki0705/tennis-lab.git",
  "https://github.com/Motoki0705/tennis-lab.git",
  "https://github.com/Motoki0705/tennis-lab",
]);

export function issueUrl(issue: number | string): string {
  return `${REPO_URL}/issues/${issue}`;
}

export function pullUrl(pr: number | string): string {
  return `${REPO_URL}/pull/${pr}`;
}

/** A repository-relative path on the main branch. */
export function blobUrl(path: string): string {
  return `${REPO_URL}/blob/main/${path.split("/").map(encodeURIComponent).join("/")}`;
}

/** A path under `knowledge/` (as node and paper `file` fields store it). */
export function knowledgeBlobUrl(path: string): string {
  return blobUrl(`knowledge/${path}`);
}

/**
 * A commit link only for a full SHA recorded against this repository; a
 * commit of another remote has no link here.
 */
export function commitUrl(sha: unknown, remote: unknown): string | null {
  if (typeof sha !== "string" || !/^[0-9a-f]{40}$/.test(sha)) return null;
  if (remote !== undefined && !(typeof remote === "string" && REPO_REMOTES.has(remote))) return null;
  return `${REPO_URL}/commit/${sha}`;
}
