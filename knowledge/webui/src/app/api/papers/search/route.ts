import { execFile } from "node:child_process";
import path from "node:path";
import { promisify } from "node:util";
import { KNOWLEDGE_DIR } from "@/lib/content";
import type { PaperSearchMatch } from "@/lib/types";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const run = promisify(execFile);
const repo = path.resolve(process.cwd(), "../..");
const python = path.join(repo, ".venv/bin/python");
const script = path.join(repo, ".agents/skills/knowledge-control/scripts/kg_search_reading.py");

function failure(error: string, status: number) {
  return Response.json({ ok: false, error }, { status });
}

export async function GET(request: Request) {
  const params = new URL(request.url).searchParams;
  const args = [script, "--limit", "0"];
  for (const [param, option] of [
    ["readFrom", "--read-from"],
    ["readTo", "--read-to"],
    ["related", "--related"],
  ]) {
    const value = params.get(param);
    if (value) args.push(`${option}=${value}`);
  }
  args.push("--", params.get("q") ?? "");

  let stdout: string;
  try {
    ({ stdout } = await run(python, args, {
      cwd: repo,
      env: { ...process.env, KNOWLEDGE_DIR },
      encoding: "utf8",
      timeout: 15000,
      maxBuffer: 8 * 1024 * 1024,
      signal: request.signal,
    }));
  } catch (error) {
    const { code, stdout } = error as { code?: number | string; stdout?: string };
    if (code === 2 && stdout) {
      try {
        const result = JSON.parse(stdout);
        if (result.ok === false && typeof result.error === "string")
          return failure(result.error, 422);
      } catch {
        return failure("検索 CLI のエラー応答を読み取れません。", 502);
      }
    }
    return failure(`検索 CLI を実行できません。リポジトリの .venv/bin/python と検索スクリプトを確認してください${code ? `（${code}）` : ""}。`, 503);
  }

  try {
    const result = JSON.parse(stdout);
    if (result?.ok === true && Array.isArray(result.results)) {
      const matches: PaperSearchMatch[] = [];
      for (const paper of result.results) {
        const { id, reading_status: readingStatus, read_date: readDate } = paper ?? {};
        if (typeof id !== "string" || (readingStatus !== "read" && readingStatus !== "unverified") ||
            (readDate !== null && typeof readDate !== "string")) {
          return failure("検索 CLI の応答形式が不正です。", 502);
        }
        matches.push({ id, readingStatus, readDate });
      }
      return Response.json({ ok: true, matches });
    }
  } catch {
    return failure("検索 CLI の応答を読み取れません。", 502);
  }
  return failure("検索 CLI の応答形式が不正です。", 502);
}
