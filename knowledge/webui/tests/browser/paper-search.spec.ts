import { expect, test } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repo = fileURLToPath(new URL("../../../../", import.meta.url));
const questions: { query: string; paper_id: string }[] = JSON.parse(readFileSync(
  path.join(repo, "tests/fixtures/knowledge/reading-search-queries.json"), "utf8",
));
const queries = [...questions, { query: "Huaijin Pi", paper_id: "paper-2024-gvhmr" }];

test("Papers shows the CLI top five for the shared questions and a bibliographic author", async ({ page }) => {
  await page.goto("/?view=papers");
  const search = page.getByRole("form", { name: "論文検索" }).getByRole("textbox", { name: "検索", exact: true });
  const cards = page.locator(".paper-card");

  for (const { query, paper_id: paperId } of queries) {
    await test.step(query, async () => {
      const cli = JSON.parse(execFileSync(
        path.join(repo, ".venv/bin/python"),
        [".agents/skills/knowledge-control/scripts/kg_search_reading.py", "--limit", "5", "--", query],
        { cwd: repo, env: { ...process.env, KNOWLEDGE_DIR: path.join(repo, "knowledge") }, encoding: "utf8" },
      ));
      expect(cli.ok).toBe(true);
      const ids = cli.results.map((paper: { id: string }) => paper.id);
      expect(ids).toContain(paperId);
      await search.fill(query);
      await search.press("Enter");
      await expect.poll(() => cards.evaluateAll((elements) =>
        elements.slice(0, 5).map((el) => el.getAttribute("data-paper-id")),
      )).toEqual(ids);
    });
  }
  await page.reload();
  await expect(search).toHaveValue(queries.at(-1)!.query);
  await expect(cards.first()).toBeVisible();
});
