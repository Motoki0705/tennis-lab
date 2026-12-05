import { expect, test, type Page } from "@playwright/test";

const SCREENS = [
  { name: "list", path: "/matches", heading: "試合をふり返る" },
  { name: "summary", path: "/matches/demo-001", heading: "この試合から見えたこと" },
  { name: "court", path: "/matches/demo-001/court", heading: "コートで見る配球" },
  { name: "points", path: "/matches/demo-001/points?point=demo-001-p5", heading: "ポイントを1つずつ見る" },
];

function collectErrors(page: Page) {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  return errors;
}

for (const screen of SCREENS) {
  test(`${screen.name} renders without console errors`, async ({ page }, info) => {
    const errors = collectErrors(page);
    await page.goto(screen.path);
    await expect(page.getByRole("heading", { name: screen.heading })).toBeVisible();
    await expect(page.getByText("デモ用の架空データ").or(page.getByText("デモデータ")).first()).toBeVisible();
    await page.waitForLoadState("networkidle");
    await page.screenshot({ path: info.outputPath(`${info.project.name}-${screen.name}.png`), fullPage: true });
    expect(errors).toEqual([]);
  });
}

test("the summary shows all four value kinds", async ({ page }) => {
  await page.goto("/matches/demo-001");
  const legend = page.getByText("数字の見方:").locator("..");
  for (const label of ["確定", "参考", "範囲", "出せません"]) {
    await expect(legend.getByText(label, { exact: true })).toBeVisible();
  }
  const board = page.locator("section[aria-labelledby=metrics-heading]");
  for (const label of ["確定", "参考", "範囲", "出せません"]) {
    expect(await board.getByText(label, { exact: true }).count()).toBeGreaterThan(1);
  }
});

test("an insight links to its evidence on the court map", async ({ page }) => {
  await page.goto("/matches/demo-001");
  await page.getByRole("link", { name: "コートで確かめる" }).first().click();
  await expect(page).toHaveURL(/\/matches\/demo-001\/court\?side=A/);
  await expect(page.getByRole("heading", { name: "コートで見る配球" })).toBeVisible();
});
