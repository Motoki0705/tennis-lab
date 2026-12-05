import { expect, test } from "@playwright/test";

import { parseAppUrl } from "../../src/lib/app-url";

const APP_URL = parseAppUrl(process.env.NEXT_PUBLIC_TENNIS_WEB_APP_URL);
const APP_ORIGIN = new URL(APP_URL).origin;

test("a signed-out visitor follows the top-right link to the app's login", async ({ page }, info) => {
  const pageErrors: string[] = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));

  await page.goto("/");
  const link = page.getByRole("link", { name: "アプリを開く" });
  await expect(link).toHaveAttribute("href", APP_URL);
  await link.click();

  // The app sends a visitor without a session to its login screen, not to the matches.
  await expect(page).toHaveURL(`${APP_ORIGIN}/login`);
  await expect(page.getByRole("heading", { name: "ログイン" })).toBeVisible();
  await expect(page.getByText("試合の閲覧には Google アカウントと管理者の承認が必要です。")).toBeVisible();
  await expect(page.getByRole("button", { name: "Google でログイン" })).toBeVisible();
  const cookies = await page.context().cookies(APP_ORIGIN);
  expect(cookies.map((c) => c.name)).not.toContain("authjs.session-token");
  await page.screenshot({ path: info.outputPath(`${info.project.name}-app-login.png`) });
  expect(pageErrors).toEqual([]);
});
