import { expect, test } from "@playwright/test";

import { parseAppUrl } from "../../src/lib/app-url";

const APP_URL = parseAppUrl(process.env.NEXT_PUBLIC_TENNIS_WEB_APP_URL);
const HEADING = "映像から、試合を3Dで読み解く。";

// A browser with WebGL turned off (a policy, a blocked GPU or an old device). Launch options
// force a separate browser, so they sit at the top of this file instead of in a describe group.
test.use({ launchOptions: { args: ["--disable-webgl", "--disable-3d-apis"] } });

test("without WebGL the still backdrop stands in and the heading and the link work", async ({ page }, info) => {
  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error") consoleErrors.push(m.text());
  });
  await page.route(`${APP_URL}**`, (route) =>
    route.fulfill({ contentType: "text/html", body: "<title>Tennis Web app</title>" }),
  );

  await page.goto("/");
  const contexts = await page.evaluate(() => ({
    webgl2: document.createElement("canvas").getContext("webgl2") !== null,
    webgl: document.createElement("canvas").getContext("webgl") !== null,
  }));
  expect(contexts, "the browser must really lack WebGL for this case").toEqual({ webgl2: false, webgl: false });

  await expect(page.getByTestId("stage-fallback")).toBeVisible();
  await expect(page.getByTestId("stage")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: HEADING })).toBeVisible();
  await page.waitForTimeout(2500);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-no-webgl.png`) });

  const link = page.getByRole("link", { name: "アプリを開く" });
  await expect(link).toHaveAttribute("href", APP_URL);
  await link.click();
  await expect(page).toHaveURL(APP_URL);
  await expect(page).toHaveTitle("Tennis Web app");

  // The failure is reported on the console, never left uncaught.
  expect(pageErrors).toEqual([]);
  expect(consoleErrors.some((e) => e.includes("The 3D stage could not start"))).toBe(true);
});
