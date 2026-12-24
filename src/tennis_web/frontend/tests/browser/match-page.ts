import { expect, type Page } from "@playwright/test";

/** What the browser tests of the demo share: the parts of a match page and how a person reaches them. */

/** Everything the page reports as an error; read it at the end of a test. */
export function collectErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("pageerror", (error) => errors.push(String(error)));
  return errors;
}

export const chooser = (page: Page) => page.getByRole("region", { name: "誰の振り返りをしますか？" });
export const switcher = (page: Page) => page.getByRole("radiogroup", { name: "振り返る選手" });
export const bar = (page: Page) => page.locator("[data-analysis-bar]");
export const chips = (page: Page) => page.getByRole("navigation", { name: "節へ移動" });
export const drawer = (page: Page) => page.getByTestId("point-drawer");
export const stage = (page: Page) => page.getByTestId("stage");
export const replay = (page: Page) => page.getByTestId("replay-controls");

/** Opens a match page and picks the player of the first chooser card; returns that player's id. */
export async function openAsFirstPlayer(page: Page, match = "demo-001"): Promise<string> {
  await page.goto(`/matches/${match}`);
  await chooser(page).getByRole("button").first().click();
  await expect(switcher(page)).toBeVisible();
  const player = new URL(page.url()).searchParams.get("player");
  expect(player).toBeTruthy();
  return player!;
}

/** Presses the chip of a section and waits until the page is on it. */
export async function jump(page: Page, chip: string): Promise<void> {
  const button = chips(page).getByRole("button", { name: chip, exact: true });
  await button.click();
  await expect(button).toHaveAttribute("aria-current", "true");
}

/** The scene on the stage, by its id. */
export const expectScene = (page: Page, id: string | RegExp) => expect(stage(page)).toHaveAttribute("data-stage-scene", id);

/** How many clearly different colours the 3D picture has, without the text that floats over it and the still court under it. An empty one has a few at most. */
export async function stageColors(page: Page): Promise<number> {
  const picture = await stage(page).screenshot({ style: "[data-testid=stage] > :not(:has(canvas)) { visibility: hidden !important }" });
  return page.evaluate(async (data) => {
    const image = await createImageBitmap(await (await fetch(`data:image/png;base64,${data}`)).blob());
    const canvas = new OffscreenCanvas(160, 100);
    const context = canvas.getContext("2d", { willReadFrequently: true })!;
    context.drawImage(image, 0, 0, 160, 100);
    const { data: pixels } = context.getImageData(0, 0, 160, 100);
    const colors = new Set<number>();
    for (let i = 0; i < pixels.length; i += 4) colors.add(((pixels[i] >> 4) << 8) | ((pixels[i + 1] >> 4) << 4) | (pixels[i + 2] >> 4));
    return colors.size;
  }, picture.toString("base64"));
}
