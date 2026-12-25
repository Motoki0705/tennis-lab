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

/** A part of the stage's text or controls that can be seen, with its place on the page. */
interface Word {
  text: string;
  /** Moved with the picture. */
  label: boolean;
  box: readonly [left: number, top: number, right: number, bottom: number];
}

/** What can be read or pressed on the stage now: the caption, the views, the legend or the playback, and the labels in the picture. */
const stageWords = (page: Page) => stage(page).evaluate((host): Word[] => {
  const labels = "[data-testid=player-tag] > *, [data-testid=zone] > *, [data-testid^=measure-] > *";
  const page = "[data-testid=stage-title], [data-testid=stage-title] ~ *, [role=radiogroup][aria-label=視点], button[aria-label^=全画面], [role=status], ul[aria-label=線の色] > li, [data-testid$=-controls]";
  return [...host.querySelectorAll<HTMLElement>(`${labels}, ${page}`)].flatMap((element) => {
    const { left, top, right, bottom, width } = element.getBoundingClientRect();
    // Not drawn, or only there to be read out.
    if (width <= 1 || !element.checkVisibility({ opacityProperty: true, visibilityProperty: true })) return [];
    return [{ text: element.textContent || element.ariaLabel || "", label: element.matches(labels), box: [left, top, right, bottom].map(Math.round) as unknown as Word["box"] }];
  });
});

/** Waits until the labels of the stage stand still, and names what covers something else or goes over the edge. `labelled` waits for a label of this kind first. */
export async function untidyWords(page: Page, labelled: "player-tag" | "zone" | "measure-a"): Promise<string[]> {
  await expect(stage(page).getByTestId(labelled).filter({ visible: true }).first()).toBeVisible({ timeout: 90_000 });
  let words: Word[] = [];
  await expect.poll(async () => {
    const before = JSON.stringify(words);
    words = await stageWords(page);
    return words.length > 0 && JSON.stringify(words) === before;
  }, { intervals: [300] }).toBe(true);
  const { x, y, width, height } = (await stage(page).boundingBox())!;
  const outside = words.filter(({ box: [left, top, right, bottom] }) => left < x - 1 || top < y - 1 || right > x + width + 1 || bottom > y + height + 1).map(({ text }) => `${text} over the edge`);
  return [...outside, ...words.flatMap((a, i) => words.slice(i + 1).flatMap((b) => (
    (a.label || b.label) && Math.min(a.box[2], b.box[2]) - Math.max(a.box[0], b.box[0]) > 1 && Math.min(a.box[3], b.box[3]) - Math.max(a.box[1], b.box[1]) > 1 ? [`${a.text} on ${b.text}`] : [])))];
}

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
