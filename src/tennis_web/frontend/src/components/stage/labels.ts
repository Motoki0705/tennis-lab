import * as THREE from "three";

import type { Vec3 } from "@/lib/stage/camera";
import { courtToWorld } from "@/lib/stage/coords";

/** The numbers of the floor's parts, each under its name (`ZoneText`) and centred on its place. */
const ZONE = /^zone:/;
/** Labels that stand on their point: the players' names and the numbers of a measure. */
const TAG = /^(player|measure):/;
/** Those of them that are left out where there is no room near their point; a number is always shown. */
const NAME = /^player:/;
/** Parts of the page that lie over the picture: they stay where they are, and names keep clear of them. */
const COVER = /^cover:/;

/** How far a name may stand above its place, in its own heights: farther up it would seem to be another player's. */
const FARTHEST = 1.3;
/** Names of the floor's parts that were left out come back once they stand this many pixels apart, so that they do not flicker. */
const SPARE_PX = 4;

interface Box {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

/** A label at the point of the picture its place is seen at. */
interface Seen {
  id: string;
  element: HTMLElement;
  x: number;
  y: number;
  /** Larger for a place farther from the camera. */
  far: number;
}

const move = (element: HTMLElement, x: number, y: number) => {
  element.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
};

const meet = (a: Box, b: Box, apart = 0) => a.left < b.right + apart && b.left < a.right + apart && a.top < b.bottom + apart && b.top < a.bottom + apart;

/** How far up a box has to move to be clear of the others: to the first free place above it. */
function wayUp({ left, right, top, bottom }: Box, taken: readonly Box[]): number {
  let up = 0;
  // From the lowest box up, so that one pass finds the place.
  for (const other of [...taken].sort((a, b) => b.bottom - a.bottom)) {
    if (meet({ left, right, top: top - up, bottom: bottom - up }, other)) up = bottom - other.top;
  }
  return up;
}

const upsideDown = (box: Box): Box => ({ ...box, top: -box.bottom, bottom: -box.top });
const wayDown = (box: Box, taken: readonly Box[]): number => wayUp(upsideDown(box), taken.map(upsideDown));

/** The name and the number of a part of the floor. */
const parts = ({ element }: Seen) => element.firstElementChild!.children as unknown as readonly [name: HTMLElement, number: HTMLElement];

/**
 * Text of the stage as page elements: each label names a point of the court,
 * and the frame loop moves its element there. Labels stay sharp, readable by
 * assistive technology and styled like the page.
 */
export class LabelBoard {
  private readonly elements = new Map<string, HTMLElement>();
  private readonly anchors = new Map<string, THREE.Vector3>();
  private readonly refs = new Map<string, (element: HTMLElement | null) => void>();
  private readonly spot = new THREE.Vector3();
  private crowded = false;

  /** The ref of a label's element. */
  ref(id: string) {
    let ref = this.refs.get(id);
    if (!ref) {
      ref = (element) => {
        if (element) {
          if (!COVER.test(id)) element.style.visibility = "hidden";
          this.elements.set(id, element);
        } else this.elements.delete(id);
      };
      this.refs.set(id, ref);
    }
    return ref;
  }

  /** Puts a label at a court position, or takes it away. */
  place(id: string, at: Vec3 | null) {
    if (at === null) this.anchors.delete(id);
    else this.anchors.set(id, (this.anchors.get(id) ?? new THREE.Vector3()).set(...courtToWorld(at)));
  }

  /**
   * Moves every element to where its point is seen; a point behind the camera
   * or out of the picture hides it. Where the names of the floor's parts would
   * cover each other, only their numbers stay. What would still cover another
   * label moves up, the farther one over the nearer one. Seen from above there
   * is no farther one, and the parts may stand side by side: their numbers then
   * go down like stairs, each on its own part and out from under the controls.
   * A player's name with no free place near the player is left out.
   */
  project(camera: THREE.Camera, canvas: HTMLElement, width: number, height: number) {
    const zones: Seen[] = [];
    const tags: Seen[] = [];
    const covers: Box[] = [];
    const picture = canvas.getBoundingClientRect();
    for (const [id, element] of this.elements) {
      if (COVER.test(id)) {
        const { left, right, top, bottom } = element.getBoundingClientRect();
        covers.push({ left: left - picture.left, right: right - picture.left, top: top - picture.top, bottom: bottom - picture.top });
        continue;
      }
      const anchor = this.anchors.get(id);
      const spot = anchor && this.spot.copy(anchor).project(camera);
      if (!spot || spot.z > 1 || spot.z < -1 || Math.abs(spot.x) > 1.05 || Math.abs(spot.y) > 1.05) {
        element.style.visibility = "hidden";
        continue;
      }
      element.style.visibility = "visible";
      const seen = { id, element, x: ((spot.x + 1) / 2) * width, y: ((1 - spot.y) / 2) * height, far: spot.z };
      if (ZONE.test(id)) zones.push(seen);
      else if (TAG.test(id)) tags.push(seen);
      else move(element, seen.x, seen.y);
    }
    const nearestFirst = (a: Seen, b: Seen) => a.far - b.far;
    const fromAbove = camera.getWorldDirection(this.spot).y < -0.99;
    /** Where a label of this size stands: around its point or on it, and not over an edge of the picture. */
    const boxAt = ({ x, y }: Seen, wide: number, below: number, above: number): Box => {
      const middle = Math.max(wide / 2, Math.min(width - wide / 2, x));
      return { left: middle - wide / 2, right: middle + wide / 2, top: y - above, bottom: y + below };
    };
    // Only transforms change from frame to frame, so reading the sizes lays nothing out again.
    const boxOf = (zone: Seen, named: boolean) => {
      const [name, number] = parts(zone);
      const half = (number.offsetHeight + (named ? name.offsetHeight : 0)) / 2;
      return boxAt(zone, Math.max(number.offsetWidth, named ? name.offsetWidth : 0), half, half);
    };
    const named = zones.map((zone) => boxOf(zone, true));
    this.crowded = named.some((box, i) => named.slice(i + 1).some((other) => meet(box, other, this.crowded ? SPARE_PX : 0)));
    const taken: Box[] = [];
    const put = (label: Seen, box: Box, up: number) => {
      move(label.element, (box.left + box.right) / 2, label.y - up);
      taken.push({ ...box, top: box.top - up, bottom: box.bottom - up });
    };
    for (const zone of zones.sort(fromAbove ? (a, b) => a.x - b.x : nearestFirst)) {
      zone.element.toggleAttribute("data-crowded", this.crowded);
      const box = boxOf(zone, !this.crowded);
      put(zone, box, fromAbove ? -wayDown(box, [...covers, ...taken]) : wayUp(box, taken));
    }
    for (const tag of tags.sort(nearestFirst)) {
      const tall = tag.element.offsetHeight;
      const box = boxAt(tag, tag.element.offsetWidth, 0, tall);
      const up = wayUp(box, taken);
      const hidden = NAME.test(tag.id) && (up > tall * FARTHEST || covers.some((cover) => meet({ ...box, top: box.top - up, bottom: box.bottom - up }, cover)));
      if (hidden) tag.element.style.visibility = "hidden";
      else put(tag, box, up);
    }
  }
}
