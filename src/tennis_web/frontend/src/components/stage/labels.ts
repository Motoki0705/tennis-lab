import * as THREE from "three";

import type { Vec3 } from "@/lib/stage/camera";
import { courtToWorld } from "@/lib/stage/coords";

/** Labels that stand on their point and make room for each other: the players' names and the numbers of a measure. */
const STACKED = /^(player|measure):/;
/** Labels that keep their place on the ground and are kept free: the numbers of the floor's parts. */
const FIXED = /^zone:/;

/** How far a name may stand above its place, in its own heights. */
const FARTHEST = 2.2;

interface Box {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

const move = (element: HTMLElement, x: number, y: number) => {
  element.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
};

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

  /** The ref of a label's element. */
  ref(id: string) {
    let ref = this.refs.get(id);
    if (!ref) {
      ref = (element) => {
        if (element) {
          element.style.visibility = "hidden";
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
   * or out of the picture hides it. A name that would cover a number of the
   * floor or another name moves up, the farther one over the nearer one; one
   * that would end up away from its player is left out.
   */
  project(camera: THREE.Camera, width: number, height: number) {
    const tags: { element: HTMLElement; x: number; y: number; far: number }[] = [];
    const taken: Box[] = [];
    for (const [id, element] of this.elements) {
      const anchor = this.anchors.get(id);
      const spot = anchor && this.spot.copy(anchor).project(camera);
      if (!spot || spot.z > 1 || spot.z < -1 || Math.abs(spot.x) > 1.05 || Math.abs(spot.y) > 1.05) {
        element.style.visibility = "hidden";
        continue;
      }
      element.style.visibility = "visible";
      const [x, y] = [((spot.x + 1) / 2) * width, ((1 - spot.y) / 2) * height];
      if (STACKED.test(id)) {
        tags.push({ element, x, y, far: spot.z });
        continue;
      }
      move(element, x, y);
      if (FIXED.test(id)) {
        const left = element.dataset.align === "start" ? x : x - element.offsetWidth / 2;
        taken.push({ left, right: left + element.offsetWidth, top: y - element.offsetHeight / 2, bottom: y + element.offsetHeight / 2 });
      }
    }
    tags.sort((a, b) => a.far - b.far);
    for (const { element, x, y } of tags) {
      // Only transforms change from frame to frame, so reading the sizes lays nothing out again.
      const [half, tall] = [element.offsetWidth / 2, element.offsetHeight];
      let bottom = y;
      // From the lowest box up: one pass finds the first free place.
      for (const box of taken.sort((a, b) => b.bottom - a.bottom)) {
        if (x - half < box.right && x + half > box.left && bottom > box.top && bottom - tall < box.bottom) bottom = box.top;
      }
      if (y - bottom > tall * FARTHEST) {
        element.style.visibility = "hidden";
        continue;
      }
      move(element, x, bottom);
      taken.push({ left: x - half, right: x + half, top: bottom - tall, bottom });
    }
  }
}
