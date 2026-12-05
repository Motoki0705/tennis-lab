import * as THREE from "three";

export interface InstanceSpec {
  position: readonly [number, number, number];
  color: THREE.Color;
  /** Uniform scale; 1 by default. */
  scale?: number;
}

const matrix = new THREE.Matrix4();
const rotation = new THREE.Quaternion();
const scale = new THREE.Vector3();
const position = new THREE.Vector3();

/** Writes positions and colours into an instanced mesh and sets the drawn count. */
export function writeInstances(mesh: THREE.InstancedMesh | null, specs: readonly InstanceSpec[]) {
  if (!mesh) return;
  if (specs.length > mesh.instanceMatrix.count) throw new Error(`Instanced mesh holds ${mesh.instanceMatrix.count}, got ${specs.length}`);
  specs.forEach((spec, k) => {
    const s = spec.scale ?? 1;
    matrix.compose(position.set(...spec.position), rotation.identity(), scale.set(s, s, s));
    mesh.setMatrixAt(k, matrix);
    mesh.setColorAt(k, spec.color);
  });
  finishInstances(mesh, specs.length);
}

/** Writes ready-made matrices and colours (e.g. bones oriented between joints). */
export function writeMatrices(mesh: THREE.InstancedMesh | null, entries: readonly { matrix: THREE.Matrix4; color: THREE.Color }[]) {
  if (!mesh) return;
  if (entries.length > mesh.instanceMatrix.count) throw new Error(`Instanced mesh holds ${mesh.instanceMatrix.count}, got ${entries.length}`);
  entries.forEach((entry, k) => {
    mesh.setMatrixAt(k, entry.matrix);
    mesh.setColorAt(k, entry.color);
  });
  finishInstances(mesh, entries.length);
}

function finishInstances(mesh: THREE.InstancedMesh, count: number) {
  mesh.count = count;
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
}

/** Shows or hides an object and moves it, from outside React's render. */
export function placeObject(object: THREE.Object3D | null, at: readonly [number, number, number] | null) {
  if (!object) return;
  object.visible = at !== null;
  if (at) object.position.set(at[0], at[1], at[2]);
}
