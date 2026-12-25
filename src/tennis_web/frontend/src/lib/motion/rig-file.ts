import descriptor from "../../../public/body/body.json";
import { type BodyRig, parseRig, type RigDescriptor } from "./rig";

let reading: Promise<BodyRig> | null = null;

/** The figure's rig, fetched once per visit. A failed fetch is tried again by the next caller. */
export function readBodyRig(): Promise<BodyRig> {
  reading ??= (async () => {
    const response = await fetch(`/body/${descriptor.payload.file}?v=${descriptor.payload.sha256.slice(0, 12)}`);
    if (!response.ok) throw new Error(`The body rig answered ${response.status}.`);
    return parseRig(descriptor as unknown as RigDescriptor, await response.arrayBuffer());
  })().catch((error) => {
    reading = null;
    throw error;
  });
  return reading;
}
