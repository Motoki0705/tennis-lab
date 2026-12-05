/**
 * ITF doubles court lines and the net, in court metres (origin at the net
 * centre, +x across, +y along, +z up). Drawn from the standard dimensions, not
 * from the reconstruction.
 */
const HALF_LENGTH = 11.885;
const HALF_DOUBLES = 5.485;
const HALF_SINGLES = 4.115;
const SERVICE = 6.4;
const POST = HALF_DOUBLES + 0.914;
const POST_HEIGHT = 1.07;
const CENTRE_HEIGHT = 0.914;

type Segment = [number, number, number, number, number, number];

export function courtSegments(): Segment[] {
  const flat = (x0: number, y0: number, x1: number, y1: number): Segment => [x0, y0, 0, x1, y1, 0];
  const lines: Segment[] = [];
  for (const y of [-HALF_LENGTH, HALF_LENGTH]) {
    lines.push(flat(-HALF_DOUBLES, y, HALF_DOUBLES, y));
    lines.push(flat(0, y, 0, y - Math.sign(y) * 0.1));
  }
  for (const x of [-HALF_DOUBLES, HALF_DOUBLES, -HALF_SINGLES, HALF_SINGLES]) {
    lines.push(flat(x, -HALF_LENGTH, x, HALF_LENGTH));
  }
  for (const y of [-SERVICE, SERVICE]) lines.push(flat(-HALF_SINGLES, y, HALF_SINGLES, y));
  lines.push(flat(0, -SERVICE, 0, SERVICE));
  return lines;
}

/** Net posts, the sagging top band, and sparse vertical strands. */
export function netSegments(strandSpacing = 0.5): Segment[] {
  const top = (x: number) => {
    const t = Math.abs(x) / POST;
    return CENTRE_HEIGHT + (POST_HEIGHT - CENTRE_HEIGHT) * t * t;
  };
  const lines: Segment[] = [];
  const steps = 32;
  for (let i = 0; i < steps; i++) {
    const x0 = -POST + (2 * POST * i) / steps;
    const x1 = -POST + (2 * POST * (i + 1)) / steps;
    lines.push([x0, 0, top(x0), x1, 0, top(x1)]);
  }
  for (const x of [-POST, POST]) lines.push([x, 0, 0, x, 0, POST_HEIGHT]);
  for (let x = -POST + strandSpacing; x < POST - 1e-6; x += strandSpacing) {
    lines.push([x, 0, 0, x, 0, top(x)]);
  }
  return lines;
}
