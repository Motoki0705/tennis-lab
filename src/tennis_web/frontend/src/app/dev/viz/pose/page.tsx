import { PoseLab } from "@/components/viz3d/lab/pose-lab";
import { labSwings } from "@/lib/viz3d/synthetic/lab";

export default function VizPosePage() {
  return <PoseLab sequences={labSwings()} />;
}
