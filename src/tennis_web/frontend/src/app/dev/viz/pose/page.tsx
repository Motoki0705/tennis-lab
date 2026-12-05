import { PoseLab } from "@/components/viz3d/lab/pose-lab";
import { labSwings } from "@/lib/viz3d/synthetic/lab";

export default function VizPosePage() {
  return <PoseLab swings={{ same_spot: labSwings("same_spot"), across_ends: labSwings("across_ends"), lone_frame: labSwings("lone_frame") }} />;
}
