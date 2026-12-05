import { PositionLab } from "@/components/viz3d/lab/position-lab";
import { labMatch, labPositions, sideLabels } from "@/lib/viz3d/synthetic/lab";

export default function VizPositionsPage() {
  return <PositionLab data={labPositions()} sideLabels={sideLabels(labMatch())} />;
}
