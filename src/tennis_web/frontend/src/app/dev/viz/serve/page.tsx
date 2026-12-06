import { ServeLab } from "@/components/viz3d/lab/serve-lab";
import { labMatch, labServes, sideLabels } from "@/lib/viz3d/synthetic/lab";

export default function VizServePage() {
  return <ServeLab serves={labServes()} sideLabels={sideLabels(labMatch())} />;
}
