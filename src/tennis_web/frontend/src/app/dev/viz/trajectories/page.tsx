import { TrajectoryLab } from "@/components/viz3d/lab/trajectory-lab";
import { labMatch, labTrajectories, sideLabels } from "@/lib/viz3d/synthetic/lab";

export default function VizTrajectoriesPage() {
  return <TrajectoryLab data={labTrajectories()} sideLabels={sideLabels(labMatch())} />;
}
