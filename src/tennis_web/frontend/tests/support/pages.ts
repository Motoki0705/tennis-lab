/** The demo matches as the page reads them. */
import assert from "node:assert/strict";

import { buildAnalysisPage, type AnalysisPage } from "../../src/lib/analysis/page-model";
import { shotMetricTable } from "../../src/lib/contract/shot-analysis";
import type { MatchDetail } from "../../src/lib/contract/types";
import { demoMatches, demoPositionPage, demoServeAnalysis, demoShotPage } from "../../src/lib/demo/generate";
import { demoShotPosePage } from "../../src/lib/demo/shot-poses";

export function demoPageOf(match: MatchDetail): AnalysisPage {
  const shots = demoShotPage(match.id);
  const serves = demoServeAnalysis(match.id);
  const positions = demoPositionPage(match.id, 0, 100_000);
  const shotPoses = demoShotPosePage(match.id, 0, 100_000);
  assert.ok(shots && serves && positions && shotPoses);
  return buildAnalysisPage({ match, shotRows: shots.shots, shotTable: shotMetricTable(match), serves, positions, shotPoses });
}

export const demoPages = (): AnalysisPage[] => demoMatches().map(demoPageOf);
