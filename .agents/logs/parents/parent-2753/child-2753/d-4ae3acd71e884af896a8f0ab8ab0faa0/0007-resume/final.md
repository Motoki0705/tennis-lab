`codex/parent-2753-issue-2753-primary` をpushし、`Refs #2753` を維持して検証結果を追記しました。新HEADは `227bf4f78030ef50c6a47a6c986e6bbc4ef9cba7` です。[PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827)

- `evidence.py` の閾値の再exportを解消し、判定と `evaluation.py` の出典記録から定義元の `DEFAULT_THRESHOLDS.net_plane_tolerance_m` を直接参照しました。#2888を含むmainを取り込み、Clip Studioなどへの参照はすでに定義元を向いていました。Alembicのheadは `0003` の1本です。
- #2904の最終評価を再現し、全69点×2モードの判定・保留理由・入力イベント、(A)(B)×P0/P1/P2の621件の採点状態、完走フラグと全指標が完全一致しました。実入力のハッシュも一致し、JSON・CSVの差は出典のHEADと、それを含む複合ハッシュだけでした。
- 境界E2E **48件**（76.05秒）、構成・analytics単体とPostgreSQL結合 **617件**（294.15秒）が成功し、skipは0件でした。pre-commitのRuffとmypyも通過しました。

新HEADのCIは起動済みです。[CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46249876692)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}