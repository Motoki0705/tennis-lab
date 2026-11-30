`evidence.py` と `evaluation.py` を、定義元の `DEFAULT_THRESHOLDS.net_plane_tolerance_m` を直接参照する形にしました。#2888を含むmainを取り込み、追加のimport修正は不要でした。境界検査48件とpre-commitが通過し、Alembicのheadは `0003` の1本です。

記録PR #2904 と同じコマンドで再現し、全69点×2モードの判定・保留理由、621件の採点状態、全指標が完全一致しました。実入力のハッシュも全件一致し、JSON・CSVの差分は出典のHEADと、それを含む複合ハッシュだけでした。

ローカルHEADは `227bf4f78030ef50c6a47a6c986e6bbc4ef9cba7` です。構成・analytics・PostgreSQL結合の結果を確認してから、同じPRへpushし、本文を更新します。[PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T095101Z_3cf0c2065103_point-outcome-phase5-suites"]}}