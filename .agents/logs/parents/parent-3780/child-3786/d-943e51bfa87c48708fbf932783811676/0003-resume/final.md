[PR #3989](https://github.com/Motoki0705/tennis-lab/pull/3989) を ready で作成しました。HEAD `47ea97534` で pre-commit と push 前検証278件が合格しました。push 前検証は230.58秒でした。

`match_001` の2クリップは、切り出し計画で全視点の元フレーム境界が既存出力と一致しました。実映像からの再構成、Codex注釈、形式・品質比較は共有queueのworker復旧待ちです。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203281518925679092_2026-12-08T08-28-01-074320907Z_1591469_i3786-match001.job"]},"pr":3989,"head":"47ea97534d2ac099f174eb6cc90a7a1951aa604e","verification":[{"status":"passed","summary":"PR HEADでpre-commitとpush前検証278件に合格。push前検証は230.58秒"},{"status":"passed","summary":"実データ2クリップの切り出し計画が既存のフレーム数・解像度・全視点の元フレーム境界に一致"},{"status":"not_run","summary":"実データの再構成、Codex注釈、形式と品質の比較は共有queueのworker復旧待ち"}]}