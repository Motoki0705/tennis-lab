[PR #3989](https://github.com/Motoki0705/tennis-lab/pull/3989) を `dc6f5bea1d8768742f1d7bdaeb1017ef793e8a10` に更新しました。pre-commit、関連テスト10件、push前の規約テスト278件が通りました。

実データのCPU検証では、3クリップの全12視点、計5,328フレームをボール2D注釈用に登録しました。終了値は0、所要は1,325.881秒で、Codex呼び出しは0回でした。

同じ3クリップを元動画と人の作業から生成する全工程を共有training queueに登録しました。登録データの実測4.264 GBに基づき、注釈の保存枠は8 GiBに設定しました。ジョブ終了後に目録、チェックサム、形式、注釈品質を照合します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203219160292826382_2026-12-09T01-47-19-707173617Z_351733_i3786-match001-annotated.job"]},"pr":3989,"head":"dc6f5bea1d8768742f1d7bdaeb1017ef793e8a10","verification":[{"status":"passed","summary":"対象HEADでpre-commit、関連テスト10件、push前の規約テスト278件に合格"},{"status":"passed","summary":"入力19ファイルを照合し、実データ3クリップの全12視点・5,328フレームを登録。終了値0、1,325.881秒、Codex呼び出し0回"},{"status":"not_run","summary":"元動画からの全工程、実際のCodex注釈、目録・形式・品質の比較は共有queueの結果待ち"}]}