#3275 の初回監査を終えました。重大欠陥は硬式日本語49/55群、硬式英語37/57群、ソフト日本語7/8群、ソフト英語8/8群でした。全節が判定を通過したtrain本文は9,292トークンで、層の受入条件を満たした本文は0トークンです。10万トークンは未達で、受入監査への進行条件を満たしませんでした。 [監査結果と層別の95%上限](https://github.com/Motoki0705/tennis-lab/blob/4b587bc09233a43f2c5ad807f52051690dcc496d/knowledge/nodes/event_vlm/000006-run-i3275-wide-text-pilot.md)

日本語ソフトで全節が通過したtrain本文は672トークンでした。除外標本では23群中11群に取りこぼしがあり、17節・3,924トークンに回収の余地があると判定しました。監査の実測はCodex 23回、入力13,990,340（キャッシュ除外1,860,932）、出力385,118トークン、実時間約57分です。 [監査集計と20万トークンの試算](https://github.com/Motoki0705/tennis-lab/blob/4b587bc09233a43f2c5ad807f52051690dcc496d/knowledge/runs/run-i3275-wide-text-pilot/comparison-metrics.json)

branch `codex/parent-2750-issue-3275-primary` のHEADは `4b587bc09233a43f2c5ad807f52051690dcc496d`。関連pytestは115件通過（4.03秒）、knowledge検査はエラー・警告0件でした。push前の規約テストを起動済みで、結果を受けてPRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T192812Z_db040205bbd6_wide-pilot-prepush"]}}