Round 1 の major 8件を修正し、既存の2本のPRに push しました。どちらも base `main` の ready PRで、CIは進行中です。

- [実装 PR #2919](https://github.com/Motoki0705/tennis-lab/pull/2919) — `c9d76f7a4ffc1b4451e0dfe587b3bd5b5c530d4a`
- [監査記録 PR #2921](https://github.com/Motoki0705/tennis-lab/pull/2921) — `7540bf1ff0bf2055ab320b49fc92be742da09f1b`、knowledge ノード120

修正前に単体9件・PostgreSQL結合3件の失敗を確認し、修正後に同じ再現入力が通ることを確認しました。

| Major | 修正と回帰テスト |
| --- | --- |
| 0 | `statistics_serves.py`・`statistics.py`。自己のfaultで番号が決まった第1サーブを除外し、番号根拠別の内訳を保存。レビューの旧0/1は分母0となり、確認済み開始の1/1と直前faultによる第2サーブは採用。 |
| 1 | `statistics_serves.py`・`statistics_inputs.py`・`statistics_outcomes.py`。S3の重複観測と文脈保留を反映。途中クリップに試行を置いた旧0/0が、どちらの配置でも返球0/1・ラリー2接触・試行1件になった。 |
| 2 | `statistics_outcomes.py`・`statistics.py`。確認済み試行とスコアから得たDFを終了原因にも結合。旧0/0は1/1となり、手動原因との矛盾は診断に残る。 |
| 3 | `statistics_inputs.py`・`statistics.py`。条件への該当を判定できない点を保留。高さ・観測着地の両fixtureで、旧`complete`が保留1件の`partial`になった。 |
| 4 | `statistics_inputs.py`・`statistics.py`。観測着地でビンを決め、確認済み判定でアウトを計数。手動アウトと幾何インが衝突するfixtureは旧0/1から1/1。 |
| 5 | `metrics.py`・`export.py`・`db/statistics.py`。意味を変えた8指標を版2に更新。旧版の照会を明示的に拒否し、再生成した新IDの照会まで確認。 |
| 6 | `ingest/store.py`・`db/geometry.py`・`db/statistics.py`。混在クリップ、別のイベントコンポーネント、交差が参照する旧軌道を、生成と根拠照会の双方で拒否。 |
| 7 | `statistics_attribution.py`・`statistics.py`・`db/statistics.py`。旧セルに欠けていた終端打球・関連イベント・ペア割当を保存し、JSON/CSVから元フレームまで照合。 |

**69クリップの再監査**では、Bの第1サーブ成功率は0/3から分母0の`unavailable`になり、第2サーブ時得点率は2/3の`partial`でした。Bの打点高0.5–1.0 mの得点率は11/27で、保留が34→42件。右レーン着地のアウト率は幾何候補4/28から確認済み判定0/21になりました。net終了原因はA 11件、B 6件でした。

31指標・1,358セルの再生成2回（7.016秒[local path]）は、計数・根拠ID・保留と除外理由・保存IDまでバイト一致しました。チーム・ペア・個人の3セルから元フレームを延べ340件照合しました。

最終HEADで単体260件（6.89秒、9件増）、PostgreSQL結合29件（28.81秒、1件増）、Ruff・mypy・pre-commit・`db check` が通過しました。記録側の `kg_validate` と `kg_repro_paths` も通過しました。multiview-v6 の実データ監査は #2882 後です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}