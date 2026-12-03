#3283 の3つのアダプターを実装し、無介入で C14 の V6 参照との一致を確認しました。

- **再三角測量**　全69クリップで球の NPY 345件が公開版と一致しました。
- **イベントの再構成**　根拠と来歴を含むルールイベント列69本が一致しました。削除したサーブが正解ラベルやスコアから復元されず、移動先に観測がない接触は保留になることをテストしました。
- **C5・DB 投影**　空の PostgreSQL 17 DB から再生成した比較 JSON 全体、打者参照、入力監査が固定ハッシュと一致しました。比較 JSON の SHA-256 は `20c7045f719b19f195a9dff9be16b7c6b9868f6c6f0f6b325ff8e31f353404e1` です。[子 issue の実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3283#issuecomment-7367014612)

予備測定の34条件を `e7bfdf0850b6a638ba409aecb0efd7050091ce6c` で事前登録しました。初回は入力ファイルの同時オープン数の上限に達したため、読み込み時にファイルを閉じるよう修正しました。再起動後、最初のB軸対照で両境界のDB保存とC5集計が完了しました。単体523件、PostgreSQL結合6件、アーキテクチャ境界6件、pre-commit が通過しています。[事前登録と実行条件](https://github.com/Motoki0705/tennis-lab/blob/e900b940038902ee334917ef5aabd82d3595933b/knowledge/runs/run-meiji-v6-error-propagation-pilot/conditions.md)

ブランチは `codex/parent-2748-issue-3283-primary`、完全 HEAD は `e900b940038902ee334917ef5aabd82d3595933b` です。この HEAD で予備測定と無介入の全量再照合を実行中です。結果受領後に `knowledge/runs/run-meiji-v6-error-propagation-pilot/decision-material.csv` へ集計し、規約テストを通して PR を作成します。許容値は合意欄として空欄のまま残します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T034941Z_ceccd886760e_c17-registered-pilot","20261203T034942Z_e79abee93a4b_c17-final-control"]}}