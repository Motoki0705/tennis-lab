レビュー4件を修正し、検証結果を本文に記録して既存のready PRへpushしました。[PR #2888](https://github.com/Motoki0705/tennis-lab/pull/2888)

- ブランチ `codex/parent-2756-issue-2789-primary`、base `main`、HEAD `0088a22c1b321a38b7a3f269e047c9a0d137c197`
- 公開処理を含む再export 49名を削除し、利用側を定義元に移しました。動的importとanalyticsの依存境界を追加し、350モジュールで禁止依存・旧importは0件でした。故障注入13件はすべて検出しました。
- イベント注釈の対応表をpipeline READMEに集約しました。注釈スキーマv1は固定V2 manifestからSceneResult v3、v2は固定V3 manifestからSceneResult v4を生成します。
- 横断pytest 3,149件（696.93秒）、video batch CLI 2件（26.78秒）、analytics単体155件（4.26秒）、PostgreSQL 17.12結合20件（22.93秒）が通過しました。CLI 29入口、Hydra 11設定、静的UI、実データのfrozen V4・保存済みV4/V5・`projects.json`、Ruff・mypyも確認しました。

#2879を取り込んだ `main` 比で `src` のPythonファイル33件が変わり、全体と互換適用後のdigestはいずれも `5b046d639acf46d12b400da4b582ba403f3d5d7b713b93c1b1ad9bf356fe35ac` です。互換manifestは既存12件と上流追加1件がバイト一致し、pose・trackingの範囲digestも一致しました。全 `src` identity を使う経路は次回実行時に再計算されます。

#2827との仮マージは競合なしで、禁止依存は0件でした。`NET_PLANE_GUARD_M` の再export 1件は、#2827側で定義元への参照に切り替える対応が残ります。[PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827)

GPU実動画推論と運用キャッシュ再生成は未実施です。PR CIは実行中です。[CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46247089123)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}