#3279 の実装と評価記録を push し、[ready PR #3313](https://github.com/Motoki0705/tennis-lab/pull/3313) を作成しました。

- **詳細注釈条件** `detailed_annotations` を追加し、C3・C4 を C12 の試合規則につなぎました。正解は推定後に読み込み、正解を差し替えても推定出力が変わらないことを検証しました。
- **評価基盤** 推定器を差し替えられる共通入口で、確定値の精度、カバレッジ、誤確定率、真のスコア列の候補包含を集計します。
- **V6 全69クリップ** 固定 split 47/11/11 で3条件を再現しました。開始0–0、初回サーブチーム・エンド未指定の主条件では、勝者側は判定42点中41点が正解で、得点後の正解を11/69点で候補に含みました。`clip_011` で停止し、再開は0回でした。参照状態を与えた診断では、次のサーブチームで17点、エンドで7点、参照のゲーム成立で18点の勝者を絞れました。
- **正解の監査** 確認済み得点69点、既知の終了原因62点、終端時刻56点、サーブ試行94件を照合しました。終了原因ラベルの68件がAI草案であること、注釈と時刻参照が出典を共有すること、V5との条件差を記録しました。 [評価記録](https://github.com/Motoki0705/tennis-lab/blob/8bfb61f044b8b60eb2448fdc85c5a892a7368a63/knowledge/runs/run-meiji-v6-annotated-sequence/README.md)

単体234件、PostgreSQL結合3件、ruff・mypy、knowledge検査が通過しました。CLI の境界登録を修正した最終HEADで、規約テスト293件が通過し（実行299.98秒）、3条件の計時を除く出力が一致しました。PR CI は起動済みです。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47009473201)

ブランチ `codex/parent-2748-issue-3279-primary`  
HEAD `8bfb61f044b8b60eb2448fdc85c5a892a7368a63`

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}