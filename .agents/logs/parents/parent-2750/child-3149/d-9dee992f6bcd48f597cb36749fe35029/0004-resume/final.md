改修版を確認する前に、rubric v2をコミット `b14b30f5505728319ad01ad5c7e9993e124608f6` で固定しました。本文のSHA-256は `745503add47de3a313afa3823ea077e48a6b398a68fe9be2ef05ca43afa9044b`、セル基準表とDESIGNを含むlockのSHA-256は `ff31f61cb934816499fc61e8c5f93c5098d296623bfa27dfee8509e6ce28eb79` です。

旧版で出典数を満たさなかった15セルを共通の評価対象にし、少数クラス軸と適用外・未確認の判定理由を記録するようにしました。5つの必須ゲートと他の7軸の判定条件は維持しています。

旧版の同じ72件を独立に再採点するジョブを起動しました。最初の12件の実測で残りの費用を予約し、総入力1,500万・cache除外入力200万・出力50万token、並列6の上限を適用します。実測費用とv1との比較は結果受領後に集計します。

ローカルHEAD `22781df8eb4ed4cb99f6db3d857cf50246ee5108` で関連pytest 47件（追加5件）、pre-commit、knowledge検証が通過しました。v1の保存済みレポートも同じSHA-256で再現しました。round 2の抽出手順は旧版で試し、固定48件を保持しながら前回と重ならない追加24件を取得できました。再採点の裁定と規約テストを終えた後、[draft PR #3256](https://github.com/Motoki0705/tennis-lab/pull/3256)を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T110258Z_b5a4f84ca950_corpus-review-v2-old-release"]}}