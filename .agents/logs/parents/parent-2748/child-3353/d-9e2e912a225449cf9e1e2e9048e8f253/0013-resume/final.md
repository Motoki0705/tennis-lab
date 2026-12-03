2回目の固定評価を終え、[新旧比較と事前登録からの逸脱](https://github.com/Motoki0705/tennis-lab/blob/f0e310a95da90ca2259ff197cac013b346877e83/knowledge/runs/run-i3353-match-sequence/README.md)を記録しました。ローカル HEAD は `f0e310a95da90ca2259ff197cac013b346877e83` です。

勝者エンドの正しい確定は46/69、得点後の単一解の正解は5/69、正解包含は69/69、ゲーム終了の照合は8/9で、初回と同数でした。得点後の候補数比の中央値は0.61%から0.70%に変わりました。6条件すべてで誤確定0件、主条件の勝者エンドは C15 の36件を上回りました。val の新規確定は1件で、事前基準では採用見送りです。人間の例外採用は初回結果に基づく判断として記録しました。

関連テスト204件が通過しました。共有 Drive から修正後の生 JSON 7本を再取得し、SHA-256 と再生成した集計3ファイルのバイト一致を確認しました。最新 main を取り込んだ HEAD で knowledge 検証と push 前の規約テストを投入しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T063017Z_66470c8e7795_c18-major-prepush"]}}