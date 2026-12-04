C16の観測窓がファイル記述子を保持し続ける問題を修正しました。回帰テストで修正前の問題を再現し、修正後は観測値と型を保ったまま元のメモリマップが解放されることを確認しました。関連35件とpre-commitが通過しました。

初回の失敗記録とDBを保全し、同じ入力・条件・予算で事前照合を1回再投入しました。既消費960秒を計上しています。照合結果は待機中で、劣化条件の測定は未着手です。

担当ブランチのHEADは `b4ce89184ddabfbd9409b396d519c3e4b01761a1` です。[実行記録](https://github.com/Motoki0705/tennis-lab/blob/b4ce89184ddabfbd9409b396d519c3e4b01761a1/knowledge/runs/run-i3449-sequence-error-propagation/README.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T190055Z_5c81ae99fc3d_c23-replay-preflight-retry"]}}