初回fixtureは、共有キューのPATHからWSLの `nvidia-smi` を見つけられず、GPU計測前に停止しました。キュー占有は約31秒でした。

起動時のPATHを修正し、キューが指定したGPUの可視性を保ったまま `nvidia-smi` を解決できることを確認しました。CPUテスト23件とpre-push 113件が通過し、HEAD `e78951432a9112f9a6a99351e2cbda46632047a9` を反映しました。 [draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

同じforkとfixture条件で再投入しました。描画・影・checkpoint再開の確認と、本番費用の見積もりは結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203811965962015105_2026-12-02T05-07-14-037984894Z_2961523_i2710-gsir-fixture-wsl.job"]}}