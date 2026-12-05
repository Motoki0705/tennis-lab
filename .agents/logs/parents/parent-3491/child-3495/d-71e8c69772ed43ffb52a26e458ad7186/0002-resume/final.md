固定コミット `12d0555a8` の再測定で、両モード・28条件すべての train 採点が保存済み baseline と一致しました。ジョブの終了値1は、結果の保存後に空のキャッシュディレクトリが残ったためです。候補の計測ではキャッシュ先を分けました。

E004 を `daf09f98bd8a826d793bb8d1b52b18f67c72c17e` にコミットしました。テスト19件と pre-commit が通過しました。

両モードで無介入・B5・E4 の実データ計測を開始しました。ジョブ完了後に参照の包含、区間幅、計算資源、主指標の差を照合して push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T002442Z_9b8f6b8e6183_e004-train-intervals"]}}