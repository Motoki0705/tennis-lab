**雨の3更新目はRGB勾配が非有限（正負のInf）でした。** 最初に非有限を観測した箇所は、VAE encoder最初の3D畳み込み `vae.encoder.conv_in.conv.input` の入力勾配です。直前の出力側FP16勾配は −21,632〜23,648 で有限でした。描画RGB、VAE latent、SDSの重みとlossも有限でした。診断は76秒、GPUピーク70,723 MiBで、step 2の再開用チェックポイントをDriveと手元で照合しました。 [診断fork `7aa2d93dd3a463d6c10f44c27c8c858198904b31`](https://github.com/Motoki0705/let-it-snow/commit/7aa2d93dd3a463d6c10f44c27c8c858198904b31)

**霧は1,000更新と編集16視点の校正を完了しました。** 32視点のno-edit幾何ゲートは合格しました。霧編集では45交点中26点が対応し、19点が欠測でした。対応点の変位p95は0.201 pxです。0〜5 mの減衰中央値は弱0.186、中0.373でした。校正のqueue占有は65.057秒、GPUピークは0.608 GiBです。 [成果物と計測値](https://github.com/Motoki0705/tennis-lab/blob/38aea92690f0c3cc95827d3f93a404a114e9aae0/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

**親の判断が必要です。** step 2から同じ3更新目を復元し、loss scaleを128から64に下げて勾配の有限性を確認する診断を提案します。雨の本番再開と1,024枚生成は保留です。累計占有は手元1.36908 GPU時間、A100 2.04167 GPU時間でした。雨の残り998更新は、パイロット相当の速度で進む場合、計算部分のみ1.31〜1.32 A100 GPU時間です。

[draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233) のHEADは `38aea92690f0c3cc95827d3f93a404a114e9aae0` です。CPUテスト46件、push前規約テスト113件が通過しました。GitHub CIとKnowledge libraryは起動済みで、PR labelerは起動時エラーでした。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}