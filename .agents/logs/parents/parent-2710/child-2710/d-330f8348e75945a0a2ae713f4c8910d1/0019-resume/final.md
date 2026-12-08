**S2の直射v2は8条件すべて不合格でした。** Gaussian中心から追跡し、真上視点でalpha合成した偽の遮蔽は床ROIの13.42〜47.86%で、上限の5%を超えました。偽と判定された297,128点では、床面より高いGaussianの寄与が優勢でした。このためオフセット探索はスキップされ、材質学習・32視点QA・1,024枚生成は保留です。 [8条件の測定表と図](https://github.com/Motoki0705/tennis-lab/blob/ec88cbfc3aac4847e9dd4cf7b5263b7598428747/knowledge/runs/run-court-weather-sun-r3dg/README.md#b00-receiver-comparison-result)

真上のRGBでは前景が床の投影位置に重なっており、床面に実際に落ちる影の面積は未確定です。支柱の公称位置も画角外で、24候補のうち完全に測れたのは7本でした。親には、床面への寄与を前景から分離し、両支柱を画角に含めた再計測へ進むかの判断をお願いします。

今回の比較は81.64秒、ピークGPU使用量は5.26 GiBでした。S2累計は手元0.8502 GPU時間、A100は0時間です。残りの材質学習と描画はローカル換算で4.33〜4.92 GPU時間の参考値で、A100と正式QAの所要は未計測です。

CPUテスト32件、規約テスト113件、Knowledge CIが通過しました。`codex/parent-2710-issue-2710-r3dg` のHEAD `ec88cbfc3aac4847e9dd4cf7b5263b7598428747` をpushし、実測値と図4枚を追記しました。 [draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) · [診断用fork `d6d5c46f103a6e20f760afc10d484fb4109ded76`](https://github.com/Motoki0705/Relightable3DGaussian/commit/d6d5c46f103a6e20f760afc10d484fb4109ded76)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}