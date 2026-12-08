**床層だけで再計測しても、S2の直射v2は8条件すべて不合格でした。** 偽の遮蔽は床ROIの80.78〜94.34%で、上限は5%です。支柱は48候補すべてが画角に入りました。完全に測れた39本では影が予測終端より0.60 m先まで続き、残り9本は床層の可視率が欠測でした。材質学習・32視点QA・1,024枚生成は保留です。 [床層の測定表と図](https://github.com/Motoki0705/tennis-lab/blob/6c2484e279326c1398f6f3d18f59b9ed4ef2ee9b/knowledge/runs/run-court-weather-sun-r3dg/README.md#floor-layer-direct-sun-result)

共通のholdout 62枚で、平均PSNRはS1 **27.23 dB**、S2 **15.16 dB**、W2 **27.41 dB**でした。上空成分だけを使った共通追跡でも、S2は累積透過率0.9未満を0とする規則で全床点が0になりました。 [再照明前の同一視点比較図](https://github.com/Motoki0705/tennis-lab/blob/6c2484e279326c1398f6f3d18f59b9ed4ef2ee9b/knowledge/runs/run-court-weather-sun-r3dg/figures/geometry-comparison.png)

親の判断は、現設定のS2をB00では未成立と記録するか、標準3DGSの密度規則で30,000更新を再学習するか、法線勾配による候補選定だけを切り替えて3,000更新で切り分けるかです。同じB00での30,000更新の参考実績は0.35〜0.92 GPU時間で、3,000更新の比較元は324.64秒でした。

累計消費は手元0.8693 GPU時間、A100は0時間です。CPUテスト34件と規約テスト113件が通過し、HEAD `6c2484e279326c1398f6f3d18f59b9ed4ef2ee9b` のCI起動を確認しました。 [draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) · [固定診断fork `d6d5c46f103a6e20f760afc10d484fb4109ded76`](https://github.com/Motoki0705/Relightable3DGaussian/commit/d6d5c46f103a6e20f760afc10d484fb4109ded76)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}