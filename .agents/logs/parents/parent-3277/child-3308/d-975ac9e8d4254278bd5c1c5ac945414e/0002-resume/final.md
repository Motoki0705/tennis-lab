**E004は固定規則で不採用です。** validation 11クリップで端点保持の対象22件はすべて通常ゲートを通過しました。区間内の回収1件を含めて23件が回収され、`clip_012` の既存meshが6件欠落したため、純増は17件でした。

| 指標 | 基準 → 候補 | 差の95%区間 |
|---|---:|---:|
| mesh可用率 | 99.66465% → 99.71138% | +0.01729〜+0.07476 pp |
| 消失区間 | 46 → 31 | −27〜−4 |
| 135°以上の向きのずれ | 22 → 23 | 0〜+3 |
| 新規固定点欠測 | 0 → 276点 | 0〜+828 |

`clip_012` P3のf780で幾何参照との向きの差が128.16°から150.65°に増え、向きと固定点欠測の非劣性を満たしませんでした。保存区間の照合では、末尾16件は約30 fpsのサンプル格子で説明でき、継ぎ目の2件は最寄りの保存frameから3 frame離れていました。

全指標、クリップ別の値、回収23件の残差・heading差・root差、実行コマンドとハッシュを記録しました。映像の目視確認は未実施です。 [E004実験記録](https://github.com/Motoki0705/tennis-lab/blob/6499cf890561e87a963dec23721bf1f9705d1d30/knowledge/research/meiji-player-gap-heading/experiments/E004.md)

- 実行commit `fc8411715f2ed1eedbbe41b8f1ee80c234811732`
- 記録commit `6499cf890561e87a963dec23721bf1f9705d1d30`（`codex/parent-3277-issue-3308-e004`）
- CPUジョブ終了値0。無効設定の11クリップは基準とバイト一致。pytest 89件、pre-commit、`kg_validate` が通過しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}