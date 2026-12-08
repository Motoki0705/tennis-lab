[#3193](https://github.com/Motoki0705/tennis-lab/pull/3193) に診断結果と拡大図をpushしました。HEADは `6ed0f1c6cda88ae6b62275445d2ecf258cbf0100` です。規約テスト113件と対象CPUテスト39件が合格し、GitHub CIが起動しました。 [全32視点の表と拡大図](https://github.com/Motoki0705/tennis-lab/blob/6ed0f1c6cda88ae6b62275445d2ecf258cbf0100/knowledge/runs/run-court-weather-sun-gsir/README.md#保存済み32視点での欠損診断)

欠損はA0で0点、SHで13点、PBRで40点、再照明で73点でした。上限4点の超過は、再照明前のGS-IR描画ですでに生じています。

A0に再照明の輝度比を掛けたCPU試算は、p95 **0.031 px**、欠損**5点**で、欠損上限を1点超えました。追加GPU時間は0です。比方式を改めて検証するかは親の判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}