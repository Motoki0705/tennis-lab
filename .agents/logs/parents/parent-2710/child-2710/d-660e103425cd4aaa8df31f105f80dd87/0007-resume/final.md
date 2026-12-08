5つのCUDA拡張をビルドし、すべてにnative `sm_120` が含まれることを確認しました。不足していたPython依存を固定し、CUDAを無効にした状態でS1の起動確認も通過しました。 [GS-IR固定commit `16d7b23379c2e4f159ead44b122defafde90b41f`](https://github.com/Motoki0705/GS-IR/tree/16d7b23379c2e4f159ead44b122defafde90b41f)

pre-push 113件が通った `a00e70d733baba59cc7ccfa953cb96b1f6bd948a` を反映しました。依存を再現する手順のローカルHEADは `04f5fe8d5011821c2dc470a9e3f0b05fb0d752ec` です。 [draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

完全Kによる投影、柱の影、checkpoint再開、bake、線形描画を確認するfixtureを共有GPUキューに登録しました。GPU実測と90分枠の判定は結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203823368993730492_2026-12-02T01-57-11-006269507Z_2372716_i2710-gsir-fixture.job"]}}