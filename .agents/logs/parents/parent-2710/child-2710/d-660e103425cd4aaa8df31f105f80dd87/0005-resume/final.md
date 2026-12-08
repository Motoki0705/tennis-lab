CUDA 13でrasterizerの固定幅整数型を解決できなかったため、該当ヘッダに `<cstdint>` を追加しました。CUDAヘッダを含む単独のC++17構文確認は通過し、修正をforkへpushしました。 [GS-IR固定commit `238a3bd63d238008a3dd6f0e245fc5023a338f45`](https://github.com/Motoki0705/GS-IR/tree/238a3bd63d238008a3dd6f0e245fc5023a338f45)

tennis-labの固定先を更新したローカルHEADは `3eb8ddc3a347562449e23aa2f2adc3f0cfee5d6f` です。再ビルドとpre-push検証を登録しました。[draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) への修正反映はpre-pushの結果待ちです。GPU消費は0時間です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T013932Z_996cbc473565_i2710-gsir-wheels-cstdint","20261202T014023Z_8526bb83b19c_i2710-gsir-cstdint-prepush"]}}