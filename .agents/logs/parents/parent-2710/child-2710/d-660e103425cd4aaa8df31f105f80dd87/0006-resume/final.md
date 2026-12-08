CUDA 13でKNNとrasterizerのwheelビルドが通りました。次に止まったGS-IR本体は、共通ヘッダに `<cstdint>` を追加し、固定幅整数型を使うコードが `sm_120` 向けにコンパイルできることを確認しました。 [GS-IR固定commit `16d7b23379c2e4f159ead44b122defafde90b41f`](https://github.com/Motoki0705/GS-IR/tree/16d7b23379c2e4f159ead44b122defafde90b41f)

前回の修正ではpre-push 113件が通過しました。今回のtennis-labローカルHEADは `a00e70d733baba59cc7ccfa953cb96b1f6bd948a` です。全wheelの再ビルドと新HEADのpre-pushを登録しました。[draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) の更新とGPU smokeは結果待ちです。GPU消費は0時間です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T014512Z_00b92fa8880f_i2710-gsir-wheels-utils","20261202T014547Z_b9c5f8618f16_i2710-gsir-utils-prepush"]}}