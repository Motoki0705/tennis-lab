`cae3d7ae1698042b3a146d503b4d496044165bc8` を push しました。同じ HEAD の pre-push 規約テストは121件通過、所要67.08秒でした。CI と Knowledge library の起動を確認し、PR 本文に記録しました。 [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

投入直前の `status` と `list` で実行中・待機中がともに0件だったため、Swin-L と ViT-L の TRT16 全体ビルドを一つの排他ジョブに登録しました。両モデルとも B=1・workspace 4 GiB・最適化レベル 3 で、ビルドに成功した plan ごとに PT16 との比較と TRT16 の逆順チェックを行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203829591564683710_2026-12-02T00-13-28-435316289Z_576504_i2702-codino-trt16-qualify-4gib-b1.job"]}}