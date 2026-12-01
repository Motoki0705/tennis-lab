Drive の棚卸しと移行案を [#3088 に投稿しました](https://github.com/Motoki0705/tennis-lab/issues/3088#issuecomment-7305060334)。55,521ファイル・826.308 GiBを確認し、同名パス6件を特定しました。原本はWSLの非公開領域に保存しています。[inventory.json]([local path])

親から人間に確認してほしい判断は3点です。

- **標準資産の配置**。16点を `ckpt/tennis_scene/standard-v1/` に固定する案を推奨します。約9.17 GiBで、既存のViT-B/16が約327 MiB重複します。court・ballはWSLにある学習時の原本とSHA-256が異なる公開推論版を使います。SMPL-X/Hなどは登録者の利用条件に沿うDrive上の置き先を確認してください。[公開版のSHA-256](https://huggingface.co/Motoki098/tennis-lab-models/blob/609f936d2dc9e09a5f7ad14accda0efb74518f7d/SHA256SUMS)
- **E2E入力の採用**。`clip_037` の4映像と `clip.json` は、Drive上の実バイトのSHA-256が先行記録と一致しました。同期クリップとして新規配置し、小規模学習用のB00とTennisCourtDetectorは現位置で固定する案です。ボールを有効にした標準推論、30分未満の学習、両環境での取得・照合は次段階です。
- **整理の対象**。`data/` 直下のDINOv3重複4点、検証済み版と一致する合成コートのstaging、空の旧トップ階層が候補です。削除は対象ごとの明示承認が必要です。

このターンは調査と提案までです。repoとDrive上の配置は変更していません。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}