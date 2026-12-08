試合内の入力から69本を準備できました。#2600 の固定入力と分割47/11/11、ボール座標・有効マスク、独立採点6本が一致しました。最新公開版を対照にした3本では、選手特徴を含む全配列、選手枠ID、イベント教師が一致しました。

短窓2本の候補・照合結果と予測SHA-256は固定成果と一致し、固定SFT評価444行のID除外も維持しました。試合内のRAW 4本からハッシュを再計算したSFT目録は、公開目録とバイト一致しました。 [記録PR #3938](https://github.com/Motoki0705/tennis-lab/pull/3938)

**親の判断が必要な点**  
#2600 の学習時入力との一致は、選手root有効マスク56/69本、SMPL有効マスク55/69本、選手枠ID63/69本、イベント教師0/69本でした。これらを現行シーンと学習時の入力の差として受け入れるか、判断が必要です。

push前検査で指摘されたテストのimportを修正し、対象3テストとpre-commitが通りました。全規約テストの再実行後に実装PRを更新します。 [実装PR #3936](https://github.com/Motoki0705/tennis-lab/pull/3936)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T063402Z_d39ad2dd39e8_issue3927-migration-prepush-import"]},"pr":3936,"head":"d7727bc9377f25f11964dd5070b4de35c6db1340","verification":[{"status":"passed","summary":"実装 d6a65b79ebdeb17d486c91aa175be94344158452 で試合内の69本を準備し、最新公開版との比較3本、短窓2本、固定SFT目録の一致を確認した。記録PR #3938 のHEADは4b935d5e1180079ab1ac24cdaac3827bd49b470b。"},{"status":"passed","summary":"修正後の実装 0ce28bfd39196829ffa72fbdd6567587607c68ea でimport検査と後処理テストの計3件、pre-commitが合格した。評価除外の走査結果も記録値と一致した。"},{"status":"failed","summary":"#2600 の学習時入力に対し、選手root有効マスク56/69本、SMPL有効マスク55/69本、選手枠ID63/69本、イベント教師0/69本が一致した。受入条件の扱いに親判断が必要。"}]}