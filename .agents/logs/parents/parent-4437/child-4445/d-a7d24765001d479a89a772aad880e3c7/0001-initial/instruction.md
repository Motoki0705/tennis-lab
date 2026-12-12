## Issueにない文脈

- 保存場所の規約は [storage_tier README](.agents/ops/storage_tier/README.md)。`data/ball_detection` はdataset containerで、直下の `web`・`tracknet`・`meiji` がそれぞれ1つの管理単位になる。
- 画像シャードを旧storeとハードリンクで共有するには同じファイルシステムに置く必要があるため、新しいdatasetはE:側（`[local path]`）に直接書く。D:へのhydrateはしない（D:の空きは約242 GBで、全体を置く余裕はない）。
- 書き終えて照合が済んだら、README「Migration and validation」の手順どおり、`tl storage-tier index data/ball_detection/<name>` でE:だけにある単位として1つずつ登録し、結果をPRに記録する。先に `--dry-run` で対象とバイト数を確認する。
- 旧storeやMeiji 4cam（`data/tennis_multiview/matches/match_001` はD:に常駐する単位）など、既存のデータは読むだけで変更しない。
- 4camのJPEG生成はCPUで行う。GPUは使わない。
- 親が #4439 の受入時に再計測した値: Meiji 3camの元注釈171件はE:側archiveでハッシュ全件一致。4camは184,912行、範囲外4,144件、画面外申告487件（すべてestimated）。
