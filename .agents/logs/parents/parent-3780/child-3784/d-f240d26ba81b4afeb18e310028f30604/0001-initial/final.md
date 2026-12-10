#3784 の作業ブランチに、クリップ内 `scene/` への公開経路と、試合単位の `manifest.json`・`SHA256SUMS` の生成・検証を実装しました。先行テスト45件が通過し、追加ケースを含む影響範囲のテストを独立ジョブに投入しました。

公開版69クリップの採用中export、追跡、上流の記述子と配列33,932件の所在を確認しました。移行前のWeb比較基準は18ファイルすべてでチェックサムが一致しました。実データのハッシュ照合も独立ジョブで実行中です。

結果を受け取った後、`match_001` への移行、標準APIでの69件の読み戻しと配列比較、analytics・Web取り込みの切替、DBの基準照合を進めます。現時点の変更は未コミットです。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T203301Z_0b98b078fcfc_scene-store-source-checksums","20261207T203706Z_a2506916e10c_scene-store-layout-tests"]},"pr":null,"head":null,"verification":[{"status":"passed","summary":"先行テスト45件が通過。公開版69クリップの参照先とWeb比較基準18ファイルを照合"},{"status":"not_run","summary":"実データのハッシュ照合と影響範囲のテストは独立ジョブの結果待ち。移行後の69件の読み戻し、DB比較、pre-commitは後続"}]}