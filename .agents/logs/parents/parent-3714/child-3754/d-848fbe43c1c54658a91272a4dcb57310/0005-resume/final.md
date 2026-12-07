{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3769,
  "head_sha": "b918ad83f9ea15982e5fbee2064cc522c0df17cd",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "合成PostgreSQLテストで新旧の台帳ピンによる一回限りの採点と、不正なピン・再採点の拒否を確認。明治V6は読み取り専用で予約直前まで進め、固定方針の台帳SHA-256 83c20a845e1b80edc66549c07bbd94d94fd6f6bc3bf6bdba4143998d46d871d6、スコープ、全入力ピンの一致を確認。V6の予約・test採点は未実施。"},
        {"status": "passed", "summary": "push済みHEADで回帰1,212件合格・25件スキップ、push前規約テスト289件合格。pre-commitのRuff・mypyも合格。"}
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "位置入力が2組あり片方の1スロットが保留でも、4人分の採用済み事実から設問が生成され、根拠IDがその4件に限られることを確認。2組とも揃う場合は競合として扱うテストも合格。"}
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "観測範囲を隣接する2区間に分けても同じ区間打数QAが生成され、1フレームの欠測がある場合は除外されることを確認。"}
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "サーブと着弾の比較が監査の独立・同一出典判定を保持することを合成ケースで確認。明治V6を再集計し、独立参照はtrain 183/183・val 66/66で一致。新版1,892問のmanifestと設問ファイルのSHA-256は修正前と一致。"},
        {"status": "passed", "summary": "修正を記録PR #3770のHEAD e19b9fa4f4c33b12bb19970b4ab505cef6a226b8へpush。再現成果物13ファイルのSHA-256が一致し、kg_validate.pyとkg_repro_paths.pyが合格。比較JSONのSHA-256は072f381ff2c654b17e33fdd83b46ae52c969ce6f4c0b5e62410fa3851243e778。"}
      ]
    },
    {
      "id": "B5",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "Autoのコート側+1と位置合わせしたV4注釈の側が0またはNULLなら参照なしとなり、独立採点に入らないことを確認。参照側±1では正誤を判定するテストも合格。"}
      ]
    }
  ],
  "wait": null
}