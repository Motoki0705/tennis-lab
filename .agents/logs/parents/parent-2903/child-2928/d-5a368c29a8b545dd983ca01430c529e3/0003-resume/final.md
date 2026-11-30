{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 2940,
  "outcome": "needs_parent",
  "head_sha": "690555843a4e6b71e7bd9cedc514cf0063648d7c",
  "summary": "main の共有 memory 更新 #2936 が last_verified を JST の 2026-11-30 で記録し、UTC ではまだ 2026-11-29 の CI が未来日として拒否しました。索引の不一致2件と Python 集約の失敗は、この日付エラーに起因します。",
  "verification": [
    "CI 全文ログで、CPU tests (4) の失敗は共有 memory の検査1件のみと確認しました。Rust の fmt・clippy・test は CI で成功しました。",
    "CI が検査したマージ結果 79758255cedd2c1c6c39b49e095823342554ed30 と当時の main で、基準日 2026-11-29 を指定すると同じ3件の検査エラーを再現しました。PR HEAD 単体では同日で0件、CI のマージ結果も 2026-11-30 を指定すると0件でした。",
    "PR HEAD と作業ツリーを照合し、変更・コミット・push・CI 再実行は未実施です。"
  ],
  "parent_request": "2026-11-30 09:00 JST（00:00 UTC）以降に、同じ HEAD の run 46283182169 を `gh run rerun 46283182169 --failed` で再実行し、Python 集約の結果を確認してください。"
}