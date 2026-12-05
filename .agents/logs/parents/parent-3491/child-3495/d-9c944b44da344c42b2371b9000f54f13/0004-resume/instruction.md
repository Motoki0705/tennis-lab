## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T020201Z_e9063abc416c_e010-main-retry",
      "name": "e010-main-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 710.988,
      "log": "[local path]",
      "log_excerpt": "Evaluation HEAD abda0e3b1efb6575ebbc18a7e90877e8b504baf2\n-terminal-mode match_complete --split train --candidate e010-train --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\nTrain-only output verified\na2f70ee34ac4551092f0612ef46873c4953e2bcc0edbdb6bc007b87f8e63daed  [local path]  [local path]  [local path]  [local path]"
    },
    {
      "job_id": "20261205T020201Z_13f74a4d1618_e010-c20-unconstrained-retry",
      "name": "e010-c20-unconstrained-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 398.922,
      "log": "[local path]",
      "log_excerpt": "unconstrained-winner_flipped-1-42 aee704a3cf6e20d2de9ad229f054ef9e50991966b5516c9fcc4ddc4ac6dc196a 22.664\nunconstrained-winner_flipped-1-43 14808cf62f17d3b730cf3511f1bc682bdd70c704878005c49d36b2afb9ac1c4b 21.776\nunconstrained-winner_flipped-1-44 c25df272e1d62fc482c81877e28ddb3a049879b7871f8b26eff88b7d5fa47828 21.717\nunconstrained-winner_flipped-2-42 c9ac0e6e8dbd10944391f2e469206b62a1d2d1a067aa005770da43233ebdf999 20.814\nunconstrained-winner_flipped-2-43 8d67d2767111461ba6b0904d54036efc82e6f52b6bc17db488d15287a2c1a1d0 21.247\nunconstrained-winner_flipped-2-44 377622cca7ecbd5273367cb167910e0a8b7e73439d9a7f61c9fbc93d44eacfc9 21.361\nunconstrained-pair_flipped-1-42 fc73f329b4eca5d29cb6d2a98727b873e2dd511c3218f722670320ed99656e2c 21.555\nunconstrained-pair_flipped-1-43 61812accbbe7bcc42c33a2825e890305fdbfc0ebf43ca2676c912199637ab1c0 20.432\nunconstrained-pair_flipped-1-44 057b8621821ddb71fa4e0941db62f40c98e4ce9600f14d118f9296330d5a66cc 20.974\nunconstrained-pair_flipped-2-42 26776458a5b6debd11c0a20c142a29819df2b7cf58e8d837b0e935b94f36efc8 20.428\nunconstrained-pair_flipped-2-43 9f822f9c823450e5ed00993e8464fce3ead736a49c2d6acc7fd86982fc4df85c 20.155\nunconstrained-pair_flipped-2-44 a68424551840e628ebd1d609d146a67f7a03cdbae7d99ce2446e184ae73eac24 21.291"
    },
    {
      "job_id": "20261205T020201Z_e2e69886ca09_e010-c20-match-complete-retry",
      "name": "e010-c20-match-complete-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 397.653,
      "log": "[local path]",
      "log_excerpt": "match_complete-winner_flipped-1-42 c2e7c4e133c33f6c0a6165c23ea31beac1693e2f5b8738c1dcc784a40de3426d 23.599\nmatch_complete-winner_flipped-1-43 f34f609b7d407440b424bdd630900963bcf1ca9404e2eb98b272cba3c5073d7b 21.894\nmatch_complete-winner_flipped-1-44 4c4ca7578e53e5df9f4955a058e9adf8c59dc8a590715314d0f9f92ae62c4f41 21.466\nmatch_complete-winner_flipped-2-42 1eba479e90cecd31f737602f975fba27b7722737118a7cb808842a3682871a07 21.359\nmatch_complete-winner_flipped-2-43 3b8a3dbde7873ece263a96ee97b90bdbe6705213b4e4c67ff1b80fb7196c5823 21.168\nmatch_complete-winner_flipped-2-44 4f73948ec8c721ae192800ad83acedbddaa324be3a8b714966d3a4f62c9f7fa1 21.195\nmatch_complete-pair_flipped-1-42 3685913cbb4acaf8ed955c19453442ae81d23cc143a39d91e366d2da8df55db6 21.375\nmatch_complete-pair_flipped-1-43 0ae5ed58cdf6dbe0f7cfc10ad34ba92e2fb13993640f4b9c7c4a169ff81115ad 20.31\nmatch_complete-pair_flipped-1-44 ccdd9b77da7f7dc1055b7013376f0a36078c0f2618396373840a999e603575b4 20.573\nmatch_complete-pair_flipped-2-42 0c6329bc1f7e445bd0bf96422c23daca1241da777ba38b02a9eba06af7743091 20.477\nmatch_complete-pair_flipped-2-43 16bf00f26fc9c537d3fed897be7e893026f9bbc818c6b5565dd4bb0e7360a31d 19.556\nmatch_complete-pair_flipped-2-44 87cc29aaa2962e3ddecb8ce0a32b5e337bcbd7281a1c8d6c6b14872a54abba0d 20.627"
    }
  ]
}
