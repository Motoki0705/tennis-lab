## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T022827Z_e9cb9a981437_e013-diagnosis-unconstrained",
      "name": "e013-diagnosis-unconstrained",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 244.949,
      "log": "[local path]",
      "log_excerpt": "unconstrained winner_flipped-1-42 186d5b648c590081b132ad47230a8e8c07d002319cda36c1ee1fe3e685e52cc5\nunconstrained winner_flipped-1-43 6a20fa12455ed00d208ae59b9483db7590a6c84a1d67a3576e15a768d632668a\nunconstrained winner_flipped-1-44 fbf4435c4118ef00e12824684e6ea5b7a7c60a4f4a2a8456c4e186cf370a1bdc\nunconstrained winner_flipped-2-42 6e95d2f0b21fcd464faa4389cb56d5785997f36d59b73792a1aaad69b97fe467\nunconstrained winner_flipped-2-43 b29ba0c9ddf9ff63e896dcc186f75ad2a52f12c2149c24e5dea26751f6371a06\nunconstrained winner_flipped-2-44 3b3a84303960b61dc6b7bf65b01d20ba68f86641e95c268c4abb2d8de4dd0ce8\nunconstrained pair_flipped-1-42 d7abc169ce7d6e6f9efc52deed1602a0e75ae34a67e7c72c2c6e04a3ff42a7d7\nunconstrained pair_flipped-1-43 856b492d1e7565f837d14993a706751cb0a30244f2a0ca3378e589b822d96f65\nunconstrained pair_flipped-1-44 4f38f48271c757b213b0a73c4cea62dda0b7266f3ac67167a4c1bccad5a70bf4\nunconstrained pair_flipped-2-42 fca93589fdbc353eb0d8e18c19c77d76c85d72b05f63e131f3ce47a0d0cc2713\nunconstrained pair_flipped-2-43 515897f2de6172133da657f5bece1349c7bdf943732f20d8a5342f1524515124\nunconstrained pair_flipped-2-44 10136fc864d6abf2069f2de0f88782b5303eb5475890be547f44581aab53093a"
    },
    {
      "job_id": "20261205T022827Z_1778914fce29_e013-diagnosis-match-complete",
      "name": "e013-diagnosis-match-complete",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 205.833,
      "log": "[local path]",
      "log_excerpt": "match_complete winner_flipped-1-42 8a2aa2212fa83956b5b134385c70db7c06422c05308385bc4a75f400c2d6fee4\nmatch_complete winner_flipped-1-43 47e80a97c72c8ac164b51c4874b8fc6bd258a51bc1a9abfe2c3e3f357615755f\nmatch_complete winner_flipped-1-44 0bef5405edd13521d564d45b0fbc5e35f858d233660899118cb1afed3949abe4\nmatch_complete winner_flipped-2-42 a43709cb153feb68ac0b207eaaf9c076e5d8775557a16ca156f5f38a448f0548\nmatch_complete winner_flipped-2-43 36a7592bff68ef1410a1273bf172abf4b0612d01769bac156331d2cf1c0bb797\nmatch_complete winner_flipped-2-44 b5cafc98cdcf1128a9c844cbf5eb4b2ede1a22028ba74f6ad040677e37430d2a\nmatch_complete pair_flipped-1-42 05be6b4ffad87b9c6af0bdd7087f3cfe4bd5261c7091ebc3756eaf33b428b6bc\nmatch_complete pair_flipped-1-43 eb46906159ca211b8c55a49a16a2932d836eb8410655b393b480bf690d4abbae\nmatch_complete pair_flipped-1-44 297e18e31a6ae0cdf2ecf36a8c07ba49e9ccc36604b582c90027ec7c2484e7d3\nmatch_complete pair_flipped-2-42 ca959052fd6466b3cfa2f2466ab706800ce9123c2d8609cc76798620d3c4f791\nmatch_complete pair_flipped-2-43 3e442a949695ba09776dc83dc976c8b0b01a7244ba0bcab41c3867213a5c62d0\nmatch_complete pair_flipped-2-44 78d1abf970ecf331f2b55aaa90e1ae8b679663d475b4b9b26b5ccc50c401e3c0"
    }
  ]
}
