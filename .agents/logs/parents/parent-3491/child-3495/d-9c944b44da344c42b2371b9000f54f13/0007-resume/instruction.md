## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T024153Z_fbf595f65ccf_e013-main",
      "name": "e013-main",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 784.966,
      "log": "[local path]",
      "log_excerpt": "terminal-mode match_complete --candidate e013-train --split train --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654 \nTrain-only output verified\nfade9071fe754da733a7fc3856583c7ad9e76553dc874303743448bbe5731428  [local path]  [local path]"
    },
    {
      "job_id": "20261205T024153Z_8c15ebfe1ee0_e013-c20-unconstrained",
      "name": "e013-c20-unconstrained",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 458.172,
      "log": "[local path]",
      "log_excerpt": "unconstrained winner_flipped-1-42 277ba3a6f7345c0348a8968c244f41d0172718c839e7333ce11fc8a60eb13ba5\nunconstrained winner_flipped-1-43 22b4b4b69ea9908dc4bc9548f7efdaae2027ac4b90a726fae95b98457387c933\nunconstrained winner_flipped-1-44 94744bfdd24443bab4ac0868016ec734b40a8a912fd1c96b62cec68a535022f7\nunconstrained winner_flipped-2-42 8d533cd5351fcef6d544e244ee28aaaaceac1914a0881eb6fba4830c7b391841\nunconstrained winner_flipped-2-43 f8568b94cadfa3f365750209ac79bdcd8d61e85afd4e95e11b4bbb3177d9efbe\nunconstrained winner_flipped-2-44 5a03c694ecf0e7dc2d9b0e6845bc67397729d4143a3282a8794ce11f03528f68\nunconstrained pair_flipped-1-42 4379ecb7cc900c605254c0cd359bfd51e454b125aa58a1bd2795646297a516fc\nunconstrained pair_flipped-1-43 a10d4fa0070523586d89f283196436490c76e4ba806eaa4b27065e726693003f\nunconstrained pair_flipped-1-44 f89bd7c53b19df49fec596cc2e1694f2ed826de9da3a11aea5ec5afa2d226679\nunconstrained pair_flipped-2-42 23ce5b980ab8898b67fbabde7ab497253cd62d7a6ccffd4ba237e8f349ff9991\nunconstrained pair_flipped-2-43 5417f2905156ea21d706e537614c5ba8059db408aec2b3c38f4c6f0502cf844a\nunconstrained pair_flipped-2-44 062a37575a87ed5eab30321b961d3d121b65417ff1d4ee5bd32dca61e4fbd718"
    },
    {
      "job_id": "20261205T024153Z_c89927c9cad6_e013-c20-match-complete",
      "name": "e013-c20-match-complete",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 451.645,
      "log": "[local path]",
      "log_excerpt": "match_complete winner_flipped-1-42 70e777935087df89376319965f63c932b8aa3a9fd895f0d6a2a154996d788c6e\nmatch_complete winner_flipped-1-43 ff10c0bf97d2df440894d4a706c89056b41bf73900da0af2f99fb8cdb79dadec\nmatch_complete winner_flipped-1-44 4777aa3055168a180352457f5a64fa6244307386320368c9b33ee036cf966059\nmatch_complete winner_flipped-2-42 78fdec83d21bfd220fdd9032e6239218d133e79e77a0e56cfb6bb347c63867cd\nmatch_complete winner_flipped-2-43 bb2124d21c9f87dae8136fc339c4d2ad64f68e11e0f8758e40921b0648e4c18e\nmatch_complete winner_flipped-2-44 cb2a80b7ec31de3ea229cd1d7005e4e517e4439c676146a844ab95c5e528e8dd\nmatch_complete pair_flipped-1-42 6e4277eedba7a602a0924f7647ca76fefe606e5f04b51dccc118a2f7c5153e8a\nmatch_complete pair_flipped-1-43 b1ee42b439d493b56a290ad24899bf41b08f77c682d5128143a77b5d58366c4b\nmatch_complete pair_flipped-1-44 b127f91aebd5e0dd7f1b5b91a1a414253448bb44b77cba6ee12bb42edcfbfb18\nmatch_complete pair_flipped-2-42 e36df443ec314740dd2b373e2f0694b8c1654870fc8f6540954b877f2bc8d274\nmatch_complete pair_flipped-2-43 e5bb2b91a6d9038bed5331b263d6139b8d544c7f9776385f3cdd224fb316e1b0\nmatch_complete pair_flipped-2-44 f4d03835ace71c979adb36baf94fec4a4acee06b02f7d4306e1eff39434d572e"
    }
  ]
}
