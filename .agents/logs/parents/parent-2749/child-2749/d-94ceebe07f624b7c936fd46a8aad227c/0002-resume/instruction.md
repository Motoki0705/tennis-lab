## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T031422Z_fa0a2406f940_i2749-v5-reassignment-structural",
      "name": "i2749-v5-reassignment-structural",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 143.016,
      "log": "[local path]",
      "log_excerpt": "clip_063 T0 341 2ccf3c829f072a10d4e3dd38a2d6e5a53387d12905ce33ecfdef3ffdf5248b45\nclip_063 T2 341 98bea6c83a6011b8abe51e3ef1b8bd21f53ad3bf33e383ec478a4ca41240f616\nclip_064 T0 1178 ec9c2497259e360f56ae15334da8d4abe937f1b1561ce6a830b9fb885aa99925\nclip_064 T2 1178 20a645baecabf433b464750e61df14ab108bee46c8814388f136ef8bd1c647fa\nclip_065 T0 355 43bb443f7f06fc1ff86a1dd7a20cd2eac2a0b3d80f844de8e7221baccd8fee92\nclip_065 T2 355 f39ba74a92d5a75c60cec3d9f37749e50c70f04e6318e93027b4d68a107573e3\nclip_066 T0 613 988c724bd4128cc98995a173e93c767455e686ccd5a132007499664af74ca836\nclip_066 T2 613 52e970c0c606e794f59db13c3da9d1feb12433609cf025a52439cecc1ab2e39c\nclip_067 T0 543 a84bd6b530d2f279ba3d98516b3d6552d0d7f10001558ff544982d9ecfef372c\nclip_067 T2 543 018dd9a6a9a85f7c2135ef029aab3822aa79264ef7c85e13df79b8a528381394\nclip_068 T0 462 215a83fd2dac3b7a6a884225eac4c2fcf43716dca10edef6adde94e881d5cee6\nclip_068 T2 462 e9d66b7f22c7dfc25468c32480b6e219d7b5f37898c054b973c93e3cdee0b99d"
    }
  ]
}
