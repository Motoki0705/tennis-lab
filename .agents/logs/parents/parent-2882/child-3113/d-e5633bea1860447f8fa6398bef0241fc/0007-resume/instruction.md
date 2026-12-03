## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T162307Z_1837650eb3fa_i3113-v6-all69-prepare",
      "name": "i3113-v6-all69-prepare",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2280.194,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_058 prepare bound T2 a2ae24fa033ebfe5770689a3bc636eb0a4bb68b320205df552107d3511f3e5d4\nvideo_000/clip_059 prepare bound T2 2966237905f3828c0e3bb387683f8a7d92a499557e568d805774c0a4c73110d8\nvideo_000/clip_060 prepare bound T2 bd755e47cba63a36c7273433d1946fdddb8f203613c51d990cd0df3393ac8bc5\nvideo_000/clip_061 prepare bound T2 216ae90c8567b47f4069a63b92e71363a90a33f75c1eb0eed17d618e6ef74edf\nvideo_000/clip_062 prepare bound T2 9e5f8a8ff2430d767fe58d673364ab37e771e392dfe0b754febe2a2e8f323081\nvideo_000/clip_063 prepare bound T2 34538045738b248b88ba659037f8b724397cfe7e99bce2143778ca50697e63ba\nvideo_000/clip_064 prepare bound T2 2587e4f71a884540c5bb997af77bc19e63bd926105b6ff9d913235cfb5c77b97\nvideo_000/clip_065 prepare bound T2 c93ef5eb5fc54815f15cebf86f45708becccf96c543b51d269d130bf237309fe\nvideo_000/clip_066 prepare bound T2 667a197a555b97b48042a859bb6727a52b2dc050d607933b0f1ff7e428e5367b\nvideo_000/clip_067 prepare bound T2 f70b0880d1464316a6f84d93d49a5244cfb1e75926f2a30aecfa68e79e4db294\nvideo_000/clip_068 prepare bound T2 659f6df6def925832f2ef581c181be70eff2f4695e9851b8198c5212ac855f14\n{\"clips\": 69, \"queue_job\": null, \"receipt\": \"prepare.json\", \"status\": \"complete\"}"
    },
    {
      "job_id": "20261201T162307Z_3fe41d8ab637_i3113-prepush-confirmed-profile",
      "name": "i3113-prepush-confirmed-profile",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1356.349,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 281 passed in 260.72s (0:04:20) ========================\nPre-push pytest exited 0 in 266.42s"
    }
  ]
}
