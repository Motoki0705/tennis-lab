## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T181300Z_1d3ea67484d2_i3113-v6-full-cpu-verification",
      "name": "i3113-v6-full-cpu-verification",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 11752.278,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_061 place bound T2 216ae90c8567b47f4069a63b92e71363a90a33f75c1eb0eed17d618e6ef74edf\nvideo_000/clip_062 place bound T2 9e5f8a8ff2430d767fe58d673364ab37e771e392dfe0b754febe2a2e8f323081\nvideo_000/clip_063 place bound T2 34538045738b248b88ba659037f8b724397cfe7e99bce2143778ca50697e63ba\nvideo_000/clip_064 place bound T2 2587e4f71a884540c5bb997af77bc19e63bd926105b6ff9d913235cfb5c77b97\nvideo_000/clip_065 place bound T2 c93ef5eb5fc54815f15cebf86f45708becccf96c543b51d269d130bf237309fe\nvideo_000/clip_066 place bound T2 667a197a555b97b48042a859bb6727a52b2dc050d607933b0f1ff7e428e5367b\nvideo_000/clip_067 place bound T2 f70b0880d1464316a6f84d93d49a5244cfb1e75926f2a30aecfa68e79e4db294\nvideo_000/clip_068 place bound T2 659f6df6def925832f2ef581c181be70eff2f4695e9851b8198c5212ac855f14\n{\"clips\": 69, \"queue_job\": null, \"receipt\": \"place.json\", \"status\": \"complete\"}\n{\"clips\": 69, \"manifest_sha256\": \"5bb30a64d25a305e9db2fe7ce8f766ab642aefb3117fae015635004fae3a904a\", \"pilot\": false, \"sha256sums_sha256\": \"8e436d2f6520d6c041abff5cd2d0e97cff8de7b648eaa2dc8f4a92116caba077\", \"status\": \"built\"}\n{\"clips\": 69, \"manifest_sha256\": \"5bb30a64d25a305e9db2fe7ce8f766ab642aefb3117fae015635004fae3a904a\", \"pilot\": false, \"sha256sums_sha256\": \"8e436d2f6520d6c041abff5cd2d0e97cff8de7b648eaa2dc8f4a92116caba077\", \"status\": \"verified\"}\ndy_receipt_sha256\": \"7dd541cc587b43f023042f84aa109240d0a3ececd325d08779f41e5520a957d0\", \"body_seconds\": 4908.376948988, \"build_status\": \"built\", \"clips\": 69, \"manifest_sha256\": \"5bb30a64d25a305e9db2fe7ce8f766ab642aefb3117fae015635004fae3a904a\", \"pilot\": false, \"reused_t2_body_caches\": 69, \"sha256sums_sha256\": \"8e436d2f6520d6c041abff5cd2d0e97cff8de7b648eaa2dc8f4a92116caba077\", \"status\": \"verified\"}"
    },
    {
      "job_id": "20261201T181303Z_b71e2fc5905c_i3113-prepush-offline-place",
      "name": "i3113-prepush-offline-place",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2157.824,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 285 passed in 302.04s (0:05:02) ========================\nPre-push pytest exited 0 in 308.09s"
    }
  ]
}
