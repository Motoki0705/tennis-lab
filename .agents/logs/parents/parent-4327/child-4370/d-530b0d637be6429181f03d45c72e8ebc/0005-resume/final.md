4モデルの固定 pilot が完了し、各7,168件の生成・token entropy・採点を Drive と照合しました。全 val（1,267問 × N=64 × 4モデル）を A100 1台で順に評価する点推定は **31.46時間**、出力長と処理速度を変えた感度範囲は **22.58〜44.08時間**です。キュー待ちと Drive 同期は別途掛かります。

工程別の実測、全6指標と補助指標、層別の外挿を knowledge に記録しました。4303を実行上限で計上しても、今回の GPU 枠は計7時間10分02秒で8時間以内です。[子Issueの結果記録](https://github.com/Motoki0705/tennis-lab/issues/4370#issuecomment-7628866509)

最終 HEAD で pre-commit、knowledge 964ノード、再現スクリプト参照771件の検証が通過しました。周辺テストと push 前の規約テストを独立ジョブに引き渡しました。合格後に push し、ready の PR を作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T172603Z_6936b41db0b6_rl-readiness-4370-final"]},"pr":null,"head":"589f064927722b202a101d63bc968a24539cf14f","verification":[{"status":"passed","summary":"LSF 4302・4303で4モデル各7,168件の3工程を完了し、Drive成果物と全112問の入力digestを照合"},{"status":"passed","summary":"4モデルの採点要約のSHA-256と12ケースの外挿計算を再照合"},{"status":"passed","summary":"最終HEADのpre-commit、knowledge 964ノード、再現スクリプト参照771件を検証"}]}