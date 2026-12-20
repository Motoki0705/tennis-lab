未学習 M2 の初回 GPU 投入が受理されました。LSF **4651**、run `20261220T084404Z-3b70` です。確認時点では順番待ちで、GPU 実行時間は0秒、上限は177分です。

[PR #4863](https://github.com/Motoki0705/tennis-lab/pull/4863) と同じコミットおよび生成条件を確認しました。VPN は `started: false` です。

終了後の成果物検証を独立ジョブに登録しました。再開後に実測時間から残予算を計算し、混合 SFT 3モデルの評価へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261220T084804Z_3a18bdb6a42a_i4854-collect-m2-4651"]},"pr":4863,"head":"71ad951fc06f76a3f0fb45652c91e6a6c3093956","verification":[{"status":"passed","summary":"M2初回投入の独立ジョブは終了値0。LSF 4651、run 20261220T084404Z-3b70の受理とDrive運用記録を確認"},{"status":"passed","summary":"サーバー側checkoutのHEAD、manifest、quarter、v1、seed 0、2問同時投入、実行上限177分を照合。VPN started=false"},{"status":"not_run","summary":"確認時点でLSF 4651はPEND、実行時間0秒。終了後の各20,288件とDrive成果物の検証を登録済み。残る3モデルの評価・比較・knowledge記録は未完了"}]}