[#3767](https://github.com/Motoki0705/tennis-lab/pull/3767) の修正を `83c31cce836752028f30fddde12efd8e07765162` にコミットしました。公開時は対象親のナビゲーションと親一覧だけを生成し、一時 Git index で公開コミットを作ります。定期回収は120秒で処理中の親を中断し、処理段階・親番号・未確認件数を照会に残します。

実データの写しを使った予備計測では、定常回収は約1.3秒で全92親を確認しました。#3700 の対象限定回収は約40秒で判断ログ421件を保存し、引継ぎ時の公開処理は約44秒で424件を保存しました。これらはコミット前の計測です。

最終コミットで回帰テスト、push前の規約テスト、全親回収・定常回収・対象限定回収・引継ぎCLIの計測を起動しました。結果を確認してから同じPRへpushします。本番unitでの確認はマージ後に残ります。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T135547Z_774ee67aa552_3755-decisions-regression","20261207T135547Z_762c7a33b6cb_prepush","20261207T135547Z_80d30f460145_3755-confirm-sweep","20261207T135547Z_4a8ff0c9b6a5_3755-confirm-steady","20261207T135547Z_b383e38e3026_3755-confirm-normal","20261207T135547Z_78c30307f00d_3755-confirm-target"]},"pr":null,"head":"83c31cce836752028f30fddde12efd8e07765162","verification":[{"status":"passed","summary":"所有者確認、Git indexからの復旧、旧ナビゲーション互換、改変拒否、残件キャッシュ、処理中の時間上限の短時間検証31件"},{"status":"passed","summary":"pre-commitのruffとmypy、systemd-analyze verify、origin/mainおよび#3743作業ブランチとの競合照合"},{"status":"not_run","summary":"最終コミットの回帰・規約テストおよび実データの写しでの計測は独立jobの結果待ち"}]}