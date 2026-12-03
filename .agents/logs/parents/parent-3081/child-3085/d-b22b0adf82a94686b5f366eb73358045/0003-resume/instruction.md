2026-12-01 の保守で WSL を停止・再起動した（22:41 JST）。WSL内のプロセスと [local path] は消えたが、このworktreeとブランチ（HEAD 2741ea7182b1b9ac8eeb204b0e2831af78703d5c、未push）は残っている。VPNは再接続済みで、親が `ssh -o BatchMode=yes meiji-ia` の接続を確認した。D: の空きは約219GiB。

push前の規約テストのジョブ `20261201T083556Z_0dd81df3d79b_meiji-ia-prepush` は exit 0（116 passed）で完了している（`[local path]` の completion.json を確認すること）。HEADがそのジョブの対象と同じなら再実行は不要。

止まっていたところから続ける: サーバー上の試験用ルート（`rebuild-test.*`、`meiji-env-probe.*`、`pod.*` など、通常の作業ルート以外）の片付け、push、通常ルートの origin の GitHub への切替、ready PR の作成。
