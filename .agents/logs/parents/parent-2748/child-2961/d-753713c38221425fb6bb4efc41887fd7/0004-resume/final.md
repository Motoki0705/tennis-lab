CLIのパス検証を起動入口 `main` から直接呼ぶよう修正しました。前回は検証を補助関数に置いたため、監査がその関数を起動境界として検出していました。

対象CLIだけの監査では、登録どおり `main` が検出されました。未分割映像の単体テスト12件が4.35秒で通り、Ruffとmypyのpre-commitも通りました。リポジトリ全体で失敗した2件は再実行中です。修正は検証後にcommit・pushします。現在のpush済みHEADは `ed6374624b85715ae218f79cb77f60a3cf33adce` です。

試験区間9窓の人物・ボール観測は共有GPUキューで稼働中です。観測完了後にCPUでの追跡へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T060312Z_6160955ec661_i2961-cli-contract-audit-v2"]}}