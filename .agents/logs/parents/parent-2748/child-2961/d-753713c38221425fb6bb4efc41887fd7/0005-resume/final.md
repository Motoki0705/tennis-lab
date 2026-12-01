未分割映像CLIに入出力のパス検証を追加し、`codex/parent-2748-issue-2961-primary` にpushしました。完全HEADは `b4b4d06cc1261a5334d1a52c20c809a2d41b8d4d` です。

前回CIで失敗した監査2件は122.74秒で通過しました。単体テスト12件、Ruff、mypyも通過しています。同じHEADのCIは実行中です。[CI #46364126989](https://github.com/Motoki0705/tennis-lab/actions/runs/46364126989)

試験区間9窓の人物・ボール観測は共有GPUキューで実行中です。完了後に観測結果を照合し、CPUでの追跡へ進みます。試験区間のAuto評価と全長の見積もりは残っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203982222030126323_2026-11-30T05-49-37-969873676Z_653658_i2961-pilot-observations-v1.job"]}}