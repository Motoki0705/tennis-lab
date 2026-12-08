B00の撮影キャッシュ429視点とmeiji-iaのSDS環境を準備しました。本番の静的3DGSとMPMは手元のキューに投入済みです。記録を [Draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233) に反映しました。

- **撮影キャッシュ** — RGB48枚を再利用し、381枚を描画しました。429視点すべての深度を共通PLYから再計算し、meiji-iaで860ファイルのSHA-256を照合しました。手元GPU占有は今回237.065秒、終了済み分の累計は **0.63959 GPU時間** です。
- **meiji-ia** — 固定CogVideoX-2Bとnative `sm_80` の拡張2本を検証しました。TaichiのGLIBC要件で止まった初回CPUジョブは、SDSの実行入口を検査する構成で再実行し、完了しました。実機はA100 80 GB PCIeで、40 GiBの想定に合わせて計測時のTorch上限を39 GiBに設定しました。A100のGPU消費は **0時間** です。
- **待機対象** — 3DGSの30,000反復を6件に分け、雨・霧各500 tickのMPMを後続に登録しました。最後のMPM終了後に入力を照合し、A100で9フレーム・720×480を各3更新計測します。本番SDS、32視点QA、1,024枚生成、強度集計、総残費用は未確定です。 [計測・SHA・全ジョブID](https://github.com/Motoki0705/tennis-lab/blob/741525e789529c08a328f7384ec90be233c45475/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

`codex/parent-2710-issue-2710-w2` のHEADは `741525e789529c08a328f7384ec90be233c45475`。CPU契約13件（追加1件）、pre-commit、push前の規約テスト113件が通過しました。CIとKnowledge libraryは起動済みです。PRラベル付与は起動に失敗しました。 [SDS固定commit `121dd332e68f4f4a9e4506edcc2a42bcf09df194`](https://github.com/Motoki0705/let-it-snow/commit/121dd332e68f4f4a9e4506edcc2a42bcf09df194) · [ローカル静的学習固定commit `924f6bc572766119c924e604c84a3b6300ad608b`](https://github.com/Motoki0705/let-it-snow/commit/924f6bc572766119c924e604c84a3b6300ad608b)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203611458350058342_2026-12-04T12-49-01-649941657Z_1150743_i2710-w2-b00-mpm-500-fog.job"]}}