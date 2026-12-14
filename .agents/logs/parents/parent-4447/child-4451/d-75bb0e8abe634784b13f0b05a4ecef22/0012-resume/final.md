#4451 の学習は、LSF 4312・4350 で **1 epoch、20ラウンド、632更新**を完了しました。#4018 と同じ混合 train 5,047件を使い、出力上限は5,120 token、総文脈長は11,920 tokenです。試行のピーク VRAM は75,533 MiB、1 epoch の見積りは40.2時間、本学習の実行時間は合計25.1時間でした。[PR #4468](https://github.com/Motoki0705/tennis-lab/pull/4468)

R14 の checkpoint から、Adam の状態を初期化して step 449 に進みました。再開直後の KL は **0.00031381**、以降の最大は1.6040で、自動リセットは発生しませんでした。R20 の平均報酬は0.7966、打ち切り率は0%、思考終端率は99.11%でした。[学習ログ](https://drive.google.com/drive/folders/1a3hIqc-EryQC6u0aGQ8FEi4fjoykdyC6)

最終 LoRA と BF16 統合重みを読み込み、Drive 上の16ファイルの SHA-256 を再計算して全件一致を確認しました。評価 CLI に渡す統合ディレクトリの digest は `6e966005ac2b0b879eabef69cb8157bb98e8fe21e22c71bce1417db82a3da09f` です。[最終重みと全ラウンドの指標](https://drive.google.com/drive/folders/1ROoPT1hh8RZLt7MDFDag-zkxU_KJNknN)

実行コードは `9fd5d52b5867532a4f3bbb746091a2ef58bcb69d`。`main` を取り込んで学習記録を追加した最終 PR HEAD で、関連96件と push 前規約テスト276件が合格し、knowledge 検証はエラー・警告ともに0件でした。[knowledge ノード](https://github.com/Motoki0705/tennis-lab/blob/09cfd3d9177cac1a266c6a0de66470f5d17b06be/knowledge/nodes/event_vlm/000066-run-i4451-m2-thinking-grpo-5120-ep01.md)

vLLM 初期化時にメモリ確保の OOM 警告があり、該当する生成と更新はいずれも完了しました。4350 の終了値0と同期完了は Drive で確認済みです。SSH の名前解決エラーにより、`bjobs` の終端表示は未照合です。マージ後の照合は、続行指示を受けて `main` 上の knowledge ノードと重みの参照先を確認します。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4468,"head":"09cfd3d9177cac1a266c6a0de66470f5d17b06be","verification":[{"status":"passed","summary":"Drive の学習記録で20ラウンド・632更新と R15 初回 KL 0.00031381 を確認"},{"status":"passed","summary":"LoRA と BF16 統合重みを読み込み、Drive の16ファイルの SHA-256 が全件一致"},{"status":"passed","summary":"最終PR HEADで関連テスト96件、push前規約テスト276件、kg_validate.py --check-summary が合格"},{"status":"not_run","summary":"SSH の名前解決エラーにより bjobs の終端表示を未照合。Drive 運用記録で終了値0と同期完了を確認"}]}