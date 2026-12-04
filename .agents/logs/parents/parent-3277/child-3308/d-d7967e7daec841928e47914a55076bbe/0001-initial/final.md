`origin/main` を取り込み、記録ブランチ `codex/research-meiji-player-gap-heading` に push しました。完全 HEAD は `6a87bb95dd4d643e623aa1cedfcb0d6eaaf948e2` です。GitHub 上で元の本文と draft 状態を確認しました。 [PR #3309](https://github.com/Motoki0705/tennis-lab/pull/3309)

- `run-i3277-gvhmr-local-refit-g90f45` — E014 の採用、E015 の独立再現、最終test 11 clip の `eligible=true` を記録しました。消失は57→24区間。向きの主指標は非劣性で、E008 への向きの上積みは弱い参照と映像で確認された範囲です。
- `run-i3277-single-view-exclusion-refit` — E003 は規則上適格でしたが、回収した4行で前後の向きと90°以上食い違い、親の品質確認で不採用でした。
- `run-i3277-gvhmr-boundary-joint-fit` — E004 は既存の mesh 6行を新たに失い、向きと新規固定点欠測の非劣性を満たしませんでした。
- `run-i3277-reference-signed-heading-flip` — E012 は180°反転の仮計算と映像照合を記録しました。参照自体が誤った4行も仮計算では改善に数えられ、参照に合わせる方式は不採用でした。
- `run-i3277-gvhmr-yaw-penalty` — E013 は区間全体に罰則を掛けた3設定すべてが不適格でした。

`summary.md` に G90F45 の取り込み判断を反映しました。再投影 P95 は採点基準比 −0.00763 px、E008 との直接比較 −0.01310 px と、比較条件を明記しました。既存の研究記録は merge 前とバイト一致しています。

`kg_validate.py --check-summary --base-ref origin/main` は861ノードでエラー・警告ともに0件。`kg_repro_paths.py` も通過しました。最終test は保存済みの採点 JSON、事前登録、receipt と出力一覧で照合し、NPZ 33本分の記録 SHA-256 が一致しました。pre-commit は対象ファイルなしで終了し、push 後の `Knowledge library` CI は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}