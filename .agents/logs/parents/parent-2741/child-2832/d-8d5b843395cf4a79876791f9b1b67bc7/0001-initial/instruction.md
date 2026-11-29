# #2832 引継ぎ: 検出証拠の生成・来歴監査・AI目視監査subset

親 #2741 は単独Issueから親Issueへ移行した。検出証拠・来歴監査・AI目視監査subsetは子 #2832 になった。#2832 の本文（目的・範囲・Acceptance checklist）を読む。

前任の担当（#2741の自己作業）が branch `codex/parent-2741-issue-2741-data` で1ターン目を終えた。担当ごとに専用branchが要るため、このworktreeのbranchは前任のHEAD `016bb6e140531ef6a2c0e116b50445a74d5caee9` から作ってある。前任の出力先（下の報告にある絶対パス）は前任のworktreeの外にあり、そのまま読める。GPU jobもその出力先へ書く。前任の追跡はGPU jobの待機中に親が止めたが、GPU job自体は共有queueで実行を続けている。前任の最終報告を末尾に引用する。

## このターン

1. worktreeの状態（抽出規則のcommit `b082e637b029eb5e2d26b47db38cb94e8f36ea26`）と、出力先・queue job `0-8204076044662224748_2026-11-29T03-45-55-337775251Z_2160341_i2741-meiji4-ball-evidence.job` の状態を確かめる。queue workerは起動しない。
2. jobが実行中なら、同じjob IDを `kind: "queue"` で宣言して終える。終了済みなら、下の「GPU job完了後」に進む。jobが失敗していたら原因を調べ、直せるなら修正して投入し直し、新しいjob IDで待機を宣言する。

## GPU job完了後

1. **検出証拠の完全性**: 69clip×4cam、frame数、artifactのhash、GPU所要時間・ピークRAM/VRAM。
2. **NMS先頭とargmaxの一致監査**: 全camera-frameで、不一致の件数と出自を集計する。
3. **valの候補診断**: 外部2D参照（status別、observedが主）に対する候補recall@1/@8、raw誤検出のうちtop-8に正解が残る割合、正解候補が無い例の割合、currentの誤棄却とLOESSによる変位。一致幅・gross error（FHD相当20px、対角長比で換算）は、評価基盤の子 #2831（PR #2828、branch `codex/parent-2741-issue-2741-eval`）が固定した規約と同じにする。規約が異なる値を自前で作らない。
4. **監査subsetの生成**: commit `b082e637` で固定した規則（seed 42、val/test各300 camera-frame、4層×75件）どおりに生成し、生成物のhashを記録する。規則を変えない。
5. **AI目視監査**: 固定した目視シート（出自を隠して順序を混ぜた候補印、全体縮小、拡大、前後2frame）を見て、各camera-frameについて「どの印が球か／別の位置（座標）[local path]」を記録する。比較方式（C・W・G）の出力は生成も閲覧もしない（primary担当のbranch `codex/parent-2741-issue-2741-primary` のselectorを実行しない）。ラベルは #2831 のREADMEにある監査ラベルの入力形式で保存する。作業量が大きいので、valとtestを分け、進んだ分をcommitしながら進めてよい。
6. **記録**: 実験・監査の記録と、run同梱の再現スクリプトを記録専用PRにまとめ、`Closes #2832` を書く。PR本文に `## 実行証拠` を置く（[ナレッジ記録PRの作成](.agents/skills/parent-session/references/workers.md#ナレッジ記録prの作成)）。`src/` やテストの変更が要るなら、記録PRとは分けて親へ理由を返す。

## 受け渡し

記録PRの番号・完全なHEAD・診断の要約（recall@1/@8、正解候補が無い割合）・監査の件数内訳を報告して `state: "done"` を返す。

## 前任の最終報告（引用）

> Meiji-4cam `video_000` の全69クリップ×4視点について、`ball_detection` と現行 `ball_points` の再生を共有GPUキューに登録しました。既定の ConvNeXt T8 を使い、重みの SHA-256 `37f4c59aead00062829280ad591b3874886978891104a290f704a2c33c3c1b36` と `pipeline.yaml` の設定を固定しました。現在は `half` 枠で先行ジョブの終了待ちです。
> 
> - **分割**　multiview-v3〜v5と #2600 の seed 42、47/11/11 が一致しました。276本の映像ハッシュと元フレーム範囲を照合し、重複区間は0件でした。分割をまたいで同じ得点状態が現れた箇所は、デュース中の別ポイントでした。testは #2600 で採点済みです。
> - **外部2D参照**　別AIツール由来の初版69件と、映像・4視点の3D整合で修正した rev1 の3件を照合しました。採用版は `clip_012/015/026` に rev1 を使います。初版の生成モデル名と実行IDは未確認です。
> - **検出器の学習**　i935の保存メタデータは Meiji-3cam を示し、4camとの映像SHA-256一致は0件でした。4camの最も早いコンテナ作成時刻も、混合FT終了の39日以上後でした。初期重み ft-e13 の学習・選定は TrackNet でした。
> - **目視subset**　再生前に seed 42 と抽出コードをコミットしました。val/testそれぞれ300 camera-frameを4層×75件で抽出し、匿名化した候補印、全体縮小、拡大、前後2フレームを使うシート仕様を固定しました。
> 
> 出力先は `[local path]` です。CPU監査の成果物は [入力manifest]([local path]) と [学習・注釈来歴]([local path]) に保存しました。
> 
> `codex/parent-2741-issue-2741-data` に push 済みです。抽出規則の固定は `b082e637b029eb5e2d26b47db38cb94e8f36ea26`、来歴監査を含むHEADは `016bb6e140531ef6a2c0e116b50445a74d5caee9` です。pytestは11件成功し、Ruff・mypy・knowledge検査も通過しました。記録PR、全検出artifactのハッシュ照合、GPU実測、候補診断、subset生成と目視はGPU完了後に行います。[Knowledge library CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46222769874)
> 
