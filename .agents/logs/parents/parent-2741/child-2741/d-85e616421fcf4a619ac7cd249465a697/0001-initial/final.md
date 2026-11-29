Meiji-4cam `video_000` の全69クリップ×4視点について、`ball_detection` と現行 `ball_points` の再生を共有GPUキューに登録しました。既定の ConvNeXt T8 を使い、重みの SHA-256 `37f4c59aead00062829280ad591b3874886978891104a290f704a2c33c3c1b36` と `pipeline.yaml` の設定を固定しました。現在は `half` 枠で先行ジョブの終了待ちです。

- **分割**　multiview-v3〜v5と #2600 の seed 42、47/11/11 が一致しました。276本の映像ハッシュと元フレーム範囲を照合し、重複区間は0件でした。分割をまたいで同じ得点状態が現れた箇所は、デュース中の別ポイントでした。testは #2600 で採点済みです。
- **外部2D参照**　別AIツール由来の初版69件と、映像・4視点の3D整合で修正した rev1 の3件を照合しました。採用版は `clip_012/015/026` に rev1 を使います。初版の生成モデル名と実行IDは未確認です。
- **検出器の学習**　i935の保存メタデータは Meiji-3cam を示し、4camとの映像SHA-256一致は0件でした。4camの最も早いコンテナ作成時刻も、混合FT終了の39日以上後でした。初期重み ft-e13 の学習・選定は TrackNet でした。
- **目視subset**　再生前に seed 42 と抽出コードをコミットしました。val/testそれぞれ300 camera-frameを4層×75件で抽出し、匿名化した候補印、全体縮小、拡大、前後2フレームを使うシート仕様を固定しました。

出力先は `[local path]` です。CPU監査の成果物は [入力manifest]([local path]) と [学習・注釈来歴]([local path]) に保存しました。

`codex/parent-2741-issue-2741-data` に push 済みです。抽出規則の固定は `b082e637b029eb5e2d26b47db38cb94e8f36ea26`、来歴監査を含むHEADは `016bb6e140531ef6a2c0e116b50445a74d5caee9` です。pytestは11件成功し、Ruff・mypy・knowledge検査も通過しました。記録PR、全検出artifactのハッシュ照合、GPU実測、候補診断、subset生成と目視はGPU完了後に行います。[Knowledge library CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46222769874)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8204076044662224748_2026-11-29T03-45-55-337775251Z_2160341_i2741-meiji4-ball-evidence.job"]}}