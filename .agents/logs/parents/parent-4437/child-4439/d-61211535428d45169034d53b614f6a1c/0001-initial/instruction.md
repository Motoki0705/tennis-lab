## Issueにない文脈（親が2026-12-12に確認した事実）

- データの実体はE:側 `[local path]` にある。`data/ball_detection/` 配下に現行の各storeがある。
- `ball-mix-v2`（1,300 clip）・`ball-mix-v2-existing500-20261015`（1,800 clip）・`ball-mix-v2-existing500-720p-20261018`（1,800 clip）の `shards/clip-*.bin` は、同じinodeを指すハードリンクで共有されている（v2と1015で1,300件、1015と720pで1,330件が共有）。720p版で新しく作られた470 clipは、1080pを720pへ作り直したもの（`provenance/resized/`）。注釈は各storeの `index.npz` にコピーとして入っている。
- 720p storeの `metadata.json` の `clips[].annotation_path` は `[local path]` を指す。E:側で照合すると、Webは1,534中1,034件が見つかり、抜き取った200件のハッシュは一致した。Web 500件（`outputs/chat_annotation/expansion_20261012/annotated/`）、TrackNet 95件（`data/tennis/tracknet/game*[local path]`）、Meiji 171件（`data/tennis_multivew/processed/meiji_3cam/...`）は見つからなかった。Driveは未確認。
- `meiji-active-ball-v3-20261113/frames/` の123 clipは、720p storeのMeiji 171 clipのうち123件と、元のv2注釈のハッシュとframe数で1対1に対応する。点の種類の件数（observed 53,141・interpolated 840・occlusion_estimated 353・unresolved 9,206）は両者で同一で、v3への移行は形式の変換だけだった。残り48 clipはvideo_001・video_002の各24 clip。
- Meiji 3cam（上記123 clip）は全frameに点がちょうど1つあり、球のないframeが0件。Meiji 4camの外部AI注釈も184,912 camera-frame全部に点がある（observed 124,268・estimated 48,124・candidate_supported 6,320・interpolated 6,200）。
- `src/tasks/event_vlm/web_events` はWeb clipの画像を `ball-mix-v2` から読む（元のMP4が見つからなかったため。#3136の経緯）。`src/tasks/person_tracking/review` は `ball-mix-v2-player-pose-v1` を読む。
- 親が現状整理に使った集計スクリプトは `[local path]`（一時領域。消えている可能性がある）。

## 成果物の扱い

設計書は最終報告として返す。親が受け取って内容を確認し、#4439へコメントとして投稿する。
