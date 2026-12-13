PR #4651（#4570）が main に入りました（merge commit ec83ee1a474fa8f3b5d50d35aa17fdeecc33976d）。PR #4643 に最新の main を取り込んで、統合を仕上げてください。

**分担の変更（[親の判断](https://github.com/Motoki0705/tennis-lab/issues/4571#issuecomment-7667441539)）**: 正式レビューの B5 に対応するため、#4643 の ba306188d にあった次の部分は #4651 に移り、すでに main に入っています。
- `src/tasks/ball_detection/visualization/review/players/` の実装・README・テスト（人物枠のみの raw 描画を含む）
- `CameraClip.shard_sha256`
- `PlayerPoseStore` と、画像・raw・採用結果の読込検査。現行の pose 公開と person_tracking が使う1引数 API を残すため、`src/tasks/player_detection/annotation/pose/reader.py` に分けて置かれている
- 統計の pose 読込の `PlayerPoseStore` への切替と、`ApprovedPoses` の削除（以前 #4643 に頼んでいた作業は完了済み）

**#4643 で行うこと**
1. main を取り込み、移った部分の重複をなくす。main 側の実装と #4643 の版が違う箇所は、main（正式レビュー済み）を基準にする。#4643 の版にしかない必要な修正があれば、理由を PR に書いて残す。
2. pose の公開・person_tracking など、残る利用箇所を新しい reader（出自ごとの dataset に結ばれた manifest）へ切り替え、旧 store に結ばれた1引数の API と旧 pose 読込を削除する。pose を読む reader が1つになるようにする。
3. #4643 の残りの範囲（pose の移行・書込み CLI、Web events、event_vlm、person_tracking）を最新の main の上で仕上げる。
4. 検証: 関連テスト、pre-commit、push 前の規約テスト、登録済みの pose データ（Web 293・TrackNet 93・Meiji 3cam 115、計501 clip・224,362 frame）と Web events（1,034 clip・705,950 frame）の照合（読み取り専用）、全体 CI の比較（同時期の main と比べて PR 固有の失敗0件。収集エラー・PostgreSQL を含む）。main には person_tracking の setup エラー8件と event_vlm の収集エラーが既にあるので、比較で区別すること。
5. push したターンでは wait を報告しない。CI を待つときは、push の後に一度報告を返し、次のターンで wait を報告する。

完了したら、親が正式レビューを依頼します。
