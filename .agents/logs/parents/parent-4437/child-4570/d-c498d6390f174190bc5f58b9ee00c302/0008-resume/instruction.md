親の判断（2026-12-13）:

1. 許可します。`tests/unit/tasks/ball_detection/visualization/review/players/test_catalog.py::test_status_filter_and_raw_api_use_stable_clip_id` の1件に限り、#4570 で新しいレビュー境界に合わせて変更してよい。`src/tasks/ball_detection/visualization/review/players/` の実装と、同じファイル内の他のテストは変更しない。旧 store ID の互換処理も追加しない（方針どおり）。
   - 状態フィルタ・安定 ID・raw 表示・不正参照の拒否を確かめる検査は残すこと。
   - このテストファイルは #4643 が全面的に書き直しています。#4651 のマージ後に #4643 が main を取り込む際、#4643 側の版で置き換えるので、今回の変更は統合までのつなぎです。PR 本文にその旨を1行残してください。
2. event_vlm の収集エラーは main にもある既存の問題で、ball_detection の受入には関係しません。比較の判定は「PR 固有の失敗0件（収集エラーと PostgreSQL を含む）」とします。完全な coverage が取れない点は PR 本文に既存問題として記録すれば足ります。
3. 旧参照の3行（`scripts/prepare_data.py:40`、`visualization/presentation/temporal_heatmap.py:13,42`）は #4569（PR #4630）の担当のままでよい。
4. 修正後は、関連テスト・規約テスト・全体 CI の差分（同時期の main と比べ、PR 固有の失敗0件）を確認して報告してください。待ちが必要な場合、wait を報告するターンでは push しないこと（HEAD が変わると blocker_repair_failed になる）。
