親Issue #3538 の子Issue #3680（`3538-player-stats-and-names`：全統計のプレイヤー別化と選手表示名のローカルDB管理・API連携）を実装し、`Closes #3680` を付けた ready PR を作成してください。

### 人間からの実画面フィードバック（2026-12-06）
1. **すべての統計をプレイヤーごとに見られるようにしてほしい**（ペアA/B 単位だけでなく、4選手それぞれごとに統計を切り替え・比較して見られるようにする）。
2. **選手の実名を表示できるようにしてほしい**。
   - **重要（個人情報保護の絶対ルール）**: 実選手名・個人情報は **Git（コード・テスト・PR本文・ドキュメント・fixture）に一切コミットしないこと**。テストでは必ず架空のダミー名（例: `選手1`, `Player Alpha` 等）だけを使うこと。
   - 実名はローカル DB に管理 CLI で登録し、API 経由で画面へ返す仕組みを作ること（マージ後、親がローカル V6 DB へ実名を登録する）。

### 実装要件

#### 1. 選手表示名のローカルDB管理・API連携（個人情報保護準拠）
- `tennis_web` スキーマに選手表示名テーブル（例: `tennis_web.player_profiles`：`global_player_id` をキーに `display_name` 等を保持）と Alembic migration を追加する（`init-reader.sql` / `init-auth.sql` の権限付与も漏れなく更新）。
- 管理 CLI（`src/tennis_web/backend/admin`）に選手表示名の設定・一覧・削除コマンドを追加する（例: `set-player-name <global_player_id> <display_name>`, `list-player-names`）。
- Backend API の `MatchSummary`, `MatchDetail`, `ServeAnalysis`, `PositionAnalysis`, `ShotAnalysis` 等の選手情報に `displayName`（未登録時は既存の `player_01` 等の識別子表示）を返し、OpenAPI (`openapi.json`) と生成 TypeScript 型を再生成する。
- Frontend の全画面（まとめ・コート・ショット・ゾーン・サーブ・ポジショニング・ポイント・サイドバー等）で、`player_01` 等の生IDではなく API の `displayName` を表示する。

#### 2. 全統計のプレイヤー別化（analytics + backend + frontend）
- 現在 V6 DB の `metric_snapshots` には `subject_type="player"` で2,160行（`serve.first_in_rate`, `serve.ace_rate`, `return.*`, `conditional.*`, `shot.type_share` 等）がある一方、以下は現状 `team` のみに生成されている：
  - サーブ: `serve.course_share`, `serve.mean_speed`, `serve.type_share`
  - ショット・コート幾何: `shot.mean_contact_height`, `shot.mean_speed`, `shot.miss_rate`, `shot.net_error_rate`, `shot.out_both_rate`, `shot.out_long_rate`, `shot.out_wide_rate`
  - ポジショニング: `position.zone_share`
  - ポイント系で選手帰属可能なもの（例: 選手ごとの失点内訳 `point.terminal_cause_count` 等、最終打球者/当事者選手に帰属できる指標）
- 選手に帰属できる指標はすべて `analytics/statistics.py` で `subject_type="player"`（4選手それぞれ）でも生成するように拡張する（ダブルスのゲーム獲得率・ブレークポイント率など本質的にペア/チーム単位の指標はチーム統計として維持しつつ、個人帰属可能な統計をすべて選手別でも出力する）。厳格 `evidence` と実用スカラー（`practical.v1`）の両方を維持すること。
- Backend API で、選手別の指標セル（`playerMetrics` 等）および選手別のサーブ・ショット・ゾーン・ポジショニング統計を返すようにする。
- Frontend 全画面（まとめ・コート・ショット・ゾーン・サーブ・ポジショニング）で、対象を **ペア（チームA/B）または各選手（4選手の表示名）** で切り替えて（または選手別に並べて）全統計を閲覧・比較できるようにする。主表示は親合意通り1スカラー値＋詳細折りたたみとする。

### 完了条件
- 実選手名を一切リポジトリに含めないこと（ダミー名のみ）。
- Python テスト（analytics 選手別集計、backend API、admin CLI、migration、OpenAPI 整合）、frontend 単体テスト、Playwright、lint、型検査、API・デモ両構成ビルド、pre-commit、prepush をすべて通過させること。
- ready PR（対象子Issueを `Closes #<番号>`）を作成し、ブランチ名・PR URL・HEAD SHA・検証結果（V6 DB での選手別セル件数増分含む）を `final.md` に報告すること。
