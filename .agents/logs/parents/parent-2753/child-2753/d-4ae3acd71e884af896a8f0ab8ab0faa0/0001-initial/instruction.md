# 担当: #2753 ポイント終了原因・勝者のルール推定とスコア連鎖復元（worker名 primary、統合担当）

Issue #2753 の親（Claude Code）からの依頼。Issue本文の「1〜3」と Acceptance checklist が要件の正本。下に人間との合意で確定した範囲と親の設計方針を書く。

## 人間の決定（2026-11-29）

- 1研究サイクルで止める: ルール／状態機械の基準、スコア連鎖、(A)(B)の評価、誤りの分析を報告して止める。学習モデル・VLMの比較はしない（結果を見て人間が決める）。
- 音声・OCRは今回使わない。(C)は対象外（映像に得点表示は無い。#2543の文字起こしは人手作成で、推論入力に使うと正解の漏れになる）。
- 終了原因GTは別担当（worker gt）がAI下書き＋人間確認で作る。**あなたはGTファイルを読まない・作らない**。GTは確定後に親が次のターンで渡す。

## データの事実（親が確認済み）

- `data/tennis_multiview/processed/meiji_4cam/projects.json`: video_000 の69 clip、全件 `confirmed`。winner・server・before（clip_000 が anchor、以降 chain）あり。`rules: soft_tennis, match_games 9`, `first_server A`, sides A=中村貝瀬 / B=藤崎中家。0-0から試合終了（B 5-4、ファイナルゲーム 5-7）まで連続。note は全件空。
- V4 `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v4`: 620採用イベント（13 subtype）、固定split 47/11/11（manifest の `splits`）。in-point イベント列の最後は bounce 47・net_fault 20・volley 2。clip_026 は serve が2回現れる（replay相当か要確認）。
- 既存資産: `src/utils/tennis_scoring`（ScoreCount・advance_point・match_over・ソフトテニス規則）、`src/tennis_scene/clip_studio/score_chain.py`、`src/tennis_scene/analytics/ingest/score_adapter.py`（confirmed scoreの連鎖・anchor・match_point_key）、`ingest/terminal_cause.py`（net_error/double_fault の保守的導出）、`analytics/geometry_v4.py`（S4: FlightArc・着地・line_margin・ネット通過）、`analytics/hitter*.py`（S2 打者ルール）、PostgreSQL の分析DBとAlembic（`analytics/db`）。**重複実装せず再利用し、必要ならリファクタリングして共通化する。**
- 共有 `.venv` には sqlalchemy/alembic が無い。worktree の venv で `uv sync --locked --no-group gpu --group cpu` 相当を用意し、DBは README の docker compose で立てる。

## 作るもの

1. **ポイント終了推定（ルール／状態機械）**: 入力モードを2つ持つ。
   - `oracle_v4`: V4の人手イベント（種類・時刻・court_side・status）＋V4 3Dボール＋S4幾何。
   - `auto_events`: 既存の自動イベント（V3系 shot/bounce/net の rule/refiner。`src/tennis_scene/pipeline/components/event_detection.py` 等）＋3D＋幾何。V4に保存済みの自動イベントが無ければ既存コードで69 clipに対して生成し、生成条件を記録する。GPUが要るならtraining queue（親が稼働確認済み、`add` のみ。workerの start/serve 禁止）、1分以上のCPU処理は `parent.local_jobs`。
   - 出力（ポイントごと）: サーブ試行（1st/2nd/let、faultの物理原因は別列）、終了原因（`metrics.py` の `TerminalCause` 語彙で排他、unknown可）、勝者側（clip内 ±Y）、team A/B（サーブ側と、スコア状態から決まるserverで対応付け）、終端時刻、根拠event、確信度と保留理由。**次shotが無いことだけでwinnerを確定しない。** ライン際の不確かさ・追跡欠損・途中切れは明示的に保留する（静かなフォールバック禁止）。
2. **スコア連鎖復元**: ポイント列＋勝者（GT または推定）＋初期score/アンカー＋規則から score before/after、game/match状態、server を出す。勝者未確定・矛盾（例: 観測したサーブ側と連鎖上のserverの不整合、試合終了後のポイント）では停止し、確認済みアンカーで再開する。アンカー方針を少なくとも (P0) 初期anchorのみ、(P1) 各ゲーム開始時に確認済みscoreで再anchor、(P2) 停止直後の次ポイントで確認済みscoreを与えて再開、の3つで比較できるようにする。入出力契約と停止・再開条件をテストで固定する。
3. **保存と照合**: 推定結果（ポイント推定・スコア状態推定）を手動確定値とは別のテーブル（Alembic revision を追加）に、推定器版・入力モード・入力hash・出典付きで保存し、既存 `points` 等の手動記録と共通 point ID（clip・point_key・match_point_key）で照合・exportできるようにする。手動確定値は上書きしない。
4. **評価ハーネス**: 
   - 終了推定: 原因別F1、勝者側正解率、終端時刻誤差、誤確定率（保留せずに外した率）、coverage を split別・全体・入力モード別に。勝者は projects.json の confirmed winner と照合できる（これは今すぐ使える独立GT）。終了原因・終端時刻のGTは後で渡す `tennis_point_outcome_gt` v1 ファイル（形式は下）を読む口を作り、ローダーと検証をテストする。
   - スコア連鎖: (A) 正解勝者＋確認済み初期score、(B) 推定勝者（oracle_v4 / auto_events）を分けて、point単位winner accuracy、before/after完全一致率、game/match境界、連鎖誤差長、アンカー回復率、unknown率をアンカー方針別に。
   - 誤判定の種類の一覧（point単位の表）を出す。
5. module README（実装の要約・入出力契約・コマンド）とテスト。置き場所は既存 `src/tennis_scene/analytics/` 配下の新しいサブパッケージを想定するが、README の配置方針を読んで決めてよい。

## 評価の手順（リークを防ぐ）

- 推定器の閾値・規則は **train/val の clip だけ**で決める。決めたら規則版を commit で固定し、そのあとで test と全体を1回だけ評価する。test の結果を見てから規則を変えない（変えたら新しい規則版として記録し、親に報告する）。
- このターンでは終了原因GTを使わず、勝者正解（projects.json）で train/val を調整する。

## 終了原因GTファイルの形式（読む口だけ作る）

置き場所: `data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/`（メインcheckoutと同じ実体のdata配下。gitには入れない）。

- `terminal_cause_gt.draft.v1.json` — AI下書き（人間確認前）
- `terminal_cause_gt.v1.json` — 人間確認を反映した確定版。確定後は不変。SHA-256を評価コードの既定値とknowledgeに固定する。

```json
{
  "schema": "tennis_point_outcome_gt",
  "version": 1,
  "dataset_id": "meiji_4cam",
  "video_id": "video_000",
  "inputs": {"v4_manifest_sha256": "<V4 manifest.json の SHA-256>", "projects_sha256": "<projects.json の SHA-256>"},
  "protocol": "knowledge/runs/run-i2753-terminal-cause-gt/README.md",
  "points": [
    {
      "clip_id": "video_000/clip_000",
      "point_key": "<score_adapter が与える clip内 point_key>",
      "match_point_key": "<score_adapter が与える試合内 point key。未解決なら null>",
      "terminal_cause": "net_error | out_long | out_wide | out_both | double_fault | unreturned | other | unknown",
      "cause_detail": "unreturned: serve_ace | rally_untouched。other: body_hit | double_hit | net_touch | serve_volleyed_before_bounce | failed_to_clear_no_net | interference | <その他の規約内コード>。その他の原因では null",
      "undetermined_reason": "terminal_cause=unknown のときだけ必須（例 view_occluded, clip_truncated）。それ以外は null",
      "deciding_contact_event_id": "得点を決めた最後のラケット接触（エラーした側の接触、またはunreturnedでは決めた側の接触）のV4 source_event_id。double_fault は2本目サーブのevent。無ければ null",
      "deciding_contact_side": "1 | -1 | null（V4のclip内コート側 ±Y）",
      "winner_side": "1 | -1（ポイントを取ったチームの、このclip内でのコート側 ±Y）",
      "winner_team": "A | B（projects.json の winner と一致すること）",
      "terminal_event_id": "ポイントが決まったイベントのV4 source_event_id（規約で定義。例: net_error→net_fault、アウト→最後の打球後の最初のバウンド、unreturned→規約で定めたバウンド）",
      "terminal_frame": 0,
      "terminal_time_s": 0.0,
      "serve_attempts": [
        {"serve_number": 1, "replay_index": 0, "result": "in | fault | let | unknown", "fault_cause": "net | long | wide | long_wide | other | null", "source_event_id": "<V4 serve event id か null>"}
      ],
      "confidence": "high | low",
      "rationale": "判断の根拠（見たカメラ・時刻、勝者との整合）",
      "evidence": {"cameras": ["cam0"], "frames": [0]},
      "provenance": "ai_draft | human_reviewed | human_corrected",
      "reviewer": "ai:<model> | human:<reviewer-id>",
      "winner_consistency": "consistent | conflict"
    }
  ]
}
```

- `terminal_cause` は既存 `src/tennis_scene/analytics/metrics.py` の `TerminalCause` と同じ語彙で、1ポイント1原因（排他）。サーブfaultの物理的原因は `serve_attempts[].fault_cause` に置き、終了原因と混ぜない。
- 69 clip すべてに1行を置く（同一ポイントの重複clipがあれば `match_point_key` を共有し、規約で扱いを明記する）。
- UE/FE（forced/unforced）はこのGTに含めない。


## 並行作業との調整

- #2756（Tennis Scene構造整理、別の親が担当）が `pipeline/` を分割中で、Phase 5 で `analytics/` の依存境界検査とREADMEを仕上げる予定。`pipeline/` の既存ファイルの移動・大きな改変は避け、`analytics/` では新サブパッケージ・新migration・READMEの追記に留める。衝突しそうなら親に返す。
- #2748 Phase 2（S3 point/attempt対応、S5 手動終了原因の結合）は未着手。手動値のテーブル・契約は変えない。

## 受け渡し

1. 実装・テスト（PostgreSQL結合テストを含む）・pre-commit を通し、ready PR（`Refs #2753`。closing は書かない。最終評価と記録の後に閉じる）を作って push する。PR本文は日本語で、受入条件ごとの証拠、テストの増分、train/valでの暫定結果（勝者正解率・coverage・(A)の一致率）、未実施事項を書く。
2. 最終メッセージに PR番号・完全なHEAD・検証結果、train/val での規則の決め方と暫定結果、`auto_events` の入手方法、親の判断が必要な点を書き、PR CI完了前に `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}` で終える。test split の評価と GT を使う最終評価は次のターンで依頼する。
