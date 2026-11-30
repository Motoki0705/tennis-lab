# 担当: #2753 終了原因GTのAI下書きと人間確認パッケージ（worker名 gt）

Issue #2753 の親（Claude Code）からの依頼。あなたは評価用の正解ラベル（GT）を作る担当で、推定器の実装担当（worker primary）とは独立している。

## 背景と人間の決定（2026-11-29）

- 明治4カメラ `meiji_4cam/multiview-v4` の69 clip（ソフトテニス・ダブルス9ゲーム、1試合）は、`data/tennis_multiview/processed/meiji_4cam/projects.json` で勝者・server・before scoreが全件 `confirmed`。ただし終了原因の記録は無い（note欄は全件空）。
- 人間の決定: **終了原因GTは「AIが下書きし、疑わしい分だけ人間が確認」**。各点に出典（ai_draft / human_reviewed / human_corrected）を持たせる。
- 音声（`試合(1).m4a` / `試合(2).m4a`）と #2543 の文字起こしは今回使わない。

## このターンでやること

1. 判定規約を決めて `knowledge/runs/run-i2753-terminal-cause-gt/README.md` に書く（各原因の定義、`terminal_event_id`[local path]、サービスレット・1st fault・replay・途中切れ・二度打ち・ボディ・ネットタッチ・ダイレクト返球などソフトテニス特有の扱い、confidence=high/low の基準）。Issue #2753 本文「1. ポイント終了原因・勝者推定」の区別を満たすこと。
2. 69 clip すべてに下書きを付け、下の形式で `terminal_cause_gt.draft.v1.json` を書く。
3. low（疑わしい）とした点を人間が確認するためのローカル確認ページを作る。
4. 下書き作成と確認ページ生成のスクリプトは一度限りの作業コードなので `src/` に置かず、`knowledge/runs/run-i2753-terminal-cause-gt/` に置いて commit する（PRはまだ作らない。人間確認の反映後のターンで記録専用PRにする）。

## 使ってよい入力・使ってはいけない入力（GTの独立性のため必ず守る）

- 使ってよい: 4視点の元動画（`data/tennis_multiview/raw/meiji_4cam/video_000/cam{0..3}.mp4`、各カメラの offset は projects.json の `sources`、clip区間は `start_sec`[local path]`end_sec`）、V4 clipの `media/`、V4の人手イベント注釈（種類・frame・status・court_side・source_event_id）、projects.json の winner/server/before/sides/rules。
- 使ってはいけない: 3Dボール座標・S4幾何（`src/tennis_scene/analytics/geometry*.py` の landing/line_margin/landing_result/net crossing）による in/out・long/wide の判定、打者推定、worker primary のbranch・worktree・出力。**in/out・long/wide・ネットかどうかは映像で目視判断する。**
- 勝者とV4イベント列から原因がほぼ決まる場合（例: 最後の打球側のチームが失点してバウンドで終了→アウト系）でも、映像で確認できた範囲だけ high にする。long/wide を映像で区別できなければ low。

## GTファイルの形式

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


## 確認ページの要件

- 人間は静止画より**動画**での確認を好む。low の各点について、ポイント終盤（最後の打球の少し前から終端の約1.5秒後まで）の4視点を並べた短い動画（2x2のグリッドかカメラ別。スロー再生の切替があるとよい）を作り、1ページにまとめる。
- 各点に clip ID、split、V4イベント列の要約、AI下書き（原因・detail・勝者側・根拠）、確信が低い理由を表示する。原因・detailの選択欄とメモ欄を置き、人間の判断をJSONでダウンロードできるボタンと、チャットに貼れるテキスト要約を出す。
- 人間の負担を抑えるため、low は本当に判断に迷うものに絞る。ただし迷うものを high に寄せない。
- 置き場所は `data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/review_v1/`（`index.html` と動画）。外部ネットワークに依存しない自己完結のページにする。`[local path]` は使わない。

## 返すもの（最終メッセージ）

- 下書きの件数（原因別・confidence別・split別。V4 manifestの train/val/test splitを使う）、winner との conflict の有無、`undetermined` の内訳。
- 確認ページの絶対パスと、確認対象の点の一覧（clip ID と迷った理由を一行ずつ）。
- branch と commit。
- 規約で親の判断が必要な点があれば列挙する。
- 人間の確認を待つため `PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}` で終える。人間の判断は次のターンで渡すので、そのターンで確定版 `terminal_cause_gt.v1.json`（各点の provenance/reviewer を更新、SHA-256を記録）と記録専用PRを作る。
