# #3114 補助担当（visual）: 同期4視点の独立目視判定

あなたは #3114 の補助担当です。統合担当とは別のセッションとして、選手 ID の目視判定だけを行います。コードの変更・commit・PR は不要です。

## 独立性の規則（最優先）
この判定は、評価先である自動連結の結果から独立していなければなりません。次のものは**読まない・開かない**でください。
- Issue #3114 のコメント、PR #3139 の本文・差分・レビュー、#2882 のコメント（自動連結や照合の結果が書かれています）
- 他の担当の worktree（`.claude/worktrees/` の他のディレクトリ）と、その `outputs/`
- `.worktree-outputs/` のうち、下の bundle 以外のディレクトリ
- `knowledge/runs/run-i2746-cross-clip-player-id-ablation/` の自動連結・評価の結果ファイル
- 以前の目視判定（`meiji_t2_visual_review.json` など）

使ってよいのは、下の bundle の中身だけです。共通指示が Issue を読むよう求めていても、#3114 は本文だけを読み、コメントは開かないでください。もし誤って上のものを見た場合は、判定を書かずに `needs_parent` で、何を見たかを報告してください。

## 入力
- bundle: メイン checkout の `.worktree-outputs/parent-2882-issue-3114-visual-bundle/`（メイン checkout は `git worktree list --porcelain` の最初の行）
- 最初に `review_bundle.json` の SHA-256 が `cee316b50b4c7eedf9b291697ac31af20b4e1e748ac3bc02ff6ca5353748df41` であることと、`files` に記録された各ファイルの SHA-256 が一致することを確かめる。不一致なら判定せず `needs_parent` で返す。
- `REVIEW.md` の手順と、`review_bundle.json` の `player_definitions`（4人の服装）、`choices`、`requests`（12クリップ・16区間）に従う。

## 判定
- 各 request の画像パネル（同じフレーム番号の4視点）を実際に見て、区間 `[start_frame, end_frame)` の全フレームを半開区間で覆う。選ばれた元検出が別の選手を支持するところで区間を分ける。
- 根拠が視点間で競合する、または決めきれない区間は `global_player_id: null`（保留）にする。推測で埋めない。
- 各区間の `evidence` に、フレーム番号・視点・映像上の手掛かり（服装・帽子・位置・動き）を書く。
- `reviewable_intervals` にある隣接フレームは、映像の根拠がある場合だけ含めてよい。

## 出力
メイン checkout の `.worktree-outputs/parent-2882-issue-3114-visual-review/visual_review.json` に、次の形で書く（ディレクトリは新しく作る）。

```json
{
  "schema_version": 2,
  "method": "independent_4view_visual_gt",
  "bundle_sha256": "<review_bundle.json の SHA-256>",
  "tracking_sha256": "<review_bundle.json の tracking_sha256>",
  "clips": {
    "video_000/clip_NNN": [
      {
        "player_track_id": 0,
        "start_frame": 0,
        "end_frame": 1,
        "global_player_id": null,
        "evidence": "<フレーム番号・視点・判定根拠>"
      }
    ]
  }
}
```

書き終えたら、全 request が漏れなく覆われていることを確かめ、ファイルの SHA-256 を計算する。最終メッセージに、ファイルの場所（メイン checkout からの相対パス）、SHA-256、request ごとの判定の要約（区間と ID または保留）、保留にした理由を書き、`state: "done"` を返す。
