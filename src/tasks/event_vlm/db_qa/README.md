# 事実台帳からの動画 QA

分析 DB の事実台帳から12種類の動画 QAを生成する。1試合の固定スナップショットと [事実台帳の採否方針](../../../tennis_scene/analytics/README.md#freeze-a-hold-policy-and-read-facts)を入力にする。`teacher` が採用した確定値と `relax` の予測値を使う。方針ファイルを差し替えれば、同じ生成コードで採用を更新できる。

設問の `evidence` は回答に使った各事実の `record_id`、種類、値の出典、採用根拠（`confirmed` または `policy_relax`）を持つ。設問のIDはデータ・クリップ・ポイント・設問種・接触アンカーから決める。同一の事実に複数の採用経路がある場合は確定を優先する。同じ強さの値が食い違ったらその設問を保留し、一致すれば運用行を優先して採用経路を固定する。勝者側の答えは同じポイントの勝者とサーバーの A/B を照合する。スコアによる対応づけは台帳の出典をたどれる。

## 設問を作る条件

- train・val のみを生成する。全 split のクリップを使って、同じポイントの split 跨ぎ、元録画のクリップ時間・カメラ物理フレームの重複を検査する。
- 同一選手・ペア比較は同じコート側の連続した打球を使い、サーブで組をリセットする。打球かサーブかを判別できない接触をまたがない。打者に対応する選手 ID は打球フレームを含む区間から得る。
- 打数は最後のサーブから最後の打球までの2打以上。連続した注釈範囲と、途中の接触を判別できることが必要。選手位置の設問は同じ入力・時刻の4スロットが揃う場合に作る。
- 着弾・ネット通過の時系列が設問と整合し、対象時刻を表示窓に入れられることを確認する。固定窓の終端から ±0.125 秒以内の着弾は除外する。
- ポイント終端の時刻が空欄のときはクリップ末尾を表示上のアンカーとする。リアクション用の延長は、隣接クリップ開始から2秒手前までに制限する。元のクリップ内の窓は保持する。
- 設問 ID とシードからカメラを選び、カメラ同期、視覚トークン上限、時間窓を検証する。カメラを変えた入力は別の `variant_id` を持つ。

台帳の `facts audit` も同じ設問の組み立てを使い、除外理由を事実 ID 単位で集計する。

## マルチカメラ入力レイアウト（2〜4 カメラ・ランダムサンプリング）

明治 4 カメラ（`cam0`〜`cam3`）からサンプルごとに決定論的シードで **2〜4 カメラ** をサンプリングし、カメラ数に応じてレイアウトを切り替えます（[camera_layout.py](../camera_layout.py)）：

| カメラ数 | レイアウト (`VideoLayout`) | VLM への動画アイテム数 | プロンプト記述 |
| ---: | --- | ---: | --- |
| 1〜2 | `separate`（従来通り） | 1〜2 本 | `The views are presented in this order (...)` |
| 3 | `horizontal_3`（1×3 横連結） | 1 本 | `The 3 views are tiled horizontally from left to right (...)` |
| 4 | `grid_2x2`（2×2 グリッド連結） | 1 本 | `The 4 views are tiled in a 2x2 grid (...)` |

## 全 12 種 QA の個別動画入力設計

全 12 種について、必要な視覚的根拠・時間窓・サンプリング方式（一様／重要区間高密度の非一様）・解像度を個別に定義しています（正本: [video_design.py](video_design.py)）。M2（Qwen3.5-4B、空間 32×32 px/token・時間 2 frames/step）で全件 `max_length = 8,192` 内に収まるよう設計しています。

| # | `question_type` | 回答に必要な視覚的根拠 | 動画の開始・終了条件 | サンプリング / 最大フレーム | セル解像度 (2cam / 3cam / 4cam) |
| ---: | --- | --- | --- | --- | --- |
| 1 | `contact_classification` | 打球準備・接触瞬間・直後軌道 | `[target - 1.0s, target + 1.0s]` | 一様 8 fps / 17f | 640×360 / 480×288 / 480×288 |
| 2 | `same_player_pair_comparison` | 連続2打球の打者外観・移動連続性 | `[shot1 - 0.5s, shot2 + 0.5s]` | 非一様 (打球±0.5s 4 fps, 中間 1 fps) / 24f | 480×288 / 416×256 / 416×256 |
| 3 | `net_zone_player_count` | 打球瞬間の4選手とライン配置 | `[shot - 0.5s, shot + 0.5s]` | 一様 4 fps / 5f | 640×360 / 480×288 / 480×288 |
| 4 | `shot_course` | 打球〜着弾の横方向コース | `[shot - 0.3s, bounce + 0.3s]` | 一様 6 fps / 16f | 512×288 / 448×256 / 448×256 |
| 5 | `landing_line_call` | バウンド位置とライン境界 | `[shot - 0.2s, bounce + 0.5s]` | 非一様 (バウンド±0.35s 8 fps, 他 4 fps) / 18f | 640×360 / 480×288 / 480×288 |
| 6 | `shot_to_bounce_duration` | 打球〜着弾の経過時間 (±0.125s) | `[shot - 0.3s, bounce + 0.3s]` | 一様 8 fps / 20f | 480×288 / 416×256 / 416×256 |
| 7 | `net_split_time_comparison` | 打球→ネット vs ネット→着弾時間比 | `[shot - 0.2s, bounce + 0.3s]` | 一様 8 fps / 20f | 480×288 / 416×256 / 416×256 |
| 8 | `bounce_within_fixed_window` | 固定窓内に最初のバウンドが入るか | `[shot - 0.25s, shot + 0.75s]` 固定窓 | 一様 8 fps / 9f | 640×360 / 480×288 / 480×288 |
| 9 | `interval_shot_count` | ラリー区間内の総打球数 | `[first_shot - 0.5s, last_shot + 0.5s]` | 一様 2 fps / 32f | 384×224 / 384×224 / 384×224 |
| 10 | `serve_result` | サーブ打球・ネット・着弾・返球 | `[serve - 0.5s, evidence_end + 1.0s]` | 非一様 (根拠区間 6 fps, 後続 2 fps) / 24f | 480×288 / 416×256 / 416×256 |
| 11 | `point_terminal_cause` | 決着打球・終端瞬間・直後の様子 | `[deciding - 1.5s, terminal + 2.5s]`（次クリップ -2.0s ガード付き） | 非一様 (決着区間 6 fps, 後続 2 fps) / 24f | 480×288 / 416×256 / 416×256 |
| 12 | `point_winner_side` | サーブ側特定・決着・**ポイント終了後の選手リアクション** | `[point_start, terminal + 4.0s]`（次クリップ -2.0s ガード付き） | 非一様 (冒頭・決着 4 fps, リアクション 2 fps, 中盤 1 fps) / 32f | 384×224 / 384×224 / 384×224 |

## CLI

`DATABASE_URL` に対象の専用 PostgreSQL DB を設定し、repo root から実行する。スナップショットでは対象試合と所有者を指定する。台帳の根拠と同期・カバレッジの情報を、一つの読み取り専用トランザクションで取得する。

```bash
OUT=outputs/event_vlm/db_qa
.venv/bin/python -m src.tasks.event_vlm.db_qa snapshot \
  --match-context 1 --owner-team 1 --output "$OUT/reviewed-sequence-snapshot.json"
.venv/bin/python -m src.tasks.event_vlm.db_qa generate \
  --snapshot "$OUT/reviewed-sequence-snapshot.json" --snapshot-sha256 "$SNAPSHOT_SHA256" \
  --policy "$FACT_POLICY" --output "$OUT/match-qa"
```

`SNAPSHOT_SHA256` は snapshot が表示する SHA-256。スナップショットとデータセットの manifest は `match_manifest_sha256` に試合マニフェストのダイジェストを記録する。`reviewed_sequence` 方針では、方針の outcome GT の SHA-256 と一致する版がスナップショットに必要。`--gt-release-sha256` を指定する場合も同じ SHA-256 を使う。他の方針でスナップショットに複数の版がある場合は、この引数で選ぶ。`--raw-video-dir` は元カメラ映像の SHA-256 を記録するオプション。出力は train・val の JSONL、train の均衡サンプル、サンプリング報告、スナップショット・台帳・教師読み出し・方針・各出力のハッシュを記した manifest。生成先に新しいディレクトリを指定する。

`score` は `event_vlm.db_qa_record.v2` と `event_vlm.db_qa_record.v3` の JSONL の型付き回答を採点する。 [再現用コードと入力](../../../../knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/README.md#現行-qa-の照合)

## 混合 SFT と vLLM 評価の映像バンドル

学習用の均衡サンプル JSONL は `--split train`、評価用の `val.jsonl` は `--split val` で個別にパックする。

```bash
.venv/bin/python -m src.tasks.event_vlm.db_qa pack-bundle \
  --records "$records" --split "$split" --raw-video-dir "$raw_videos" --output "$bundle"
```

出力の `manifest_sha256` を記録し、同じレコード集合を後続コマンドに渡す。マニフェストは split、正規化したレコード集合の `records_sha256`、variant ごとの画角・レイアウト・フレーム契約を固定する。同一レコードの反復は 1 件として扱う。`v1` バンドルは元 JSONL と映像から再パックする。学習側の接続手順は [混合 SFT](../sft/README.md#混合-sft) を参照。

```bash
.venv/bin/python -m src.tasks.event_vlm.db_qa eval-vllm \
  --model M2 --cache "$hf_cache" --checkpoint "$merged_checkpoint" \
  --records "$val_jsonl" --bundle "$val_bundle" --bundle-sha256 "$val_bundle_manifest_sha256" \
  --output "$db_qa_eval_output"
```

`--records` は `val` のみ受け付ける。統合重みには `merged_checkpoint.json` が必要。旧版を使用する場合は、確認済みの重みのファイル集合を `--expected-model-files-sha256` で固定する。 [統合重みの照合手順](../evaluation/README.md#merged-checkpoints)

#2750 の比較に使う固定成果物に合わせ、両形式の保存記録では `v4_manifest_sha256` を維持する。例外の解除は #2750 の比較が完了し、固定成果物を作り直すときに行う。
