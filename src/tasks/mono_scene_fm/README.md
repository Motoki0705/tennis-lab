# 単眼クリップの 3D シーン復元

[研究 #4891](https://github.com/Motoki0705/tennis-lab/issues/4891) の A1。1例は
`match_001` の1クリップ全長と1カメラ。入力表、トス注釈用の資料、多視点疑似教師を分けて作る。
[固定条件と進捗](../../../knowledge/research/4891-qwen4-fm/state.md) も参照。

## CPU での生成

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=inputs
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=tasks
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=annotate
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=smoke
# 区間の矛盾を解決し、レビュー済み toss_releases.json を用意した後に実行する
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=teacher
```

- `paths.data_root` 下の `tennis_multiview/matches/match_001` を読み、
  `generation.dataset=mono_scene_fm/match001-v1` に保存する。既存の段階は上書きしない。
  更新時は全段階に同じ新しい版名を指定する。出力の root は [配置規約](../OUTPUTS.md) に従う。
- 試合 manifest と分割表の SHA-256 を固定。ファイルを開けるクリップを train と val に限定し、
  選手 ID 未解決の `clip_013`・`clip_054` と混在の `clip_062` を除く。
  train 44本×4視点、val 11本×4視点。test の教師・動画は開かない。
- `inputs/` と `teacher/` は各々 `manifest.json` と `<clip>-<camera>.npz`。
  manifest は生成 commit・コードと入力ファイルの SHA-256・除外理由・split ごとの件数・
  例ごとのファイル名と SHA-256 を持つ。NPZ は `allow_pickle=False`。
  `F` は30 Hzの時刻数、`P=4`、`E` は除外行を含む接触数、`N` はサーブ区間数。

## 単眼入力

特徴抽出には `inputs/manifest.json` の `examples` から選んだ行と、その行が指す入力表・動画だけを使う。
`generate_dataset.dataset.load_input(inputs_dir, row)` で表を照合して読む。
`media` は試合ディレクトリ相対の `clips/<clip>/media/cam{0..3}.mp4`。
表の生成時に scene 索引とメタデータの校正を読む。教師の NPZ と接触成分は使わない。

| NPZ キー | dtype・shape | 意味 |
|---|---|---|
| `k`, `seconds` | int32 [F], float64 [F] | 0 始まり、先頭 PTS 基準の k/30 秒 |
| `frame`, `pts` | int32 [F], int64 [F] | クリップ内の 0 始まり表示フレーム番号、選んだ元 PTS（1/60000 秒単位） |
| `num_frames` | int32 scalar | 動画の元フレーム数 |
| `patch_center_s` | float64 [ceil(F/2)] | 隣接2時刻の平均秒。奇数長では末尾を複製して計算 |
| `K`, `R`, `t` | float64 [3,3], [3,3], [3] | 縮小後の内部行列、正準世界からカメラへの回転と並進（m） |
| `camera_side`, `half_turn` | int8 scalar, bool scalar | 元のカメラ中心 Y の符号、世界の半回転の有無 |

MP4 の各映像サンプルの PTS を PyAV で取り、表示順に並べ、刻み 1001 を確認する。
整数 tick で `2000*k < pts_last - pts_first + 1001` の全時刻に対し
`pts_first + 2000*k` に最も近い表示フレームを選ぶ。等距離は先のフレーム。
最終表示区間内でも後続フレームは作らず、最後の時刻ずれが半フレームを超える場合がある。

映像は `generate_dataset.inputs.resize_rgb` に RGB uint8 [1080,1920,3] を渡す。
OpenCV `INTER_AREA` で幅768・高さ448に非等比縮小する。左上の画素中心が (0,0)。
各軸で `u' = (u + 0.5) * s - 0.5`、`s = (768/1920, 448/1080)`。
同じアフィン行列を K に左乗する。校正は frame 0 の固定ピンホールで歪み補正なし。

コートはネット中央直下を原点とし、X が幅、Y が長さ、+Z が上の右手系（m）。
カメラ中心 `-Rᵀt` が −Y なら Q は単位行列、+Y なら `Q=diag(-1,-1,1)`。
cam0/1 が −Y、cam2/3 が +Y と一致しなければ停止する。
正準点は `Q X`、外部行列は `[R Qᵀ | t]`。逆変換にも Q を使う。

## トスのリリース

`tasks` は `toss_release_tasks.json` に clip、1 始まりの run、接触 ID、サーブ・前区間末尾・
当区間末尾の元フレーム、サーバーの track ID、元と正準のコート側、選択視点でのスロット、
カメラ、開始フレーム、切り出し矩形を保存する。サーバーは打球側2人のうち、接触時に
骨盤 XY が球 XY に近い選手。接触時の可視 COCO17 の外接矩形面積が最大の視点を選ぶ。
同面積ではカメラ番号の小さい方。区間全体の可視関節を囲み、頭上に余白を持つ固定矩形を使う。

`annotate` は元映像の `max(0, serve_frame - 120)` から打球まで全コマを PTS で照合し、
元番号入りで左から右、上から下へ最大25コマずつ JPEG にする。保存先は
`outputs/mono_scene_fm/annotate/<版>/<run-id>/<clip>-r<番号>-<camera>/`。
この `annotate` 用途は [storage_tier](../../../.agents/ops/storage_tier/layout.py) の自動管理対象外。
非サーブ開始区間は `invalid_runs`、先頭打球で前映像がない対象は `no_pre_serve_frame` に載る。
注釈準備では全サーブを列挙できる。教師生成は非サーブ開始区間で例外になる。

版ディレクトリ直下の `generation.release_file=toss_releases.json` は
[Releases / Release](generate_dataset/contacts.py) に従う。未知フィールド・重複・欠落を拒否する。

| 範囲 | 必須フィールド |
|---|---|
| ファイル | `schema_version=1`, `version`（注釈版）, `created_by`, `test_only=false`, `items`（配列） |
| 各項目 | `clip`, `serve_id`, `serve_frame`, `release_frame`, `provenance`, `ai_proposal`（元フレーム番号）, `confidence`（0〜1）, `evidence`, `reviewer`, `timestamp`（時差付き ISO 8601） |

`ai_proposed` は提案値と同じで reviewer は null。`human_reviewed` は提案値を採用、
`human_corrected` は訂正し、どちらもレビュアー名を残す。
提案と採用フレームは 0 以上、前区間末尾以降、対象サーブ以下。
未レビューがある場合は `generation.allow_unreviewed_release=true` が必要。
このフラグで生成した版は manifest に `status=draft` と記録する。

## 教師と評価列

各時刻に入力の `frame` と同じ scene 行を採る。選手配列は全列で同一順。
有効な30 Hz 時刻の Y の符号の多数側に所属を固定する。0 は票に含めない。
−Y 側をスロット1・2、+Y 側を3・4とし、ペアが最初に同時有効になる時刻の X 昇順。
有効時刻なし、所属同数、各側2人以外、同時有効なし、X 同値は例外にする。

| NPZ キー | dtype・shape | 意味 |
|---|---|---|
| `frame` | int32 [F] | 入力表との照合用の元行番号 |
| `ball_3d`, `ball_weight` | float32 [F,3], [F] | 正準 XYZ（m）と区間内1・外0。区間外も入力用の値を保持 |
| `player_position` | float32 [F,P,3] | 正準骨盤（SMPL joint 0、m） |
| `root_6d`, `body_6d` | float32 [F,P,6], [F,P,21,6] | 全身向きと親相対の関節回転。各回転行列の先頭2行 |
| `player_smpl_valid`, `player_weight` | bool [F,P], float32 [F,P] | 元の有効性と、その 1/0 損失重み |
| `smpl_betas`, `scale` | float32 [P,10], [P] | 体型と `body_placement` の無次元の配置倍率。各選手×クリップで固定 |
| `player_track_ids` | int32 [P] | クリップ内 track ID |
| `player_kp_3d`, `player_kp_3d_vis` | float32 [F,P,17,3], bool [F,P,17] | 多視点 COCO17 の正準 XYZ（m）と関節別有効性 |
| `body_camera`, `body_camera_matches` | int8 [P], bool [P] | `body_view_selection` の GVHMR 由来カメラ番号と入力視点への一致 |
| `event_id`, `event_kind`, `event_subtype` | Unicode [E] 各列 | 原接触 ID、種類、詳細（null は空文字） |
| `event_frame`, `event_in_point` | int32 [E], bool [E] | 元フレーム番号と接触単位の採否 |
| `ball_intervals` | int32 [N,2] | 各リリースと最終接触の元フレーム、両端を含む |

全身は `Q · Rz(player_yaw) · Yup→Zup · R(smpl_global_orient)ᵀ`。身体21関節の
axis-angle は親相対のまま変換する。欠測は30 Hz 格子で位置を線形補間、回転を最短弧の
SLERP で埋め、端は直近の有効値を保持する。欠測の損失重みは0を保つ。

[DB と共通の接触復元](../../tennis_scene/analytics/ingest/annotation.py) に採用 scene の
接触列と event_detection の根拠を渡す。元の in_point を復元し、除外接触とレット直後の
バウンドは False。True の連続区間を False または次のサーブで区切る。
先頭は shot かつ serve_* とし、リリースから最後の接触までを教師とする。
推定・補間点を含め、`ball_event_coverage` は重みに使わない。

`smoke` は train の最短と最長の4視点で復号 PTS、スロット、補間、再投影を照合する。
`outputs/mono_scene_fm/analyze/s5/<run-id>/` のみに `test_only=true` の
サーブ起点の仮注釈・draft 教師・`s5.json` を保存する。
再投影は全時刻で正深度かつ可視の観測を使い、正規化 2D 座標を元幅・高さで画素に戻して縮小する。
