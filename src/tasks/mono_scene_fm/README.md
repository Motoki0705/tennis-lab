# 単眼クリップの 3D シーン復元

[研究 #4891](https://github.com/Motoki0705/tennis-lab/issues/4891) のデータ生成・特徴抽出・FM。1例は
`match_001` の1クリップ全長と1カメラ。入力表、トス注釈用の資料、多視点疑似教師を分けて作る。
[固定条件と進捗](../../../knowledge/research/4891-qwen4-fm/state.md) も参照。

入力表から [凍結 Qwen4 の映像特徴](features/README.md) を抽出する。CPU 検査、A100 での同値性の比較、全例の保存と再開の手順を掲載する。

[FM の学習・生成・評価](training/README.md) に、全長 Transformer、マスクと集計、CPU テスト、S3・S4 と A100 実行手順をまとめた。

別収録 `meiji_3cam` の共有校正と球の3D（欠測つき）は [multiview](multiview/README.md) で作る。
match_001〜007 を1つにまとめた単眼入力・特徴の抽出・学習・評価（E034）は [allmatch](allmatch/README.md)。
予測した場面を映像へ描き直して読み返す部品と、左右反転（E035）は [redraw](redraw/README.md)。
特徴キャッシュを小さくする方式の比較（E037）は [compression](compression/README.md)。
自分の予測を映像と見比べて直す FM 本体（E035）は [selfcorrect](selfcorrect/README.md)。
何ステップか続けて直す版（新しい E、E038）は [rollout](rollout/README.md)。
打球・バウンド・ネット接触の時刻と打球者（比較の条件 D・E）は [events](events/README.md)。
更新順の照合と、特徴の読み出しを待つ時間の計算（#5089）は [waiting](waiting/)。計算の代表の区間を BF16 と符号で実際に更新して計るのは [real.py](waiting/real.py)（重みは捨てる）。結果は [feature-cache](../../../knowledge/research/4891-qwen4-fm/feature-cache/README.md)。

## CPU での生成

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=inputs
# 版ディレクトリに下記の contact_overrides.json を作る
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=tasks
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=annotate
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=smoke
# 本人の判定後は下記 A3 の手順で toss_review、teacher を順に実行する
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

## E009 の単眼骨格の監査

[単眼追跡](skeleton/tracks.py) は保存済みの camera 別選別結果を使う。
追跡が未保存の例だけ、元 FPS の検出、ViTPose、CLIP-ReID と AFLink から CPU で再追跡して既定の候補選別を行う。
[列の割当](skeleton/slots.py) は30 Hz の有効足元を使う。長さが同じ場合は候補順、複数のつなぎ目があるときは
全境界で移動制限を確認し距離の和で比べる。足元の無効と関節の欠測は別に扱う。
1段目は Y の符号の多数決で側を決め、有効時刻の多い順に重複5時刻以内かつ移動が 8 m/s × 経過秒＋1 m
以内なら連結する。各側2列までとし、最初の共通時刻の X 順、共通時刻がなければ X 中央値順に固定する。
1列だけの側は X 中央値が負なら左、他は右に置く。
2段目は選別から外れた単眼追跡を同じ側で使う。コートを横1 m・縦5 m 広げた範囲の有効時間順に、
空き列を新設するか、同じ移動制限で既存列の欠けだけに足す。1段目と同じ追跡の残りは元の列にだけ足す。
元検出行、列の結合・破棄・単独側・補充を追跡できる。共有校正には最終 test を含む同一カメラの白線を使う。

統合後、空の出力先を指定して実行する。品質判定は保存後の別処理でのみ教師と公開シーンを読む。
選択した検出行のうち公開の同時刻・同 slot の行に一致する割合が train・val のいずれかで97%未満なら終了値1で止まる。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python - <<'PY'
from pathlib import Path
from src.tasks.mono_scene_fm.features.inputs import VideoInputs
from src.tasks.mono_scene_fm.skeleton.build import build
from src.tasks.mono_scene_fm.skeleton.slots import VERSION
from src.tasks.mono_scene_fm.skeleton.audit import audit
from src.utils.io import save_json

source = VideoInputs(Path("data"))
out = Path("outputs/mono_scene_fm") / VERSION
build(source, Path("ckpt/person_tracking/AFLink_epoch20.pth"), out)
report = audit(source, out)
save_json(report, out.with_suffix(".audit.json"))
print(report["summary"])
raise SystemExit(0 if report["passed"] else 1)
PY
```

NPZ は `frame`、元検出行 `rows`（欠測 −1）、768×448 の `uv`、`score`、`valid`、規則版・出典 SHA-256・校正由来を持つ。
関節は実測・元画面内・信頼度0.15以上を有効とし、信頼度上限は1、無効値は0。補間はしない。
品質判定を通過した版のみ、版ディレクトリごとサーバーの
`/hpc_share/$USER/data/4891-match001-v1/mono_scene_fm/match001-v1/` 直下に配置する。
監査 JSON は送らない。転送前後に tar の SHA-256 を照合して展開し、`m001-skeleton-v2/` で
`sha256sum manifest.json` を [読込時の固定値](skeleton/store.py) と照合する。続いて
`jq -r '.examples[] | "\(.sha256)  \(.file)"' manifest.json | sha256sum -c -` で全例を検査する。

## E012 単眼の球の入力

[監査と検出規則](../../../knowledge/research/4891-qwen4-fm/experiments/E012-audit.md)のとおり、#2741 の
`i2741-v1` を `EVIDENCE` に指定する。CPU で新規作成し、教師との比較は保存後にだけ行う。

```bash
out=outputs/mono_scene_fm/m001-ball-i935-v1
.venv/bin/python -m src.tasks.mono_scene_fm.ball.build --evidence "$EVIDENCE" --output "$out"
.venv/bin/python -m src.tasks.mono_scene_fm.ball.audit --ball-dir "$out"
```

NPZ の `frame`・`pts` は入力表の 30 Hz 行、`points` は float32 の [時刻, 4]（768×448 の u, v、検出得点、有効フラグ）。
`m001-ball-i935-v1/` を上記の骨格版と同じ親に配置し、[固定 SHA-256](ball/store.py) と全ファイルを同様に照合する。

## E026 の Web 入力

3D の教師がない Web 映像の2D 注釈を、試合と同じ30 Hz・768×448 の表にする。`$W` は注釈データの `data/`、`$C` は[校正表](../../../knowledge/research/4891-qwen4-fm/experiments/E026.md#固定候補102本の校正結果)。

```bash
b=src.tasks.mono_scene_fm.web.build
.venv/bin/python -m "$b" inspect --courts "$C" --data "$W" --segments "$SEGMENTS"
.venv/bin/python -m "$b" publish --courts "$C" --data "$W" --segments "$SEGMENTS" --output web-fixed34-v1
```

- `inspect` は1本ごとに[カットの判定](web/segments.py)と採用区間、コート線のずれを JSON に書く。中断後は続きから進む（`--limit` で本数を区切れる）。
- [`publish`](web/build.py) は同じ `segments.py` で作った JSON だけを受け取り、`manifest.json` と `<クリップ>-cam0.npz` を公開する。test のクリップは開かない。
- NPZ は `frame`（クリップ内）・`pts`・`patch_center_s`、`uv`・`score`・`valid`（[時刻, 4枠, 17]）、`ball`（u, v, 重み, 有効フラグ）、`player_slots`、`hidden`（val で隠す時刻）、`K`・`R`・`t`、`jpeg`（元シャード内の開始位置と長さ）。
- 映像は版に複製しない。特徴の抽出には、manifest の `media` にある元のシャードが要る。学習と評価には要らない。
- [読込側](web/store.py) は版の SHA-256 を固定し、各ファイルの SHA-256 と形・得点・枠・隠した時刻の整合を検査する。
- manifest の `media` は元動画の ID を含む。版はリポジトリの外に置く。

## 区間判定用の派生注釈

`tasks`・`toss_review`・`teacher`・`smoke` は版直下の [contact_overrides.json](generate_dataset/contacts.py)
を必須とする。対象がない版でも `items: []` を明記する。既存の正本や接触の採否は変えない。

| 範囲 | 必須フィールド |
|---|---|
| ファイル | `schema_version=1`, `version`（注釈版）, `created_by`, `items`（配列） |
| 各項目 | `clip`, `event_id`, `frame`（元フレーム番号）, `action="ignore_for_runs"`, `reason`, `decided_by`, `timestamp`（時差付き ISO 8601 の記録日時） |

未知フィールド・重複キー・同一 (clip, event_id) の重複は拒否する。対象は選択済みクリップの
実在する接触で、フレームが一致し `in_point=False` のものに限る。教師 manifest と新規タスク一覧に
`contact_overrides_version` とファイル全体の `contact_overrides_sha256` を残す。

### match001-v1 の本人決定（2026-12-21）

既存の `inputs/` と `toss_release_tasks.json` は保持する。次のコマンドで派生注釈を一度だけ作り、
リリースの本人レビュー後に A3 に進む。

```bash
.venv/bin/python - <<'PY'
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from src.tasks.mono_scene_fm.generate_dataset.contacts import ContactOverride, ContactOverrides

item = ContactOverride(
    clip="clip_058", event_id="e016", frame=480, action="ignore_for_runs",
    reason="1本目のフォルト後に残った別球（e005〜e014 と同じ球）のバウンド。間隔は40→11フレームに縮み、"
           "f469→480も11。ball_3d は f479 のサーブから f530 のバウンドまでラリーの球を追う。",
    decided_by="本人", timestamp=datetime.now(ZoneInfo("Asia/Tokyo")),
)
doc = ContactOverrides(
    schema_version=1, version="match001-contacts-v1", created_by="Issue #4891 リード", items=(item,),
)
path = Path("data/mono_scene_fm/match001-v1/contact_overrides.json")
with path.open("x", encoding="utf-8") as f:
    f.write(doc.model_dump_json(indent=2) + "\n")
PY
```

`clip_058` のサーブからの区間は f145〜193 と f479〜707（e022 net_fault）。
教師は接触列と派生注釈から末尾を再計算し、e015 のリリースから f707 までを連続して使う。
タスク一覧の `end_frame` は教師に使わない。

## トスのリリース

`tasks` は `toss_release_tasks.json` に clip、1 始まりの run、接触 ID、サーブ・前区間末尾・
当区間末尾の元フレーム、サーバーの track ID、元と正準のコート側、選択視点でのスロット、
カメラ、開始フレーム、切り出し矩形を保存する。サーバーは打球側2人のうち、接触時に
骨盤 XY が球 XY に近い選手。接触時の可視 COCO17 の外接矩形面積が最大の視点を選ぶ。
同面積ではカメラ番号の小さい方。区間全体の可視関節を囲み、頭上に余白を持つ固定矩形を使う。

新規一覧は `schema_version=2`。画像生成と A2 は注釈版・SHA-256 の一致を求め、
A2 は準備時の末尾照合と完了時の区間復元に同じ派生注釈を使う。
既存の一覧（`schema_version=1`）は生成当時の接触列で照合する。
`match001-v1` の e015 は一覧上の末尾が f479 のままでも、サーブ・前区間末尾・探索窓は変わらない。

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
| ファイル | `schema_version=2`, `version`（注釈版）, `created_by`, `test_only=false`, `items`（配列） |
| 各項目 | `clip`, `serve_id`, `serve_frame`, `release_frame`, `release_before_clip`（bool）, `provenance`, `ai_proposal`（元フレーム番号または null）, `confidence`（0〜1）, `evidence`, `reviewer`, `timestamp`（時差付き ISO 8601） |

| provenance | reviewer | ai_proposal |
|---|---|---|
| `ai_proposed` | null | 採用フレームと一致 |
| `human_reviewed` | 本人の記録名 | 採用フレームと一致 |
| `human_corrected` | 本人の記録名 | 数値提案と採用フレームが異なる |
| `human_annotated` | 本人の記録名 | null（AI の回答が `out`） |

数値提案と採用フレームは 0 以上、前区間末尾以降、対象サーブ以下。
全種別で `release_before_clip=true` はクリップ最初の区間で `release_frame=0` の場合に限る。
区間は f0 から始まり、f0 で実際にリリースした場合は false で区別する。
開始前の判定でも提案 0 の採用は reviewed、正の提案からの訂正は corrected、提案なしは annotated。
未レビューを含む教師には `generation.allow_unreviewed_release=true` が必要で、指定すると manifest は `status=draft` になる。

### A2 のトス提案と本人レビュー

A1 の `inputs` と `tasks` を読む。元動画（60000/1001 Hz）で**ボールと手の間にすき間が初めて見えるフレーム**がリリース。
3D は探索範囲を絞るためだけに使う。本人が確認・訂正するまではすべて未レビューとする。

worktree のルートで実行する。各段階で同じ新規 run ID と設定を指定する。
`toss_run` と `toss_retry` は認証済みの Codex CLI とネットワークを使う。
`lead` と `codex` を PATH に置く。通常は追加の環境変数は不要。
出力先は `outputs/mono_scene_fm/annotate/match001-v1/<run-id>/`。
実体が Git 管理下の場合は全段階で `paths.output_root=/絶対パス` をリポジトリ外に設定する。

```bash
set -e
run_id=a2-v1
for stage in toss_prepare toss_run toss_retry toss_finish
do
  .venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset \
    generation.stage="$stage" generation.run_id="$run_id"
done
```

- `toss_prepare` は CPU で候補と画像を作り、元タスクの SHA-256、設定、候補、カメラ、コマ番号、画像の SHA-256 を `manifest.json` に残す。
  ID は A1 の列挙順に T001 から付ける。`clip_039/e001` は AI に送らず、f0、根拠「クリップ開始時点でリリース済み」、`special=true` とする。
  `clip_058/e015` は通常どおり対象に含める。
- `toss_run` は `batch_XX/` の JPEG と `prompt.txt` だけを使い、既定20件ずつ順番に実行する。
  モデルと推論強度は `generation.toss.model` と `generation.toss.effort`（既定 gpt-6.2-sol、medium）。
  `lead` 実体と同じディレクトリの `agents.conf` の `CODEX_ALLOWED_PAIRS` と照合する。
  ユーザー設定と通知、プロジェクト文書、ホストのスキル探索、MCP 設定、アプリ、プラグイン、フック、シェル、マルチエージェント、検索を無効化し、読み取り専用で添付画像を渡す。
  `logs/<batch>/` にコマンド、JSONL、標準エラー、応答 CSV、`usage.json` を分けて保存する。
  不正行・未表示フレーム・使用量の欠落で停止し、既存バッチを再送・上書きしない。
- `toss_retry` は conf 0 または `out` だけを同じ視点の広い窓で1回にまとめる。対象なしなら呼び出さない。
  CSV はヘッダーなしで指定順に `task_id,frame,conf`。conf は 2 が連続コマで明瞭、1 が有力または間引き、0 が不確か。0 のときだけ第4列に10語以内の理由を付ける。
  窓外は `out`。間引き時はすき間が見える最初の**表示コマ**を提案し、レビューで元フレームを確かめる。
- `toss_finish` は見直し時には2回目を採用し、`review/review.json` と、前後6コマ（映像端で切る）を含む拡大 JPEG を出す。
  黄枠が提案コマ。JSON の `items` は `task_id, clip, serve_id, serve_frame, proposal, conf, estimate, camera, special, attempts, image` 等を持つ。
  `image.file` は JSON からの相対パス。`summary` に AI 対象のみの conf 分布、再照会数、未解決 ID、入力・キャッシュ・出力の合計と、入力＋出力を AI 対象件数で割った値を保存する。キャッシュは入力の内数。
  A1 の `validate_releases` で検証後、`review/toss_releases.json` に保存する。版は run ID、`confidence=conf/2`、`reviewer=null`。
  通常項目の `evidence` は run ID と各回の窓・応答を含む JSON 文字列。
  再度 `out` の場合はその ID をレビューに残し、推定位置（なければ窓の先頭）周辺を枠なしで示す。
  未解決があれば数値提案だけを検証して `toss_releases.partial.json` に保存し、全件版は作らない。どちらも schema 2。

#### 探索窓と切り出し

1. サーブ直前の最大120フレームを、前区間末尾と f0 より前に出ない範囲で調べる。
   A1 のサーバー track ID で配列を引く。f−1 から f＋4 がすべて範囲内で球3Dが有効、f から f＋4 の Z が毎フレーム上昇し計 0.16 m 以上増えることを求める。
2. この6コマで両手首（COCO17 の左9・右10）がともに可視かつ有限のコマが2つ以上あれば、球との3D距離の中央値を左右で比べる。
   0.10 m 以上近い方をトス手とし、f−1、f ともにその手が有効で距離が 0.28 m 以下から 0.28 m 超になる最初の f を `estimate` とする。
   上昇なしは `no_valid_rise`、手や閾値通過を特定できない場合は `no_clear_crossing`。どちらも推定と手首は null。
3. `generation.toss` の `radius=8` で推定の前後を取り、範囲端で切る。推定なしなら窓の先頭から `stride=3`、再照会は推定によらず `retry_stride=2`。
   A1 の選択カメラと PTS 照合を使い、球と可視のトス手首（不明なら両手首）を囲んだ最小96 pxの正方形を切り出す。
   球の2D欠測時は校正による3D再投影を切り出し位置にだけ用い、画面外なら端までに制限する。
   使用コマはそれぞれ `projected_ball`、`offscreen`、手首欠測は `missing_wrist` に記録する。
   通常は `tile=160`、`columns=6` の 960×480 px。コマ数が多いときは列数を増やし、幅を抑えるため最小96 pxまで縮小する。
   レビューは `review_tile=240`、`review_radius=6`。JPEG は200 KBを目安に品質を調整する。

### A3 の本人判定と教師生成

既存の `match001-v1` では A2 を再実行しない。版直下の `toss_review_decisions.json` と
`outputs/mono_scene_fm/annotate/match001-v1/a2-v1/` の `manifest.json`、
`review/review.json`、`review/toss_releases.partial.json` の SHA-256 を
[固定値](toss/review.py) と照合する。旧 partial（schema 1、68件）のみここで明示的に変換する。
タスク一覧は A2 が参照した schema 1 を保持する。新規一覧（schema 2）では派生注釈の版と SHA-256 も照合する。

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=toss_review generation.run_id=a2-v1
.venv/bin/python -m src.tasks.mono_scene_fm.scripts.generate_dataset generation.stage=teacher
```

- `toss_review` は全タスクの ID、clip、サーブ ID・フレーム、提案、conf を照合する。
  `accept` は提案と同じ数値、`frame` は本人指定の数値、`before_clip` は null を要求する。
  reviewer と reviewed_at を引き継ぎ、confidence は conf/2（AI 未送信の T034 は 0）。
  evidence に A2 の根拠、各入力の SHA-256 と判定を記録する。
- 現行の接触列と派生注釈で全区間を検証し、未レビューがなければ版直下に
  `toss_releases.json`（`match001-releases-v1`）を新規作成する。
  75件のうち reviewed 68件、annotated 7件、corrected 0件。開始前は T007 と T034。
- `teacher/manifest.json` の期待値は `status=reviewed`、`test_only=false`、`runs=75`。
  train 176例、val 44例。タスク一覧、派生注釈、リリースの SHA-256 を記録する。両段階とも既存出力は上書きしない。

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
| `player_pelvis_weight` | float32 [F,P] | 位置のある時刻の 1/0 重み。骨盤の損失だけが使う。3カメラの教師では、姿勢のない時刻も含む。`match001-v1` のファイルにはなく、読むときに `player_weight` と同じ値を入れる |
| `player_position_smoothed` | bool [F,P] | 姿勢がなく、腰の中点をなめらかにした位置だけがある時刻。`match001-v1` ではすべて偽 |
| `smpl_betas`, `scale` | float32 [P,10], [P] | 体型と `body_placement` の無次元の配置倍率。各選手×クリップで固定 |
| `player_track_ids` | int32 [P] | クリップ内 track ID |
| `player_kp_3d`, `player_kp_3d_vis` | float32 [F,P,17,3], bool [F,P,17] | 多視点 COCO17 の正準 XYZ（m）と関節別有効性 |
| `body_camera`, `body_camera_matches` | int8 [P], bool [P] | `body_view_selection` の GVHMR 由来カメラ番号と入力視点への一致 |
| `event_id`, `event_kind`, `event_subtype` | Unicode [E] 各列 | 原接触 ID、種類、詳細（null は空文字） |
| `event_frame`, `event_in_point` | int32 [E], bool [E] | 元フレーム番号と接触単位の採否 |
| `event_ignored_for_runs` | bool [E] | 派生注釈により区間判定だけから外した接触で True |
| `ball_intervals` | int32 [N,2] | 各リリースと最終接触の元フレーム、両端を含む |

全身は `Q · Rz(player_yaw) · Yup→Zup · R(smpl_global_orient)ᵀ`。身体21関節の
axis-angle は親相対のまま変換する。欠測は30 Hz 格子で位置を線形補間、回転を最短弧の
SLERP で埋め、端は直近の有効値を保持する。欠測の損失重みは0を保つ。

[DB と共通の接触復元](../../tennis_scene/analytics/ingest/annotation.py) に採用 scene の
接触列と event_detection の根拠を渡す。元の in_point を復元し、除外接触とレット直後の
バウンドは False。区間判定では `ignore_for_runs` の行を読み飛ばし、残る接触の
True の連続区間を False または次のサーブで区切る。飛ばした行で末尾を延ばさない。
先頭は shot かつ serve_* とし、リリースから最後の接触までを教師とする。
推定・補間点を含め、`ball_event_coverage` は重みに使わない。

`smoke` は train の最短と最長の4視点で復号 PTS、スロット、補間、再投影を照合する。
`outputs/mono_scene_fm/analyze/s5/<run-id>/` のみに `test_only=true` の
サーブ起点の仮注釈・draft 教師・`s5.json` を保存する。
再投影は全時刻で正深度かつ可視の観測を使い、正規化 2D 座標を元幅・高さで画素に戻して縮小する。

## 旧教師と改善教師の束（E033）

[common.py](generate_dataset/common.py) は `match001-v1` の教師と、[試合の改善した3D](multiview/README.md)から、
値とカメラの K・R・t だけが違う2つの版（束）を作る。球・骨盤・姿勢は、両方にある時刻だけを別々に残す。
重みと平均・標準偏差は2つの束で同じ。統計は、残した時刻の旧教師の train から求める。

```bash
IN=(--placed "$PLACED" --balls "$BALLS" --players "$PLAYERS" --cameras "$CAMERAS" --play "$PLAY")
.venv/bin/python -m src.tasks.mono_scene_fm.generate_dataset.common play "${IN[@]}"
.venv/bin/python -m src.tasks.mono_scene_fm.generate_dataset.common build "${IN[@]}" --output "$OUT"
```

- `play` は旧教師の区間から、ラリーの区間の JSON を `$PLAY` に新しく作る。`status` は `provisional`（暫定）になる。
  人が区間を確かめたら、`intervals`・`version`・`status`（`confirmed`）を書き換えて `build` をやり直す。
- `build` は CPU で約2分半、最大 2 GB。`$OUT/m001-common-old-v1/teacher/` と `$OUT/m001-common-new-v1/teacher/` を作る。既存の束は上書きしない。
  `manifest.json` に、枠ごとの選手の対応、両方・片方だけにある時刻の数、元の3Dと区間の SHA-256 が残る。
- 学習では、版名のディレクトリごと `/hpc_share/$USER/data/mono_scene_fm/` の下に置く。`provisional` の束は、`smoke` 以外の `train-group` と `evaluate-group` では読み込みで止まる。
- `intervals` から `excluded` へ移したクリップは束に入らない。本学習は全220例を求めるので、1本でも除くと読み込みで止まる。
