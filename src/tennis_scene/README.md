# tennis_scene

同期済みの固定カメラ動画から、camera-local CourtV2観測、人物・球の2D観測、三角測量、
GVHMRの身体復元を組み合わせてSceneResultを作ります。根拠不足は欠測または理由付き失敗として保存します。

## 試合を追加する

1. `data/tennis_multiview/matches/match_NNN/raw/` に `cam0.mp4` から順に元映像を置きます。
   GoPro HERO5 の映像は、[SDカードからの取り込み](card_import/README.md)で分割の結合から時刻合わせまで済みます。
   [Human Annotation](human_annotation/README.md) で同期、ポイント区間、スコアを保存します。
   試合の入力は `match.json`、`raw/`、`human_annotation/{sync,clips,score}.json` です。
   歪みの大きいカメラには、[レンズの校正](human_annotation/README.md#レンズの歪みの補正) `camera_calibration.json` も置きます。
   統計まで進める場合、入力ファイルや選択した区間のスコアが揃うまで終了値3で待機します。
   理由は出力先の隣の `.match_NNN-build/human-inputs.json` に残ります。入力を保存して同じコマンドを再実行します。
2. 同じ試合 ID を持つ別の出力先を指定し、端末から次のコマンドを実行します。
   `--players-per-side` はシングルスで1、ダブルスで2です。

   ```bash
   .venv/bin/python -m src.tennis_scene.match_pipeline \
     data/tennis_multiview/matches/match_002 \
     --output outputs/reconstruction/match_002 --players-per-side 2 \
     --statistics-output outputs/statistics/match_002 --statistics-database cleanup --strict
   ```

   映像は3〜5視点です。元映像の FPS または解像度が混在する場合は
   `--export-fps` または `--export-width` と `--export-height` を指定します。
   クリップの動画は GPU で圧縮します。CPU で圧縮する場合は `--export-encoder cpu` を指定します。
   画素がわずかに変わるため、途中で切り替える場合は別の出力先を指定します。
   縮小や形式の変換が必要なカメラは、どちらの場合も CPU で圧縮し、理由を表示します。
   [速さ・画質・ファイルの大きさと、CPU で圧縮する動画](human_annotation/README.md#速さと画質)を参照してください。
   使用するモデルと重みは[導入案内](../../docs/installation/README.ja.md#required-assets)に従って用意します。
   別の場所に導入したモデル実装は `--external-assets` で指定できます。
   Codex の注釈モデルは `--annotation-model` で選びます。
   `gpt-6.2-sol` が既定です。比較基準には `--annotation-model gpt-6.1-sol` を指定できます。
   effort は `worker-decision.toml` の `max` を使います。
   モデルを変える場合は別の出力先を指定します。
   注釈が済んでいるクリップは `--annotations` で[取り込めます](match_pipeline/README.md#済んだ注釈を取り込む)。この場合、Codex は起動しません。
   同一の試合ルートに元映像もコピーするため、出力先に元映像と全段の成果物を置ける容量が必要です。
   `--annotation-parallel` は同時に注釈するクリップの上限です。既定は10です。
   `--clip-workers` は、クリップごとの CPU の段を進めるプロセスの数です。既定は CPU のスレッド数の半分です。結果は変わりません。
   `--gpu-processes` は、人物の観測と身体の復元で GPU を分け合うプロセスの数です。既定は3です。結果は変わりません。
   `--clip clip_NNN` を繰り返すと、選んだ区間だけを含む別の試合出力を作ります。
   共有コートの白線を3クリップ以上で照合するため、試合に含める区間は3件以上必要です。
   クリップの長さは、約30 fps に間引いて2,048フレーム（約68秒）までです。超えるクリップがあれば、クリップの処理を始める前に名前と長さを表示して停止します。
   `--max-sampled-frames N` で上限を N フレームに広げます。標準の GVHMR のエンジンは2,048フレームまでなので、指定した試合では全クリップの GVHMR を PyTorch（FP32）で動かします。
   場面を組み立てる CPU 処理1つあたりのメモリーの上限（標準は3 GiB）も、人数とフレーム数の積が最も大きいクリップに合わせて広げます。4,506フレーム・3人なら約4.5 GB です。

3. 既定の `reviewed_sequence` は、未レビューのクリップがあると端末に URL を表示して待ちます。
   [終了原因レビューの手順](human_annotation/README.md#ポイント終了原因の確認)に従ってブラウザで全件を保存すると、
   同じ実行が分析DBへの取り込みと統計まで進みます。
4. 分析の状態と統計は `--statistics-output` の下にモード別のディレクトリで保存します。
   AIの推定による統計は `--statistics-mode annotated_sequence` を明示します。
   方針を指定した strict、監査済みファイル、実行時の導出と、専用DBの保存・片付けの契約は
   [目録から統計を作る手順](analytics/README.md#build-statistics-from-a-published-match)を参照してください。
   `--statistics-output` を省略した場合の到達点は、公開された試合目録です。

入口は同期クリップを1つ書き出して検証するごとに、そのクリップの注釈を始めます。Codex は1クリップの全視点を1回で見て、
[注釈の定義](match_pipeline/ai_annotation_schema.md)に沿ってボール、イベントとポイントの結果を推定します。
注釈の間に共有コート、ドリフト、人物の検出・姿勢・外見を調べます。全クリップの注釈と観測が揃うと、Codex の各カメラのボール位置から共有コート向きを決めます。
`no_active_ball` のフレームはそのカメラのボール観測から除きます。向きは試合の全クリップで共通です。
観測が足りない、または向きの差が小さくて単独では決まらないクリップは試合全体の判定を使い、クリップと理由を
`progress.json` の `court_side` 段の `clips_using_video_decision` に記録します。試合全体で決まらない場合、
クリップ単独の判定が試合全体と矛盾する場合、クリップの観測がどの向きにも合わない場合は、理由を記録して停止します。
ボールの3Dが1フレームも求まらないクリップは、後の `ball_3d` 段で停止します。
`prepare_geometry/<clip>` で校正に共有コート向きを適用し、再投影とドリフト、コート向きに使った観測と校正を照合します。
`camera_clock` で[カメラの時刻のずれ](#カメラの時刻合わせ)を測り、ボールと選手の三角測量に同じ値を使います。
多視点の3D候補と時間追跡から公開する選手を選びます。選手の3D候補には同じ校正で関節の再投影と観測の支持を確認します。
固定した向きから勝者と決定打のコート側を変換し、推定後に人のスコアとの整合性を記録します。
ボールの三角測量には向きの判定と同じ Codex 注釈を使い、カメラ順、行列、注釈のハッシュを照合します。
`prepare_geometry`、`tracking`、`annotation_events`、`ball_3d`、`adopt_scenes`、`scene_events` は、段ごとに複数のクリップを別々のプロセスで同時に計算します。
`player_identity` は、選手の外見の読み取りと、IDを付けたシーンの書き出しを同じように進めます。
1クリップが失敗すると新しいクリップを始めず、計算中のクリップを記録してから停止します。
身体を復元して選手、ボール3D、詳細イベントをひとつのシーンにまとめ、選手ID、試合目録、指定された統計を順に作ります。

出力先の隣の `.match_NNN-build/progress.json` に段の状態、失敗理由、所要、Codex のモデルと利用量を記録します。
注釈には権限プロファイルに対応した Codex CLI と、Linux x86_64 または aarch64 の Landlock ABI 3 以上が必要です。Codex とそのツールのファイルアクセスを
専用の作業ディレクトリ、実行ファイル、システムと Python の実行環境に制限します。`./check` は候補JSONを親の検証器に渡します。
Codex 本体はモデル API に接続します。注釈中のコマンドはネットワークを遮断し、遮断と作業先への書き込みを確認してから起動します。
完了段の `log_audit` に、外部取得や検出器に言及したコマンドの件数とログ行を記録します。
`ai_annotation/<clip>` が `complete` になると、その段の `files` から保存済みのボール位置と注釈受領記録を参照できます。
受領記録の `annotation.events` は映像上のイベントを保持し、勝者などのコート側を変換したイベントファイルは `annotation_events/<clip>` で作ります。
注釈が失敗した場合は途中の出力を引き継いで1回再試行します。2回とも失敗したクリップがあれば理由を表示し、残りのクリップの注釈と人物の観測を終えてから停止します。
注釈の間に進む段が失敗した場合は、理由を表示して新しいクリップの注釈を始めず、注釈中のクリップが終わると停止します。
途中の出力と実行ログは `.match_NNN-build/ai_annotation/` で確認できます。
中断した場合は同じコマンドを再実行します。完成済みの段は入力と成果物のチェックサムが一致した場合に再利用します。
元映像、再構成に使った入力、設定または実装が変わった場合は新しい出力先を指定します。
実装を更新して `Match build inputs or settings changed. Choose a new output.` と表示された場合、
目録を公開済みなら、`python -m src.tennis_scene.analytics match-build run` にその試合を指定します。
新しい統計出力先と採否方針を選ぶと、目録から分析を続けられます。
幾何や3Dの計算も新しい実装でやり直す場合は、[注釈と検出を引き継いで作り直します](#値が変わる変更を採用した後に試合を作り直す)。
試合の完成時は、作業ディレクトリから採用中の索引が参照する世代を目録にまとめ、完成した試合ディレクトリを一度に公開します。
公開シーンのボール座標と軌道には Codex 注釈のハッシュ、モデル、effort を保存します。
中断からの再開に必要な途中の世代とロックは作業ディレクトリに残ります。
段ごとの期限は既定で4時間です。`TENNIS_MATCH_STAGE_TIMEOUT_SECONDS` で変更できます。
同時に進む段の期限は別々に数えます。AI注釈は試行ごとにこの期限を適用します。ほかの段では期限超過時に終了値124と段・理由を `.match_NNN-build/timeouts/` に記録します。
`court_seeds`、`observations`、`tracked_scenes` は、入口がそれぞれ共有 training queue に `resource=all` で登録します。
A100 のジョブの中では、登録せずに[その場で動かせます](match_pipeline/README.md#a100-の1つのジョブの中で構築する)。
`court_seeds` は、GPU の推論を続けながら、コートの当てはめを別々のプロセス（CPU のスレッド数の3分の2）で計算します。
`observations` と `tracked_scenes` は、フレーム数がそろうようにクリップを `--gpu-processes` 個のプロセスへ分けます。1つが失敗すると、残りもすぐに止めます。
1プロセスは、GPU のメモリを約1.6 GB、PC のメモリを最大約4 GB 使います（2,108フレームのクリップで実測）。足りずに失敗した場合は、`--gpu-processes` を減らして再実行します。計算済みの成果物は再利用します。
入力の取り込み、Codex の注釈、幾何計算、目録、人のレビュー、分析DBと統計は CUDA を隠したプロセスで進めます。
各 GPU 段はキューの順番を待ち、起動時に段の期限を開始します。待機はこの期限の外にあり、終了後の成果物照合は別途同じ期限で行います。
端末にはジョブ ID と待機理由が表示されます。worker が停止した場合は理由を表示して終了します。
中断時や worker 停止後に同じコマンドを再実行すると、登録済みのジョブに再接続して結果を待ちます。期限設定も登録時の値を引き継ぎます。
ホストの再起動などで実行中のジョブが残った場合、前の起動時に実行された記録、または監督プロセスと実行グループの終了を確認できれば、同じ段を一度再登録します。
古いジョブの記録は共有キューに残ります。監督プロセスが消えて実行グループの終了を確認できない場合は、ジョブ ID と理由を表示して停止します。
起動済みの GPU ジョブはキューが管理し、端末を止めても続行します。端末に失敗か取消を報告したジョブは、次回の実行で新たに登録します。
キューから失敗が返ると、段、理由、ジョブ ID とログの場所を表示します。
既定のキュー状態はメイン worktree の `.training_queue/` です。`TRAINING_QUEUE_DIR` を指定する場合は稼働中の共有キューを指定します。
ジョブ名は `match-gpu-<段>` です。利用可能なエージェントのセッション ID と、指定された `TENNIS_MATCH_QUEUE_ISSUE` を登録に付けます。
所要は入力の長さ、視点数、再利用できる成果物で変動するため、登録時の所要見積もりは省略します。
クリップの書き出しは、クリップごとに別のプロセスで GPU の動画専用回路を使います。使うメモリは約0.5〜0.7 GB で、実行中のジョブと並行できるため、キューには登録しません。
GPU のメモリに空きがない間は、理由を表示して待ちます。この待機も段の期限の外にあります。GPU が見つからない場合と、同じクリップの圧縮が2回失敗した場合は、理由を表示して停止します。
終了原因レビューの画面と動画を準備する間は分析段の期限を適用します。URLを表示してから保存を待つ間は段の期限を停止し、
保存後に分析段の期限を新しく開始します。

### カメラの時刻合わせ

`sync.json` のずれは1試合でカメラごとに一定で、クリップの書き出しは最も近い元フレームを選びます。
カメラの時計の速さが違うと、同じ番号のフレームでも撮影時刻が数フレームずれます。
`camera_clock` 段は、書き出しの丸めを `clip.json` から計算し、残りのずれを試合ごとに1回、注釈ボールから推定します。
モデルはカメラごとの直線（開始時のずれと速さの差）で、`observed` の位置だけを使います。
試合に[校正](human_annotation/README.md#レンズの歪みの補正) `camera_calibration.json` がある場合は、推定せず、校正で測った時計を使います（`report.method` は `camera_calibration`）。

- **時刻の基準**は先頭のカメラです。3Dの各フレームはそのカメラの撮影時刻を表し、イベントのフレーム番号もそのまま使います。
- **三角測量**では、他のカメラの2Dを前後の2フレームから直線で補間します。どちらかが欠測のとき、クリップの外になるとき、
  そのフレーム自体が欠測のときは、そのカメラを使いません。選手は同じカメラの隣り合うフレームの検出枠をつないで補間します。
- **2Dの表示用の値**（`ball_uv`、`human_kp_2d`）は、各カメラの元のフレームの画素のままです。

推定値、使ったクリップ数とフレーム数、信頼幅、直線からの外れ、推定に使っていないクリップでの再投影誤差を
`scene/camera_clock.json` に保存します。次の場合は補正せず、警告を出して `status` に理由を残します。

| `status` | 意味 |
|---|---|
| `applied` | 補正した |
| `insufficient_data` | 3視点以上で観測できたフレームが60以上あるクリップが6未満、またはボールが写るクリップの足りないカメラがある（カメラごとの数は `report.camera_clips`） |
| `not_converged` | 推定が収束しない |
| `imprecise` | ずれの95%信頼幅が0.25フレームを超える |
| `not_linear` | 直線から0.5フレーム以上外れるクリップが1割を超える |
| `not_improved` | 推定に使っていないクリップで再投影誤差が下がらない |

各クリップの3D骨格の `provenance` とシーンの `metadata.external_ball` にも、同じ `camera_clock` を記録します。
この項目がない成果物は、時刻合わせの導入前のものです。

保存済みの試合での推定と効果は、次のコマンドで測ります。試合のファイルは変更しません。

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from src.tennis_scene.evaluation.camera_clock import evaluate_match
from src.tennis_scene.match_layout import MatchLayout

match = MatchLayout(Path("data/tennis_multiview/matches/match_001").resolve(strict=True))
print(json.dumps(evaluate_match(match, ["clip_052"]), indent=2))
PY
```

## クリップ単位のモデル評価

1. 各cameraのframe 0だけをKP＋LINE共同推定し、固定コートの初期校正を作る。
2. 全画面の人物検出にpose・外観特徴を付けて追跡し、コート座標で選手を選別する。各camera/frameの検出点と観測maskを保存する。
3. court side（`court_side`）を多視点の幾何で決め、そのsideで人物trackをcamera間で対応付ける（`player_association`）。証拠はballが既定で、`court_side.evidence=player` で選手の足元観測を使える。
4. 決まったsideを人物・ballで幾何検証し、近似カメラ校正をreference座標へ変換。
5. ボールの動きの外れ値を除去し、頑健な2次LOESSで平滑化。人物の同一ID観測と、各カメラの採用した実ボール観測を三角測量。
6. GVHMRの関節姿勢を保ち、三角測量COCO17へ位置・yawを時系列で配置。
7. 元動画の時間軸でSceneResult、品質mask、診断を保存。

単一クリップのモデル評価は Court・人物・球を自動で推定します。
`ball_detection.method=gpt_annotation`では白紙注釈・自動継続・保存済み観測の再読込・固定幾何の
三角測量・任意dataset公開を一連で実行できます。[利用と復旧](pipeline/direct_annotation/README.ja.md)を参照してください。

対応範囲は同期・同FPS・同解像度の3〜5 view、各camera選別後`person_observations.max_tracks_per_camera` group、
シングルスまたはダブルス（`player_association.players_per_side`）、球は各camera/frame高々1検出です。
camera alignmentと身体viewの選択は、clip全体を約30fpsの格子で1回処理し、格子が
`frame_sampling.max_frames`を超えるclipは切り詰めずに拒否します。
reference未指定時は校正可能camera IDの辞書順先頭を選びます。IDはclip内でのみ有効です。

設定の正本は[configs/pipeline.yaml](configs/pipeline.yaml)、人物経路の既定と契約は[pipeline README](pipeline/README.md)を参照してください。
既定の配布名は配置規約であり、重みを自動取得・自動選定する処理はありません。
有効な機能が参照するcheckpointが欠けていれば、実行前のdefinition構築時に停止します。

DINO を選ぶ場合の CUDA 拡張は[導入案内](../../docs/installation/README.ja.md#dino-cuda-extension)を参照してください。

```bash
# GPU実行は、このコマンドを共有training queueへ登録する。
.venv/bin/python -m src.tennis_scene.scripts.run_pipeline \
  'video_paths=[match/cam0.mp4,match/cam1.mp4,match/cam2.mp4]' \
  event_detection.method=rule \
  'camera_ids=[cam0,cam1,cam2]'
```

試合に登録したクリップの映像(`tennis_multiview/matches/match_NNN/clips/clip_NNN/media/`)を渡すときは、
`clip_id=match_NNN/clip_NNN` も付けます。省略や名前の違いは、計算を始める前に止めます。

動画はDATA、checkpointはCHECKPOINT、外部モデルはEXTERNAL_ASSET、sceneはOUTPUT、
component storeはARTIFACTのrootから解決します。[タスク出力パス](../tasks/OUTPUTS.md)を参照。
dataset生成は実clipから入力を束縛し、設定中のサンプル動画名には依存しません。

## 値が変わる変更を採用した後に試合を作り直す

公開済みの試合の映像、注釈、検出を引き継ぎ、残りの段だけをやり直します。
採用する変更を全てマージしてから、1回で行います。元の試合は読み取るだけで、出力は新しいディレクトリです。

```bash
MATCH=data/tennis_multiview/matches/match_001
REBUILT=outputs/reconstruction/rebuild-YYYYMMDD/match_001
rebuild=(.venv/bin/python -m src.tennis_scene.match_pipeline "$MATCH" --output "$REBUILT"
  --players-per-side 2 --export-fps 59.94005994005994
  --rebuild --person-detector dino --person-pose vitpose-h)

# 1. 実装や設定の差があると止まり、差の一覧の値を表示します。
"${rebuild[@]}"
# 2. .match_001-build/observation-differences.json を読み、使ってよければ値を渡します。
"${rebuild[@]}" --accept-observations <表示された値>
# 3. 新しい試合から分析DBと統計を作ります。
.venv/bin/python -m src.tennis_scene.analytics match-build run "$REBUILT" \
  --output outputs/statistics/rebuild-YYYYMMDD --database cleanup --strict
```

`--person-detector` と `--person-pose` には、元の試合の検出に使ったモデルを指定します。`match_001` は `dino` と `vitpose-h` です。
既定のモデルで作った試合では省略します。
`--export-fps`、`--export-width`、`--export-height` は、元の試合で指定した場合に同じ値を渡します。値は各 `clip.json` の `fps`、`width`、`height` です。

| 引き継ぐもの | 照合する内容 |
|---|---|
| 元映像、同期、区間、スコア | 公開時の `SHA256SUMS` |
| クリップの映像と `clip.json` | 公開時のハッシュ、今の区間・同期・書き出し設定で作られる内容 |
| ボール位置、イベント、終了原因のレビュー、評価の分割、独立なイベント注釈 | 公開時のハッシュ、クリップの映像のハッシュ |
| 共有コートとドリフト | 公開時のハッシュ、クリップの映像のハッシュ |
| コート・人物の検出、2D姿勢、外見の特徴 | 成果物のハッシュ、スキーマの版、依存先、モデルの構造と重み |
| 目視で確認した選手IDと打者（`evaluation/`） | 公開時のハッシュ、確認した追跡の成果物、新旧の追跡が使う人物検出 |

古いボール位置ファイルには、映像のハッシュと注釈モデルの記録がありません。元の試合のシーンが同じファイルと映像を記録している場合だけ、
コピーの `metadata` に映像のハッシュと、ファイルの `created_by` をモデル名として足します。足した内容は `scene/carry_over.json` の `amended` に残ります。座標と状態は変えません。

照合に失敗すると、理由を表示して止まります。検出の段のコード、設定、推論エンジンだけが違う場合は、差の一覧から計算した値を `--accept-observations` で渡したときだけ引き継ぎます。
一覧が変わると値も変わるので、確認していない差は通りません。

コートの向きは引き継いだ注釈から計算し直し、元の試合と同じことを確かめます。続けて、3D候補と追跡、ボールの3D、身体の復元、イベント、選手ID、目録を作ります。
GPUを使うのは身体の復元だけで、共有 training queue に登録します。中断した場合は同じコマンドで再開します。
引き継いだファイルと認めた差は、新しい試合の `scene/carry_over.json` に残ります。

- 引き継ぐファイルはコピーします。試合は1つの保管単位で、[外とのハードリンクを持たせない](../../.agents/ops/storage_tier/README.md)ためです。元映像を含む容量が要ります。
- 目視で確認した選手ID（`evaluation/player_identity.json`）は、新しい追跡へ付け直します。新旧の追跡は同じ人物検出をまとめたものなので、
  検出の行を突き合わせます。フレームを支える検出の過半数が、確認済みの1人の選手のものなら、そのフレームをその選手とします。
  観測フレームの90%以上に名前が付き、ほかの選手が混ざらない追跡だけを `accepted` にします。名前が付いた割合は `scene/carry_over.json` の `identities` に残ります。
- 共有コートは全クリップから求めたものなので、試合全体を作り直します。`--clip` で一部だけを選ぶことはできません。
- 検出や注釈の段そのものを変えた場合は使えません。[試合を追加する](#試合を追加する)手順で最初から作ります。

## モジュールと成果物

| 場所 | 責務 |
|---|---|
| [scripts/](scripts/) | 単一clip・video batch・dataset生成、モデル資産の [preflight](scripts/preflight.py)、アプリ操作のCLI |
| [configuration/](configuration/) | 用途別の設定検証と実行設定。再構成とvideo batchは [`pipeline`](configuration/pipeline.py)、dataset生成は [`dataset`](configuration/dataset.py)、Human Annotationは [`human_annotation`](configuration/human_annotation.py)、可視化とBlenderは [`visualization`](configuration/visualization.py)・[`blender`](configuration/blender.py) を直接importする。共通の解析関数は [`common`](configuration/common.py) にある |
| [pipeline/](pipeline/README.md) | `standard` recipe、componentのIO宣言と入力組立、runner、clip store、execute/load |
| [schema.py](schema.py)・[archive.py](archive.py) | `SceneResult` の定義と保存・読み込み。`load_scene_result` は archive、`scene.json`、clip storeを受け付ける |
| [player_identity/](player_identity/)・[player_identity_schema.py](player_identity_schema.py) | 選手同一性サイドカーの保存と読み込み、SceneResultの同一性フィールドの検証 |

保存済み観測から出発する多視点経路は [候補生成](multiview_pose/README.md) →
[時間追跡・選手選別](multiview_tracking/README.md) → [身体とSceneResultの生成](multiview_scene/README.md) の順に実行します。
候補生成と追跡はCPUで動き、最終段は検証済みのカメラとボールを固定して身体を再構成します。

storeの採用済みartifactは読み取り専用のHTML galleryで確認できます。

```bash
.venv/bin/python -m src.tennis_scene.scripts.visualize_component_store --store <clip>/scene --output <dir> [--videos]
```

source・採用artifactの依存・欠損区間・同frameのRGB/2D/3Dを確認する画面と、
`--serve --port 8903`での起動方法は[visualization/review/README.md](visualization/review/README.md)を参照してください。

## 登録済みクリップでのモデル一括評価

`run_video_batch`は指定した試合の書き出し済みclipを1つの
`ExecutionPlan`へまとめます。モデルを段階ごとに共有し、各推論はclip・cameraごとの
既存windowとbatch設定を使うのが既定です。`batching.enabled=true`で互換なframe・検出crop・
時間窓を複数clip/cameraから集めます。各上限と比較条件は
[横断バッチの設定](pipeline/README.md#横断バッチの設定)を参照してください。
既定のpipelineは`pipeline`です。
構成は単一入口と同じ[設定](../tasks/court_side/README.md#プレーヤーから判定する)を
`pipeline_overrides`で明示します。

| 用途 | `court_side.evidence` | `ball_detection.enabled` | `ball_reconstruction.enabled` |
|---|---|---|---|
| プレーヤーのみのモデル評価 | `player` | `false` | `false` |
| ボール推論・再構成も含むbenchmark | `player` | `true` | `true` |

ボールありでX3D/CSN＋DPT T32を使う場合は`pipeline_config=pipeline_x3d_dpt`も指定します。
プレーヤーのみではball検出・2D点・三角測量のnodeとモデル読込を省き、sceneのballは無効maskになります。
省いた段への個別`execution.<段>=load`は共通設定検証で拒否します。
人物対応での保存CLIP再利用は共通の`player_association.reuse_clip_embeddings`を
同じoverridesで指定できます。既定は`false`で、benchmarkの比較時に明示して切り替えます。

`match_001` の例です。
この動画はダブルスなので、`player_association.players_per_side=2`も明示します。
人物数の既定値は各side 1人です。
`court_kp.mode=clip`を選ぶ例です。

```bash
# GPU実行はこのコマンドを共有training queueへ登録する。
.venv/bin/python -m src.tennis_scene.scripts.run_video_batch \
  match_directory=tennis_multiview/matches/match_001 \
  batching.enabled=true \
  pipeline_config=pipeline \
  'pipeline_overrides=["event_detection.method=rule","court_kp.mode=clip","court_side.mode=clip","court_side.evidence=player","ball_detection.enabled=false","ball_reconstruction.enabled=false","player_association.players_per_side=2"]'
```

`court_kp.mode=video_shared`では、計画を組む前に`prepare_video_court`でvideo全体の
共有コートをbuildまたはloadし、同じ成果物を全clipへ束縛します。次は準備済みbundleを
ARTIFACT rootの`tennis_scene/court_shared/match_001`からloadする例です。
`VIDEO_COURT_ARTIFACT_DIGEST`へ準備APIが返したdigestを設定して実行します。

```bash
.venv/bin/python -m src.tennis_scene.scripts.run_video_batch \
  match_directory=tennis_multiview/matches/match_001 \
  batching.enabled=true pipeline_config=pipeline \
  "pipeline_overrides=[\"event_detection.method=rule\",\"court_kp.mode=video_shared\",\"court_kp.video_shared.action=load\",\"court_kp.video_shared.directory=tennis_scene/court_shared/match_001\",\"court_kp.video_shared.match_id=match_001\",\"court_kp.video_shared.artifact_digest=$VIDEO_COURT_ARTIFACT_DIGEST\",\"court_side.mode=clip\",\"court_side.evidence=player\",\"ball_detection.enabled=false\",\"ball_reconstruction.enabled=false\",\"player_association.players_per_side=2\"]"
```

dataset/videoのscopeと各clipのmediaを共有成果物へ照合します。build用request、診断成果物の
選択と検査不能時の方針は、共有コートの設定を使います。取得の規則は
[共有コートのREADME](pipeline/video_court/README.ja.md)を参照してください。

`court_side.mode=video_shared`では、その後に`prepare_video_court_side`で共有の
コート向きを1回buildまたはloadしてから、全clipの計画を作ります。
`court_side.video_shared.action`と`directory`、load時の`artifact_digest`を同じ
`pipeline_overrides`へ追加します。個別clipのmargin不足などは進捗の
`video_court_side.clips`へ残し、共有判定との矛盾はclip固有の失敗になります。
進捗には共有判定の証拠種別も記録します。player証拠のbuild/loadにはplayerの成果物を指定し、
ball証拠の成果物は流用しません。全clipのplayer観測が未準備の場合は`court_side.mode=clip`で
各clipの選別後に判定します。
設定とpinの契約は[共有court_sideのREADME](pipeline/video_court_side/README.ja.md)を参照してください。

試合再構成の入口 `match_pipeline` は、標準設定の5人物モデルを TensorRT FP16 で実行します。
`run_video_batch` も同じ既定を使います。
精度を変更すると対応するcomponentと下流のcacheが更新されます。

`clip_ids=[match_001/clip_000,match_001/clip_001]`で明示subsetを指定できます。
別video・未知・重複・空の指定、manifestと実mediaのcamera対応・FPS・解像度・frame数の
不一致は、推論の開始前に拒否します。対象と展開済み設定は開始時に固定します。
実行中に登録されたclipは次回の対象になります。

clipの全nodeが完成すると、共通のexportとdataset publisherがそのclipの
`annotation.json`を[クリップ内のscene store](pipeline/README.md#成果物)に公開します。`continue_on_error=true`では、
`clip_too_long`などの入力・再構成失敗を記録し、そのclipの未完了nodeをblockedにして
他のclipを続けます。共有モデルの読込・解放失敗、CUDA/deviceエラー、中断は実行を停止します。
失敗が残ると終了コードは非0です。`continue_on_error=false`で最初の失敗時に停止できます。

同じコマンドの再実行では、同じ設定・入力の完成markerをskipし、markerがないclipでも
完成済みのcomponentをcacheから再利用します。古い設定のmarkerは`overwrite=true`を要求します。
componentの強制再計算には`pipeline_overrides=["cache.overwrite=true"]`を指定します。
壊れたartifactとexportは理由付きで拒否します。復旧時は破損箇所を確認し、対応する
再生成・新しいstoreを明示してください。

OUTPUT配下の`progress_directory/<実行ID>/progress.json`へ対象・設定・node状態・clipの
成功／skip／失敗／blocked、モデルload/unload、実batch shapeごとの件数を保存します。
隣の`recording.json`には[推論計測](../utils/inference_recording.md)がCPU時間、資源サンプル、
stage・node・モデル別の集計、横断バッチの充填率、モデルload・動画open回数を記録します。
`record_cuda=true`で同期付きCUDA計時、NVMLのGPU使用率、VRAMピークを取得します。
`record_cuda_synchronize=false`でCUDA計時用の同期を省き、同じ資源サンプルを取得できます。
`record_sample_interval`はサンプル間隔の秒数で、既定は0.5秒です。
間隔を短くするとCPU・NVML照会の負荷が増えます。サンプルごとの取得時間も記録します。
再開時は新しい進捗記録を作り、component storeから状態を照合します。
datasetの完成判定にはclipごとの`annotation.json`と採用中scene exportを使います。

### 動画内の匿名選手ID連結

`run_video_batch` の `pipeline_overrides` に `player_identity_linking.enabled=true` を足すと、
全クリップの再構成と特徴が揃った後に、動画内で一貫した匿名 ID を CPU で割り当てます。
連結の既定は無効です。v3 の `rule`・`refiner` 予測イベントと v4 の詳細注釈イベントを
それぞれ元の形式のまま SceneResult v5 に引き継ぎます。meiji_4cam では、
`event_detection.method=rule` と `player_association.players_per_side=2` を指定する上の例の
`pipeline_overrides` に以下の設定を追加します。

```text
player_identity_linking.enabled=true
player_identity_linking.preset=match_default
```

| プリセット | 特徴と照合 | ギャラリー | 最小スコア / 最小マージン |
| --- | --- | --- | --- |
| `match_default` | `clip_reid_cached`、閉集合 | 高確信の照合で因果更新 | 0.70 / 0.00 |
| `match_high_occlusion` | `kpr_2d_prompted`、閉集合 | 固定 | −0.20 / 0.02 |
| `open_set_safe` | `clip_reid_cached`、厳格開集合 | 固定 | 0.84 / 0.02 |

各プリセットは `swap_margin`、`auto_warmup_quality`、`clip_hungarian` から始まります。
以下の各キーに値を指定すると、その軸のプリセット選択を上書きします。

| `player_identity_linking` 配下のキー | 選択肢 |
| --- | --- |
| `appearance.encoder` | `clip_reid_cached`、`kpr_2d_prompted` |
| `matching.regime` | `closed_set`、`open_set_strict`。厳格ゲートは CLIP コサインスコア専用 |
| `matching.margin_mode` | `swap_margin` は選んだ辺を禁じたときの割当全体の得点差。`row_margin` は同じ選手の候補間の得点差 |
| `gallery.update_mode` | `causal_high_confidence` は照合後にギャラリーへ追加し、登録時のサンプルを含めて ID・カメラごとに最大8件。`fixed_anchor` は登録時の特徴を使い続ける |
| `gallery.init_mode` | `auto_warmup_quality` は時系列先頭5本から、選手・カメラの観測と品質でアンカーを選ぶ。`explicit_clip` は `gallery.clip_id=<video_id>/<clip_name>` を指定する。`external_registry` は保存済みギャラリーを読み込む |
| `solver.scope_mode` | `clip_hungarian` は未割当枠を持つクリップ内1対1照合。`window_clustering_greedy` は6クリップ、重複1クリップの窓で同時出現を排除し、アンカーを含むクラスタで ID を決める。固定 CLIP 閉集合専用。窓は登録選手を含めて最大32ノード。重複では確定済みの ID を保持し、後の窓で未確定行を照合する |

窓の照合スコアは、#2746 の dev で採用した中心値 0.8166 の対数尤度比に基づきます。
`matching.margin_mode` と最小スコア・マージンはクリップ内の Hungarian 照合に適用し、
窓では `margin_kind=none` を記録します。

CLIP は `person_appearance_features` の1280次元特徴を使います。上流の選手対応・選手選別を通じて
シーンの各 P 行を検出行に照合し、各カメラの実観測から最大4フレームを等間隔で抽出します。
検出箱の高さ、画面端、他の検出との IoU、COCO17 の可視関節数の割合で重み付けします。
保存済み特徴は検出箱から生成されるため、キーポイント由来の枠とぼけ量を使った
[#2746 の実験用 CLIP キャッシュ](../../knowledge/runs/run-i2746-cross-clip-player-id-ablation/README.md)とは抽出条件が異なります。
この連結段は動画のデコードや GPU 推論を追加しません。KPR は専用 component がフレームを読み、
キーポイント由来の crop と対象・他者の COCO17 プロンプトでパート特徴を抽出します。
負プロンプトは同じフレームで実観測された選別済みの他選手から、選手トラック ID 順に最大3人を採ります。
`ckpt/player_association/kpr/kpr_market_SOLIDER_93.25_96.59_41453430.pth.tar` を使用します。

連結や、公開済みの連結を無効に戻すときは対象動画の全登録クリップを要求します。
連結は `clip.json` の `global_start_sec` 順に照合します。
入力が欠けた場合は理由を `progress.json` に記録して、動画の連結結果の公開を止めます。
完了時は各クリップで [SceneResult v5](#sceneresult-v5) を採用し、`source=auto_link` を記録します。
試合の `scene/player_identity/<links SHA-256>/` に
`player_identity_links.json`、`identity_registry.json`、`identity_gallery.json` を置きます。
`progress.json` の `player_identity_linking` には出力パス、ハッシュ、各クリップの結果が入ります。
閾値を通過した行は `accepted`、照合を保留した行は `unresolved` です。
公開の切替が中断された場合は、同じ動画の全クリップを指定して `run_video_batch` を再実行します。
[動画の公開と復旧](pipeline/README.md#動画の選手-id-連結の公開と復旧)を参照してください。

`identity_gallery.json` のスキーマは `tennis_scene.player_identity_gallery.v1` です。
`identity_scope`、`registry_version`、順序付き `registry_ids`、`encoder`、`feature_identity`、
`shape`（part 数、特徴次元）、`samples`（ID 順のカメラ別サンプル列）を持ちます。
各サンプルは単位ベクトルの `values` と `visible` を保存し、不可視パートはゼロです。
`external_registry` では ARTIFACT root からのパスを `gallery.external_registry`、
SHA-256 を `gallery.external_registry_sha256` に指定します。動画スコープと特徴の互換性を検証します。

## 座標・対応

観測の正本はpixel座標、sceneの2D座標はpixel/(width,height)です。
Court・ball検出器のpixel格子正規化（W-1/H-1）は`src.utils.geometry.keypoints`で境界変換します。
CourtKP14のcamera-local順は変えず、半回転は推論後の幾何だけへ適用します。

補間boxは実検出と区別し、observed_maskとjoint confidenceをvisibilityへ反映します。
無観測の人物にIDは割り当てません。通常モデルの球は、検出器の実観測から外れ値を除いたmaskで三角測量します。
診断用の補間点は観測に数えません。GPT方式の観測・推定の利用は[注釈import契約](pipeline/imports/README.ja.md)に従います。
両方式とも2view未満の時刻は3Dでも欠損です。

sideはball観測だけで決め、最低evidence、referenceとの接続性、絶対的な幾何品質、次点とのmarginを要求します。
決まらないclipは理由付きで停止します。`camera_alignment`は人物観測も加えて絶対的な幾何品質を再検証します。校正はframe 0で採用されたHomographyの投影点に対する
単一平面pinhole・無歪みの近似です。

## SceneResult v2

[schema.py](schema.py)と[archive.py](archive.py)がスキーマ・I/Oを所有します。

保存・読込には `metadata.scene_schema_version` に整数の2〜5を指定します。
再構成の有効性は次のmaskで明示します。maskや理由コードが欠けた・矛盾したarchiveは保存・読込とも拒否します。

| mask | shape | 意味 | 理由コード |
|---|---|---|---|
| player_observed | P,T | 確定IDの実2D観測 | — |
| player_valid | P,T | SMPL joint0のcourt配置 | player_rejection_code |
| player_heading_valid | P,T | yaw | — |
| player_kp_3d_vis | P,T,17 | 三角測量したCOCO17 | player_kp_3d_rejection_code |
| player_smpl_valid | P,T | 配置した身体mesh | — |
| ball_3d_valid | T | 球の三角測量 | ball_rejection_code |

無効な座標は0で保存し、座標値0から有効性を推定しません。理由コード0は有効を意味します。
heading・meshは有効なrootを、3Dの人物は実2D観測を、球の3Dは方式の方針で利用可能な2 view以上の2D位置を必要とします。
標準の再構成は、球の軌道を採用したかを `metadata.ball_reconstruction.status` に残します。`ball_insufficient_support` は、
有効なフレームが必要数に届かず軌道全体を無効にした場合を含みます。球の3Dを計算しない設定では `ball_reconstruction` がnullです。
有効な3Dを持つsceneは `metadata.court_reference` を必須とします。検証の正本は
`schema.validate_scene_result_arrays` です。v2では `gvhmr_aligned_*` を使いません。
rendererはmaskに従い、mesh不足frameでは有効COCO17を描画し、軌跡・速度・bounceは欠測を跨ぎません。

## SceneResult v3

v2の配列に、元フレーム軸の疎なイベント表を加えます。Eはイベント数、Tは元フレーム数です。

| 配列 | shape / dtype | 対象 |
|---|---|---|
| `ball_event_frame` | E / int32 | 全方式。0始まり |
| `ball_event_kind` | E / uint8 | 全方式。0 打球、1 バウンド、2 ネット接触 |
| `ball_event_coverage` | T / bool | 全方式。イベントの有無を判定できたフレーム |
| `ball_event_score` | E / float32 | rule・refiner。0〜1 |
| `ball_event_status` | E / uint8 | annotation。certain、probable、uncertain の順 |
| `ball_event_frame_uncertainty` | E / uint8 | annotation。中心フレームからの±幅 |
| `ball_event_in_point` | E / bool | annotation。ポイント内の接触 |
| `ball_event_subtype` | E / uint8 | annotation。serve、groundstroke、volley、smash、let_cord、net_fault、other、未確定の順 |
| `ball_event_side` | E / int8 | annotation。打者のコート側。−1 は y<0、+1 は y>0、0 は不明または打球以外 |

`metadata.ball_events` にイベント項目の版、`source`、列挙順、出どころ別の来歴と実行commitを保存します。
各方式の配列列は表の対象に従います。行はフレーム順に並べ、同じフレームと種別の重複を拒否します。
判定不能フレームにも既知の注釈イベントがあり得ます。既知イベントとcoverageの両方を保存します。
方式の設定と実行入口は[パイプライン](pipeline/README.md#ボールイベントの設定)を参照してください。

## SceneResult v4

v3の疎なイベント配列を詳細イベント検出向けに拡張し、ポイント中の検出対象イベント（終了原因接触およびサービスレット直後の初回バウンドを含む）のみを保持します。ポイント外の球扱いは配列から除外し、`event_detection` コンポーネントの根拠 (`excluded_events`) へ理由付きで保全します。

| 配列 | shape / dtype | 内容 |
|---|---|---|
| `ball_event_frame` | E / int32 | 0始まりの元フレーム番号 |
| `ball_event_kind` | E / uint8 | 0 `shot`、1 `bounce`、2 `net`、3 `unknown`（大分類自体が判別不能な場合のみ） |
| `ball_event_coverage` | T / bool | イベントの有無を判定できたフレーム |
| `ball_event_status` | E / uint8 | `certain`、`probable`、`uncertain` の順 |
| `ball_event_frame_uncertainty` | E / uint8 | 中心フレームからの±幅 |
| `ball_event_subtype` | E / uint8 | 13クラス（`serve_overhead`, `serve_underhand`, `groundstroke_forehand`, `groundstroke_backhand`, `volley_forehand`, `volley_backhand`, `volley_center`, `smash`, `service_let`, `net_in`, `net_fault`, `bounce`, `unknown`） |
| `ball_event_side` | E / int8 | 打者のコート側（`shot` は -1/+1/0、それ以外は 0） |

v4 では `ball_event_in_point` および `ball_event_score` を持ちません（`source="annotation"`、`metadata.ball_events.version=2`）。`rule`・`refiner` 経路は SceneResult v3（`metadata.ball_events.version=1`）を使います。利用側は `metadata.ball_events.classes`・`metadata.ball_events.subtypes` に記録された版ごとの列挙順で読み出せます。

## SceneResult v5

`metadata.scene_schema_version=5` は再構成・有効性 mask・ボールイベントに、動画スコープでの匿名選手 ID を加えます。
P 軸は既存の行順で、`player_track_ids[p]` はその行のクリップ内トラック ID です。
`load_scene_result` は v1〜v5 の全版を扱います。v1〜v4 では同一性の配列と予約キー `metadata.player_identities` を拒否します。

イベントの形式は `metadata.ball_events` の `version` と `source` で決まります。
選手同一性の出所は別の `metadata.player_identities.source` に記録します。

| `ball_events.version` | `ball_events.source` | イベント形式 |
| --- | --- | --- |
| 1 | `rule`、`refiner` | v3 の予測イベント。列挙順は `shot`、`bounce`、`net`。`ball_event_frame`、`ball_event_kind`、`ball_event_coverage`、`ball_event_score` を持つ |
| 2 | `annotation` | v4 の詳細注釈。13 クラスのサブタイプと注釈列を持つ |

各形式の列、dtype、列挙順を検証します。利用側は `ball_events.classes` と `ball_events.subtypes` の順で読み出します。

| 配列 | shape / dtype | 内容 |
|---|---|---|
| `player_global_id_index` | P / int32 | `metadata.player_identities.registry_ids` への0始まりインデックス。確定トラック以外は `-1` |
| `player_identity_status` | P / uint8 | 0 `accepted`、1 `unresolved`、2 `new_identity`、3 `mixed_track` |
| `player_identity_score` | P / float32 | 有限のスコア。未解決の注釈は `0.0` |
| `player_identity_margin` | P / float32 | 有限のマージン。確定トラック以外と `margin_kind="none"` は `0.0` |
| `player_frame_global_id_index` | P,T / int32 | 元フレームごとの同じレジストリへのインデックス。未確定は `-1` |

`metadata.player_identities` には `version=1`、`identity_scope`、`source`（`annotation` または `auto_link`）、
`registry_version`、順序付きの `registry_ids`、`statuses`、`method`、`margin_kind`（`none`、`swap_margin`、`row_margin`）、
`links_manifest_sha256`、P 軸順の `per_player` を保存します。各行には `local_player_index`、`player_track_id`、
`status`、`global_player_id`（確定以外は JSON の `null`）、`purity`、`frame_intervals`、`reason` が入ります。
`purity` は確定トラックが `pure`、混合トラックが `mixed`、その他が `pure` または `unknown` です。

`local_player_index` は 0 始まりの P 軸の行番号です。`player_track_id` は `player_track_ids[local_player_index]` の値で、
クリップ内の全行で一意です。#2748 の `HitterScene` から推定した打者の `local_player_id` は `player_track_id` に対応します。

`accepted` のトラックは全フレームで同じ ID を持ち、同一クリップの `accepted` 行同士で ID は一意です。
`mixed_track` の `frame_intervals` は `start_frame`、`end_frame`、`global_player_id` を持つ
重複しない半開区間で、少なくとも2つの異なる ID を含みます。区間外は `-1` で、
混合行と他のトラックは同一フレームに同じ ID を持てます。その他の行の `frame_intervals` は空です。
打球を選手へ帰属する際は、打者のローカルインデックスと元フレームで `player_frame_global_id_index[p, t]` を引き、
`-1` の場合は集計を保留します。グローバル ID を照合する範囲は `identity_scope` です。

### 試合内の採用中の再構成

`data/tennis_multiview/` には `matches/` を置きます。各試合は `match.json`、
元の映像・音声 `raw/`、人手の同期・区間・スコア・レビュー `human_annotation/`、
AI注釈 `ai_annotation/`、評価参照 `evaluation/`、切り出し `clips/` を持ちます。
[保存先の配置規約](../../.agents/ops/storage_tier/README.ja.md#常駐入力と未管理のe参照)

`match_004`〜`match_010` は、以前 `meiji_3cam` の `video_000`〜`video_006` と呼んでいた3カメラの収録です。
クリップ番号は変わりません（`video_001/clip_003` は `match_005/clip_003`）。

| 試合 | 以前の名前 | 内容 | 撮影 | 用途 |
|---|---|---|---|---|
| `match_004` | `video_000` | 試合 | A（後半） | 学習 |
| `match_005` | `video_001` | 試合 | A（前半） | 学習 |
| `match_006` | `video_002` | 試合 | B（前半） | 検証 |
| `match_007` | `video_003` | 試合 | B（後半） | 学習 |
| `match_008`・`009`・`010` | `video_004`・`005`・`006` | 練習 | C（この順に続く） | 学習 |

- 同じ撮影の中は、カメラを動かさずに録画が続いています。校正とレンズは撮影ごとに1組です。撮影 C の `cam0` だけ、画角と画面の比が違います。
- 実験記録、保存済みの成果物、ボール検出のデータセット `ball_detection/meiji` は、以前の名前のままです。名前を書き換えるとハッシュや参照が合わなくなるため、変えません。
- `video_000` は、古い記録では4カメラの `match_001` を指すことがあります。カメラが4台ならば `match_001` です。

`data/tennis_multiview/matches/match_001/` の各 `clips/clip_NNN/scene/` を
[`load_scene_result`](archive.py) に渡すと、採用中の再構成を読み込めます。
`scene.json` は採用中のexportと、上流の追跡、検出、pose、校正、ボールなどの
componentをSHA-256で結びます。試合全体を確認するときは
次のコマンドで `manifest.json` と `SHA256SUMS` を検証します。

```bash
match=data/tennis_multiview/matches/match_001
.venv/bin/python -m src.tennis_scene.match_manifest verify "$match"
.venv/bin/python -m src.tennis_scene.scripts.visualization \
  "paths.artifact_root=$PWD/$match" input=clips/clip_000/scene/scene.json
```

自動連結のレジストリとリンクは `scene/player_identity/<links-sha256>/` に置きます。
各クリップの完成マーカーが採用中のリンクのSHA-256を記録します。
評価用の人物IDは `evaluation/player_identity.json` に置きます。
[選手観測と集計](analytics/README.md#player-observations) · [リンク仕様](player_identity/README.md)

| ファイル | `schema` | フィールド |
|---|---|---|
| `identity_registry.json` | `tennis_scene.identity_registry` | `identity_scope`、`registry_version`、番号順の `registry_ids` |
| `player_identity_links.json` | `tennis_scene.player_identity_links` | レジストリの3フィールド、`identity_registry_sha256`、`base_manifest_sha256`、`source`、`method`、`margin_kind`、`statuses`、`links` |

`links` の各行は `clip_id` と、上記 `per_player` と同じフィールドを持ちます。
クリップごとに `local_player_index` の順に並び、打者推定の `local_player_id` は `player_track_id` で照合します。
[`load_player_identity_sidecars`](player_identity/sidecars.py) に試合内のチェックサムを渡すと、
ファイルとレジストリ参照、各クリップのリンク行を検証できます。`validate_scene(clip_id, scene)` はシーンの
レジストリ、リンクファイルのハッシュ、P 軸順の行を照合します。

`match_001` で採用しているリンクは、69 クリップ × 4 人の 276 件すべてが `accepted` です。各シーンの `links_manifest_sha256` はこのリンクファイルを指します。

## 同期入力と3Dの並列表示

[`MultiviewSceneRenderer`](visualization/rendering/multiview.py)は、3〜5台の同期済み入力を左、
既存rendererの3D表示を右に並べ、全パネルを同じ元frame番号で描画します。
camera IDと動画を明示的に対応付け、sceneと動画の解像度・FPS・frame数が異なる場合は拒否します。
保存済みSceneResultの有効性maskを既存rendererへそのまま渡します。
README用GIFのCPU生成コマンド・入力hash・目視確認結果は
[LOESS導入後の再生成・比較記録](../../knowledge/nodes/tennis_scene/000031-run-scene-ball-loess-20261026.md)を参照してください。

## Blenderアニメーション

有効性maskを持つ保存済みSceneResultと元動画から、入力映像がコート・選手・ボールの3Dシーンへ
切り替わるアニメーションを生成できます。書き出し・Blenderでの撮影・動画化は
[visualization/blender/export](visualization/blender/export/README.md)を参照してください。

## 他の入口

- PostgreSQL の分析用スキーマ、指標辞書、照会・エクスポート CLI は [analytics](analytics/README.md) を参照してください。
- [player_view](visualization/player_view/README.ja.md): 保存済みsceneの人物・球・時刻・mask・頭部姿勢用資産を共通bundleへ書き出す。
- [evaluation](evaluation/README.md): 保存済みの球3D入力とCPUでの再計算、観測劣化への感度評価。
- [ball_events](ball_events/README.md): 保存済みsceneから打球・バウンド・ネット接触を規則で検出。
- [player pose evaluation](evaluation/player_pose/README.md): 固定SMPL再射影データによる人物検出・2D pose採点。
- [ground_truth](ground_truth/README.md): 人間提供の評価用正解の厳格な reader（再構成入力への接続なし）。
- [generate_dataset](generate_dataset/README.md): 構造化clipへの増分疑似アノテーション。
- [human_annotation](human_annotation/README.md): 同期・ラリーclip切り出し。
- [motion_alignment](motion_alignment/README.md): COCO17への身体配置。
- [synthetic_data_generation](../synthetic_data_generation/README.md): 合成データ生成。
