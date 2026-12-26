# Ball Detection 可視化ガイド

## Web UI

保存RGB画像にボール注釈・予測位置とheatmapを重ね、クリップを再生して確認します。
[共通の実行前確認](../../base/visualization/README.md#実行前確認)を済ませ、コードのあるリポジトリまたはworktreeの直下で実行してください。各ブロックは単独でコピーできます。

## Webのポイント編集

ボール注釈を点検しながら、元動画の時間軸で1ポイントずつ区間を作ります。既存の閲覧画面と別ポートで併用できます。対象は `<data-root>/ball_detection/web`、作業場所は `<outputs-root>/point-review` です。閲覧・編集ともGPUやモデルは不要です。

```bash
ROOT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
./scripts/run_in_repo_venv.sh python -m src.tasks.ball_detection.scripts.review --mode dataset \
  --points --port 8777 --project-root "$ROOT" --data-root "$ROOT/data" \
  --outputs-root "$ROOT/outputs/ball_detection" --fetch-originals
```

[ポイント編集を開く](http://127.0.0.1:8777)。別ドライブに置いたデータを使うときは上の2つのルートを実際の保存先に変更します。同じ作業を再開するには同じ出力先を指定します。

1. 「点検リスト」で未確認、作業中、保留、確定済み、要追加注釈を選べます。既存の球の記録から作った候補は下書きです。選んだ後で前後を確認してください。操作ガイド（`?`）で試合と練習の基準、フォルト・レット、余白、キー操作を参照できます。
2. 「元動画を開く」で照合します。`--fetch-originals` を付けた場合だけ、1動画ずつ明示的にYouTubeの映像を取得できます。元動画がない場合も保存済み映像で下書き・保留ができます。SHA-256、寸法、フレーム範囲、時刻に矛盾があれば確定できません。
3. 元動画のバーは保存区間を時刻順に並べます。番号をクリックするか数字キー（通常は `1`〜`5`）で該当区間に移動し、隙間も含めて動画全体をシークできます。下段は選択区間と前後各4秒を初期表示します。「選択区間」で元の幅、「全体」で動画全体に切り替えます。元動画の取得前は保存分の番号を選んで個別に開けます。時刻は照合前は保存クリップ先頭、照合後は元動画先頭からの経過時間です。
4. `I` で開始、`O` で終了を指定します。両端を含む0始まりの元フレーム番号です。新しい区間を保存すると同じ動画内の次の候補に移ります。確定済み・保留中の候補は飛ばします。「O の後」で直後からの続行やその場での調整も選べます。自動移動は下書きの保存後に限り、境界は確定しません。最後の候補では別の動画へ進みません。
5. 一覧から下書きを選び、`T` で前後のコマ、`P` で余白を含む区間を確認してから `Enter` で境界を確定します。新しい区間の開始位置に最も近いクリップを点検の起点とし、注釈は実際に重なるフレームだけから引き継ぎます。元クリップの間のプレーも登録できます。余白の重複は許容し、同じ動画内で確定したプレーの重複を拒否します。共有する境界の修正は作成元に反映され、影響する点検済みクリップは作業中に戻ります。
6. 「球を注釈」で画面上の中心をクリックするか、画面外・遮蔽・生きた球なしを入力します。元の注釈は保持し、位置未確定・未確認・追加範囲を追加入力の対象にします。既存の記録も修正でき、「入力を戻す」で元の内容に戻ります。

### シーク時の画像

照合した動画では、すべての保存区間で既存JPEGを直接読みます。ほかのコマは元のPTSと照合して順次一時ファイルに格納します。準備は画面を開いた動画1本ずつ、保存区間の前後を優先します。「高速化中」の未準備部分は元動画を直接デコードするため時間がかかる場合があります。ディスク不足や上限到達などで準備が止まった場合は「一部を直接読込」に理由を表示します。一時領域は動画1本あたり最大2 GiB、直近4動画を保持し、サーバー終了時に解放します。編集結果とZIPの出力はこの一時領域に依存しません。

### 編集データの構成

下記は作業場所からの相対パスです。入力一覧の変更後はサーバーを再起動します。

| ファイル | 用途 |
|---|---|
| `sources/<recording_id>.mp4` | 当時と同一の映像ファイル。取得に失敗した場合は手元の原本を置いて再照合できます。 |
| `source-index.json` | 任意。元動画IDから元ファイルのSHA-256への辞書。元ハッシュのない旧クリップには当時の取得記録から補います。元フレーム番号が欠けた版はクリップID末尾の半開区間と注釈対象範囲で位置を決め、全コマの相対時刻を照合します。 |
| `priority.csv` | 任意。調査時の `web-clip-origins.csv` と同じ `clip_id,multiple_intervals` 列を持つ全件表。`both` を優先します。 |
| `incoming.json` | 任意。新規動画の候補を配列で指定します。MP4を sources に置き、各候補に `recording`（ファイル名から拡張子を除いたID）、`sha256`、`title`、`split`、`start`、`end`（両端を含む元動画フレーム番号）を指定します。候補は追記し、保存済みIDと対応を保持します。 |
| `reviews/<webのdigest>/<recording_id>.json` | 自動保存する正本。元動画単位でポイントID・境界・PTS・余白・旧クリップとの対応・判定・追加入力・残りの元フレーム番号を管理します。別タブと保存が競合した場合、変更は上書きされません。ポイントや追加入力を取り除く前の保存版は同じ階層の `history/<recording_id>/<revision>.json` に退避します。 |

確定区間は「全区間のZIP」から連番に対応したJPEGと `point.json`、`frames.jsonl` を取得できます。「追加分の画像」は同じ形式で未入力のコマだけを書き出します。各行には余白込みの区間内番号、元フレーム番号、元PTSとtime base、split、元の行と旧クリップID（`original`）、追加入力（`manual_native`）、採用する注釈（`annotation`）が入ります。元座標は `xy_native`、出力JPEG上の座標は `xy_image` です。余白と未入力は `annotation=null` です。位置情報のない遮蔽を人が明示した場合は座標なしで入力済みになります。元の空行の理由は推測しません。学習データの置換や外部への送信は行いません。

## データセット閲覧

```bash
ROOT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
./scripts/run_in_repo_venv.sh python -m src.tasks.ball_detection.scripts.review --mode dataset \
  --project-root "$ROOT" --data-root "$ROOT/data" \
  --port 8776
```

[閲覧UIを開く](http://127.0.0.1:8776)。左で dataset（出自の一覧は [datasets](../data/datasets/README.md)）とクリップを選びます。checkpoint・GPUは不要です。

1. 「体系・内訳を見る」で現物のsource・split・frame数とinstance数、入力と教師、派生poseの対応範囲を確認します。
2. Source・Split・注釈状態でクリップを絞ります。注釈状態を選ぶと、該当状態の先頭frameを開きます。
3. 右の「現在のフレーム」で採点対象か参考ラベルかを読みます。観測は緑、補間は黄、遮蔽推定は紫です。座標がない位置不明・画面外も一覧に残ります。
4. 下の「注釈状態へ移動」で前後の該当frameを確認します。再生は選んだ状態で間引かず、全frameを表示します。

体系の説明は[データセット体系](../data/README.md)を参照してください。

### 注釈を点検する

- 一覧の件数は分割ファイルに登録されたクリップ数です。出自を選ぶとファイル構成とメタデータを検査し、開いたクリップの画像索引・注釈を検査します。画像ファイルの検証は最初の画像表示時です。大きい出自は初回に時間がかかることがあります。
- 動画名（Web）や ID、split で絞ってから注釈状態を選ぶと、その範囲だけを順に調べます。途中の件数は下限です。最初の候補から閲覧できます。「停止」で追加の読込を止め、絞り込みをやり直すと同じ版の確認済み結果を再利用します。「体系・内訳を見る」は出自全体（Pose承認済みでは承認分）の集計です。閉じると中断します。右上のカタログ更新は検査結果を破棄して再読込します。
- 「前後に観測あり・不明 1〜3 コマ」は、対象区間で単一の位置不明球が1〜3コマ続き、両側の単一観測球のトラックIDが同じで、区間境界をまたがず隣接時刻差が公称間隔の1.5倍以内の箇所です。「対象区間の空欄」は球の記録が0個のコマです。いずれも誤注釈の確定を意味しません。
- 色帯から任意のコマを開けます。色帯の内訳では重なる状態を「未確認、文脈、複数球、空欄、画面外、不明、推定、補間、観測」の優先順で各コマ1回だけ数えます。注釈状態の検索は状態ごとに独立です。詳細なプレイ区間・教師窓は下の「プレイ区間・教師窓の詳細」を開きます。
- 画像下の f 欄は保存クリップ内の0始まりの番号です。「このコマを別タブで開く」の URL には版、出自、クリップ ID、番号が含まれます。前後比較は最大5コマを同じ範囲で表示します。「自動」は見えている位置を含む範囲、幅指定は現在または近くの単一球の位置を中心とします。比較するコマに単一の位置がない場合は全体を表示します。位置不明のコマに座標は追加しません。
- 「観測点一覧」は注釈対象内で単一球を観測したコマから最大12枚を均等抽出します。「観測順にすべて」で順に確認できます。LATTE-MV の位置は擬似ラベルです。各画像を押すとそのコマに移動します。
- ← / → は1コマ、Space は再生・停止、R は前後最大8コマを再生して元に戻ります。\[ / \] は選択した注釈状態の前後の区間先頭、K / J は前後のクリップ、G は元画像上の注釈表示切替です。入力欄にフォーカスがあるときはキー操作を優先します。
- 「このコマの点検」で5種の判定（数字キー1〜5でも選択・解除）とメモを自動保存します。このブラウザの同じオリジンの localStorage に、データセットの digest・出自・クリップ ID・フレーム番号ごとに記録します。「点検記録」から現在の版の記録に戻る、判定で絞る、絞った結果を JSON に保存することができます。版やポートを変える前に必要な記録を書き出してください。サーバーや元注釈への書込みはありません。

## Player pose・tracking

右の「Player pose / Tracking」で、`data/player_detection/poses-*` のうち同じ出自のデータを選びます。
対応するデータセットがあれば自動で選択され、採用済みの選手だけを標準表示します。
「生成結果」へ切り替えると、未採用・保留を含む全人物のraw trackingを確認できます。
人物枠だけを記録した raw では、枠と ID を表示し、関節点は描きません。
切り替えても現在のフレーム位置は維持します。

姿勢（COCO-17）、人物枠、ID、軌跡は個別にON/OFFできます。色は表示中のIDに対応し、
採用結果では匿名選手ID（P）と対応するraw ID（R）を小さく併記します。IDはクリップ内の対応です。
姿勢はモデルによる推定で、レビューは人物の役割・ID対応を採用するものです。
軌跡は人物枠の下辺中央を最大20コマ表示し、欠損や区間境界で途切れます。
遠くの小さい選手は細い骨格線を優先し、ズームすると顔・関節点も表示します。

一覧のPlayer状態で、採用済み・要確認・レビュー待ち・姿勢生成待ち・未生成・対象外・生成エラーを
絞り込めます。「この結果は未提供」と「0人観測」は区別します。追加クリップにposeが
まだなければ未生成として表示します。更新された結果はカタログ更新ボタンで読み込みます。
閲覧は保存済み結果の読み取りだけで、playerの自動処理を起動・再開しません。

## プレイ区間の候補

クリップを選んで「プレイ区間・教師窓の詳細」を開くと、画像の下に「プレイ／除外候補」「教師窓の被覆」「位置注釈」「選択用の証拠」の
全体タイムラインを表示します。位置注釈は画像上に表示できる座標に対応し、青は実測、
斜線は補間・遮蔽位置推定です。参照用frameの位置注釈も表示します。
選択用の証拠は区間推定に使う条件であり、参照用frameは含めず、位置未確定の球は含めます。
現在frameの注釈種別と証拠から除外した理由を画像と同期して表示します。

全体図では短い欠損が潰れるため、**16／32／64frameの拡大欄**で1frameずつ確認できます。
1frameは最低16pxで、画面が狭ければ横スクロールします。セルのクリックや矢印キーで移動し、
セルのツールチップでframe番号・時刻・注釈状態を確認できます。
「前／次の注釈変化」は位置注釈の有無・実測／推定の変化、「区間境界」はプレイ候補の境界へ移動します。
再生・シークにも現在位置と拡大欄が追従します。frame表示は0始まり、時刻は先頭からの実PTS秒です。
推定条件と件数を併記します。除外候補は非プレイの確定ラベルではなく、
短いプレイや位置教師不足も含み得ます。これは表示機能で、区間の編集・承認・保存は行いません。
区間の計算は[プレイ区間の契約](../data/windows/README.md#プレイ区間レビュー)を参照。

今回のpose承認済みsubsetを確認する場合:

```bash
ROOT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
./scripts/run_in_repo_venv.sh python -m src.tasks.ball_detection.scripts.review --mode dataset \
  --project-root "$ROOT" --data-root "$ROOT/data" \
  --play-poses "$ROOT/data/player_detection/poses-web" \
  --port 8776
```

左の **Pose承認済み** datasetを選びます。pose manifest の出自名と digest に一致する dataset から、
承認された clip を抽出します。pose と画像は同じ data root に置きます。通常の datasetを選んだ場合は全clipの注釈だけから計算し、pose承認条件は適用しません。

## 推論

```bash
ROOT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
./scripts/run_in_repo_venv.sh python -m src.tasks.ball_detection.scripts.review --mode inference \
  --project-root "$ROOT" --data-root "$ROOT/data" \
  --outputs-root "$ROOT/outputs/ball_detection" \
  --checkpoints-root "$ROOT/ckpt/ball_detection" \
  --port 8777
```

[推論UIを開く](http://127.0.0.1:8777)。閲覧と同時に使う場合は別ターミナルで起動します。

1. 左でcheckpointを検索・選択します。モデルの最小窓に足りないクリップは候補から外れます。
2. dataset・クリップを選び、右で開始フレーム・フレーム数・検出しきい値を指定します。
3. DeviceをCUDAにして推論を実行します。CPUで試す場合はCPUを明示選択します。GPU要求は[共有キュー](../../base/visualization/README.md#web-uiのgpu実行)で実行されます。
4. 中央で再生・シークし、GTと予測位置を比較します。右でprobabilityレイヤーを選ぶとheatmapも確認できます。

## 表示操作

画像上部の「ボールの印」で小・標準・大を選べます。中心点が保存位置を示し、暗い縁を付けた輪が位置を強調します。輪は球の大きさや位置の誤差を示すものではありません。ズームしても画面上の印のサイズは変わりません。予測は少し大きい赤い輪で区別します。

シークバーのドラッグ中は途中のコマを間引いて表示し、離した位置を優先して読み込みます。通常再生中にシークしたり、前後のクリップへ移動したりすると移動先から再生を続けます。一時停止中はそのコマに留まります。1コマ送りは常に停止します。

ドラッグで画像を移動、ホイールでズーム、フィットで全体表示へ戻します。下部で再生・一時停止・シーク・速度を調整し、ダウンロードボタンで表示PNGを保存できます。

再生速度は「毎秒表示するコマ数」です。たとえば元動画が60fpsでも、25fps指定では
全フレームを毎秒25コマずつ進めます。先読みが追いつかない場合はフレームを飛ばさず、
「読み込み待ち」を表示します。実測fpsは直近約2秒の表示更新から算出します。
ブラウザーのタブを隠すと一時停止します。

## パスと注意点

- `--data-root`は**`data`**です。実体は`data/ball_detection/<dataset>`です（出自の一覧は [datasets](../data/datasets/README.md)）。
- 推論窓の長さはモデル・クリップ長に制約されます。
- 未レビュー・未確定・推定ラベルのフレームは採点対象外です。一致検出がない平均距離はN/Aで、誤差0ではありません。
- 別の保存先を使う場合は各root引数を実際の絶対パスに置き換えます。
- ポートが使用中なら`--port`を空き番号へ変更し、その番号のURLを開きます。終了はCtrl+Cです。

[データ・checkpointの契約](../README.md#データセットレビュー--推論ui) / [共通画面・HTTP API](../../base/visualization/detection/README.md)

## 発表用の単一パネルGIF・MP4

既存の `scripts.visualize` で `visualization.layout=overlay` を指定します。
保存RGBを `visualization.overlay.output_width`（既定960）へ縦横比を保ってresizeし、
推論位置だけを重ねます。文字・header・補間点は描かず、不可視frameでは元画像だけを表示します。
既定のマーカーは案Aの細い輪＋中心点＋薄いglowです。モデル入力の解像度は変更しません。

```bash
.venv/bin/python -m src.tasks.ball_detection.scripts.visualize \
  visualization.layout=overlay visualization.overlay.output_width=960 \
  visualization.clip_id=tracknet/game1/Clip1 visualization.max_frames=90 \
  visualization.fps=15 \
  'run.output_dir=ball_detection/visualize/presentation/ball_2d/${tennis_run_id:}' \
  'visualization.save=${run.output_dir}/ball_2d.gif'
```

clip の途中の区間は `visualization.start_frame`（0始まり、既定0）と
`visualization.max_frames`（その位置からの最大frame数）で指定します。たとえば
`visualization.dataset_dir=ball_detection/meiji visualization.clip_id=meiji/video_000/clip_000/cam1 visualization.start_frame=200 visualization.max_frames=100`
はframe 200〜299です。負の開始位置・clip末尾以降・モデル窓より短い区間は拒否します。
モデル入力・MDDの前処理はclip全体と同じ経路です。

### 元動画の速度とマーカー案の比較

`visualization.fps=null` は dataset に記録された元動画のfpsを使う指定です（overlayのみ）。
`visualization.overlay.frame_stride` は**推論後の描画だけ**を間引き、GIF・MP4のfpsは
元動画のfps / strideになります。モデルは選択区間の全frameを、元の順序と時間文脈で推論します。
たとえば59.94006fpsの1010frameをstride=2にすると、505frame・29.97003fpsで
約16.85秒の1x再生になります。端数の区間では最後の表示もstride分だけ保持します。
数値の `visualization.fps` は従来どおり指定した表示fpsを使います。

```bash
.venv/bin/python -m src.tasks.ball_detection.scripts.visualize \
  visualization.layout=overlay visualization.dataset_dir=ball_detection/meiji visualization.clip_id=meiji/video_000/clip_000/cam2 \
  visualization.start_frame=0 visualization.max_frames=null visualization.fps=null \
  visualization.overlay.output_width=960 visualization.overlay.frame_stride=2 \
  'visualization.overlay.styles=[ring,trail]' \
  'run.output_dir=ball_detection/visualize/presentation/ball_2d/${tennis_run_id:}' \
  'visualization.save=${run.output_dir}/ball_2d.gif'
```

`overlay.styles` は `point`（従来の輪）、`ring`（案A、既定）、`trail`（案B）の重複しないリストです。
複数指定すると、**1回の推論を共有**し、保存先の `ring/ball_2d.gif`、`trail/ball_2d.gif` と
同名の `.mp4`、各 `manifest.json` を出力します。1種類だけの場合は指定したGIFパスと
同名の `.mp4` へ保存します。overlayは両形式を必ず出力し、スライドではMP4を使います。

案Aは `overlay.ring` で、半径9・線幅2・中心点半径2・glow半径3・opacity 0.12を明示します。
案Bは `overlay.trail` で、点半径4・線幅2・長さ8（元動画のframe数）・最大opacity 0.55を明示します。
マーカー寸法は出力幅960を基準に比例させ、色は共通の `draw.pred_color_rgb` を使います。
軌跡は古いほど薄く、**予測のない元frameで切ります**。表示を間引いても欠測をまたいで結びません。
不可視frameではマーカーも軌跡も描かず、文字・補間点は追加しません。
manifestには全推論frame、表示frame、元fps、描画stride、出力fpsとstyleを記録します。

GPU推論は[共有キュー](../../../../.agents/skills/training-queue/SKILL.md)へ登録して実行してください。
worktreeでは実データの `paths.data_root` とcheckpointのrootを絶対パスで指定します。
checkpointは `visualization.checkpoint` の `role`（`artifact` / `checkpoint`）と `path` で
保存先を明示します。既定の参照は従来どおりartifact root配下です。

overlayではGIFの隣に `manifest.json` を保存します。dataset digest・clip の注釈と画像・checkpointの
SHA-256、コードのcommitと未コミット変更の有無、解決済みconfig、frame名・frame範囲（stopは含まない）、
映像と予測の由来区分 `measured` を記録します。予測点は実データへの推論結果であり、GTではありません。
`outputs.gif`・`outputs.mp4` に両ファイルのパスとSHA-256を記録します。
MP4は共通の `src.utils.video.writer.VideoWriter` で、GIFと同じ描画frame・fpsを
H.264へエンコードします（writer既定のCRF 17）。GIFの表示時間は共通writerの10ms単位に量子化されます。
MP4のyuv420p形式には偶数の幅・高さが必要で、不正な寸法はwriterが拒否します。

既定の `visualization.layout=grid_2x2` は従来の4パネル・文字・モデル入力解像度・12fpsを維持します。
4パネルの装飾設定は `visualization.layout.<項目>` から `visualization.grid.<項目>` へ移しました。
不明なlayout名は実行前に拒否します。

## 学習画像のプレビュー

拡張の比較と heatmap の表示は出自別に連続窓を列挙します。画像と注釈は同じ camera-clip から読みます。
[学習時の座標変換と評価参照](../data/README.md#教師と評価参照)に合わせ、全ての出自で各軸の両端の画素中心を対応させます。
観測点と画面外の球が同じ frame にある場合、観測点を表示しても単一球の評価参照には使いません。
動画プレビューで人工遮蔽の基準に使うのは、窓の両端を除いた採点可能な観測点です。

表示に使う画像 shard の SHA-256 を初回読込前に照合します。画像・動画・集計結果と Hydra のログの
出力先は入力 dataset の外に指定してください。入力先へのシンボリックリンクも拒否します。
プレビュー・推論動画・注釈比較で `paths.output_root` が相対パスの場合は、
`paths.project_root` を基準に解決します。Hydra のログは実行ごとの出力先の `hydra/` に保存します。

~~~bash
.venv/bin/python -m src.tasks.ball_detection.scripts.preview --kind spatial preview.dataset_dir=ball_detection/web
.venv/bin/python -m src.tasks.ball_detection.scripts.preview --kind heatmaps preview.dataset_dir=ball_detection/tracknet
~~~

## モデル候補とCodex確定注釈の発表用比較

Web dataset 内の clip と保存した候補を元動画 SHA-256、frame 数、元解像度で照合します。
候補 cache は campaign 内の cache/cands_ball に置き、ファイル名は clip ID の末尾に .json を付けます。
次の例では CAMPAIGN_DIR にその campaign の絶対パスを指定します。

~~~bash
.venv/bin/python -m src.tasks.ball_detection.scripts.visualize_annotation_correction paths.campaign_dir="$CAMPAIGN_DIR"
.venv/bin/python -m src.tasks.ball_detection.scripts.visualize_annotation_correction paths.campaign_dir="$CAMPAIGN_DIR" mode=rank clip_id=null frames.range=null
~~~

既定では dataset_dir=ball_detection/web の JPEG を使います。元動画で描画する場合は
frames.source=video と frames.video に DATA root 相対の MP4 を指定します。
元動画の SHA-256、寸法、fps、time base と全 PTS の一致が必要です。

`ranking.json` はcandidate cacheとprocessed注釈が揃う全clipのclass別frame数と入力hashを記録します。
4種類の変更がすべてあるclipを先にし、変更frame比率の降順で並べます。
候補の順位を並べ替えたり、欠落frameを補ったりしません。
別のclip・区間の採用は、ランキングと短いプレビューを見て利用者が決めます。

帯は未確認＝灰、順位変更＝黄、位置指定＝橙、追加＝緑、除去＝赤です。
一致・双方なしは無色で、距離は `radius_px=8` を1920px幅の基準から元画像幅へ換算します。
球が複数ある場合はtrackごとに判定し、除去→位置指定→追加→順位変更→一致の順で優先します。
座標のない球も除去／双方なしの判定に含みます。未確認frameの右側には何も重ねません。
左は最上位を白円、2・3位をscoreに比例した濃さの点で示します。
右は可視＝緑の塗り円、遮蔽＝破線円、補間＝中空円です。
変更classの連続区間の開始から0.3秒で矢印を伸ばし、枠を0.4秒点灯します。

`playback.hold_on_change_frames=0` が既定です。正数を明示した場合だけ、変更のある各frameを
指定数だけ追加複製します。manifestに元frameとの全対応と複製数を残します。
MP4・GIF・class別の先頭静止画・manifestを共通exporterで書き出し、既存の出力先は拒否します。
manifestは入力・checkpointのhash、git commit、解決済みconfigと由来を記録します。
左右の結果と帯は実データ (`measured`)、矢印・枠は説明用の図示 (`schematic`) です。

## データセット統計

BallのDataset Reviewでdatasetを選び、画面上部の「データセット統計」を開きます。
比較stride、採用範囲のstride、位置分布の分割数、pose候補閾値を確認し、「統計を計算」を押します。
CPUで進捗を表示しながら計算します。poseも調べる場合は`--play-poses`で起動し、Pose承認済みdatasetを選んでください。

source・split・対象範囲で絞り込むと、位置分布、領域間遷移、注釈構成、stride比較を確認できます。
「分布統計」で全サンプルの分布とclip間の分布を切り替え、指標名で検索できます。
clip一覧は速度・欠損・補間・pose候補で並べ替え可能です。clip詳細には原注釈のissues/notesと確認候補を表示し、
frameボタンや軌跡の点をクリックすると画像レビューへ移動します。

設定変更後は再計算してください。同時に計算できるのは1件で、最新の結果だけ保持します。
取得できない情報は理由と未定義値で表示します。指標の定義・分母・制約は
[統計仕様](../dataset_statistics/README.md)を参照してください。

統計画面では、数値表の前に次のグラフを表示します。

- 球注釈の構成：source／対象範囲を切り替える100%積み上げ。分母は球注釈数です。
- 欠損・補間・速度の分布：P5–中央値–P95と平均。全サンプルとclip中央値の分布を切り替えます。
- 位置・動き：位置割合、セル別平均速度、累積移動量と平均変位の矢印を切り替えます。観測なしは斜線で、実測ゼロと区別します。
- stride比較：窓数と一意frame被覆率を別パネルで表示。分母と縦軸の拡大を選べます。
- pose：関節別の速度・相対速度・一瞬の突出をP5–P95で比較します。
- clip散布図：速度P95と欠損長P95から確認対象を探し、クリック／Enterで詳細へ移動します。

ホバーまたはキーボードフォーカスで元の数値・有効件数を表示します。「SVG保存」で軸・単位・凡例を含むベクター図を保存できます。
窓内位置の教師／欠損率のグラフは「32frame窓の位置別グラフ・詳細数値」にあります。
狭い画面では図の領域内を横スクロールできます。分位点からヒストグラムや四分位範囲を推測して描く処理はありません。
