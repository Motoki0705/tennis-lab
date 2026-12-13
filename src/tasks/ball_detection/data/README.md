# Ball Detection のデータセット体系

Web・TrackNet・Meiji の独立 dataset の保存形式、読込、検証は
[出自別ボールデータ](datasets/README.md)を参照してください。

## 学習・評価の選択

両経路とも [選択設定](selection.py) で `datasets` を宣言順に開き、各 dataset の clip 順と split を維持します。
`name` は `tracknet`、`meiji`、`web` から重複なく選び、`root` は data root からの相対パスにします。
Meiji の `recording_kinds` は `[3cam]`、`[4cam]`、`[3cam, 4cam]` から選べます。省略時は両方です。
任意の `recording_ids`、`clip_ids` は収録 ID・完全な clip ID のリストです。指定した ID が揃わないときは停止します。
`clip_limit` は選択後の先頭からの件数で、`clip_ids` と併用できません。

[ConvNeXt の設定](../configs/data/rgb_sequence.yaml) は TrackNet、Meiji 3cam、Web の先頭 1,034 件の順で計 1,300 件です。
Web の `clip_limit` を null にすると全 1,800 件になります。長系列の既定例は [temporal_data.yaml](../configs/temporal_data.yaml) です。
Web の集計名には `chat_annotation` を使い、従来の端数配分と抽選順を維持します。
ConvNeXt で全 Web と Meiji 4cam を 2 対 1 にする例を示します。

```bash
.venv/bin/python -m src.tasks.ball_detection.scripts.train --stage convnext_heatmap \
  paths.data_root=/absolute/data \
  'data.datasets=[{name:web,root:ball_detection/web},{name:meiji,root:ball_detection/meiji,recording_kinds:[4cam]}]' \
  'data.train_sampling.source_weights={web:2,meiji:1}' data.teacher=observed_only
```

`source_weights` は選択した全 dataset の正の重みを指定します。ConvNeXt は `train_sampling` の窓数を最大剰余法で配分し、
重みが null なら等比、`train_sampling` 自体が null なら全候補窓をシャッフルします。
長系列は [共通 pack と評価窓](windows/README.md) を使います。混合比はいずれも train だけに作用します。
val/test の clip を抽選で増減させることはありません。

## 教師と評価参照

[教師判定](teacher.py) は frame ごとに点列、位置の有効性、heatmap の正例・負例・対象外、各損失の重み（有効 1、対象外 0）、
単一観測点の評価参照を返します。`teacher` の既定は `observed_only` です。train に限り `observed_and_interpolated`
で補間を、`located` でさらに遮蔽推定・推定・候補支持を採用できます。未解決、未レビュー、4cam の画素中心範囲外と
画面外申告付き推定は対象外です。4cam は各軸で両端の画素中心を対応させ、保存座標とモデル入力座標を相互変換します。
native 座標への復元も 4cam は各軸の端点、他の収録は幅の比を使います。

| 条件 | ConvNeXt | 長系列 |
|---|---|---|
| 位置のある採用点 | 複数の peak を合成。除外点種を 1 つでも含む frame は対象外 | 注釈対象内の単一球のみ |
| Web の確認済み空行 | 注記付き・参考区間も負例 | 注釈対象内で注記を trim して空の場合のみ負例 |
| TrackNet の不可視による空行 | 負例 | 負例 |
| 明示した画面外 | peak を加えず、ほかに採用点がなければ負例 | 注釈対象内の単一球のみ負例 |

ConvNeXt の train/test は教師のある窓だけを使います。val は教師の有無によらず実画像で末尾を補い、
窓より短い clip や stride による隙間を拒否します。候補 recall の参照は単一 observed だけです。
実験記録と再開条件は[学習手順](../training/README.md)を参照してください。

## 公開・レビューの既存入力

既存のレビュー入力は、`data/ball_detection/<version>` の統一ball frame storeです。
増分公開されたversionではcomponentを分け、`data/ball_detection/<version>/frames/`を開きます。
snapshotの公開・導入・復旧は[増分公開API](../generate_dataset/frame_store/publishing/README.md)を参照してください。
既存snapshotから別versionの可搬subsetを作る場合は[配布store API](distribution/README.md)を使います。
RGB shardを複製・hardlinkせずに配布ファイルと全量の内容manifestを準備できます。
現物のversion・件数・source/split内訳はレビューUIの「体系・内訳を見る」で確認します。
その画面は検証済みindexから集計するため、READMEへ件数を重複管理しません。

| 系列 | コード対応・保存先 | 入力と教師 | 用途・制限 |
|---|---|---|---|
| 統一ball frame store | `ball_detection_frames.v1` / `v2`。`BallFrameStore` がschemaを検証 | 1カメラの連続RGB JPEGと、point_kind付き2D ball注釈。全フレームを保存 | 公開済みデータの参照・品質レビュー |
| 元動画active_ball snapshot | `ball_detection_frames.v4`。注釈schema v3やsnapshotの版名とは独立 | native RGB JPEG、元v3全体、位置あり推定を含む明示教師maskと均一重み | `BallFrameStore` で公開snapshotと元注釈を参照 |
| 派生player pose store | `ball_detection_player_poses.v1`。`data/ball_detection/*/manifest.json` と保存済みcampaign artifact | ball storeのRGBからモデル推定した2D pose・人物枠・クリップ内選手/raw ID | ボールレビューの補助表示。ボール教師や独立したpose GTではない。manifestの元ball store hashとclipの対応を検証して表示 |

`tracknet`・`meiji`・`chat_annotation` は3つの出自であり、3つの学習データ形式ではありません。
JPEG形式では生成後のstore利用に元動画・元画像は不要です。
`v3`は旧JPEG clipと、新規のprepared MP4を保持するclipを混在できます。
動画はsnapshot内の`media/`へ不変hardlinkし、外部の元動画pathには依存しません。
publication時に全native frameを従来と同じQ90 JPEGへ変換して、frameごとのhash・長さだけを保存します。
動画 reader は要求された窓の画像をPTS照合して再生成し、hash一致後にOpenCV/nvJPEGへ渡します。
追加resize・frame削減・JPEG品質変更はありません。codec環境が違う場合も黙って代用せず停止します。
永続JPEG cacheは作らず、workerあたり一窓とdecoder bufferまでを保持します。
既存の`offset/length`はvideo clipでは仮想JPEG列上の位置であり、MP4のbyte rangeではありません。
物理payloadの場所は`BallFrameStore.image_path()`、video窓は`read_video_window()`を使用します。
`v3`の教師maskは`v2`と同じで、旧clipの画素・教師・splitは保持します。

## 既存sourceと教師

| source | store生成の入力 | clipとsplitの単位 | レビュー時の注意 |
|---|---|---|---|
| TrackNet | 配布画像列と`Label.csv` | clipは`Clip*`、splitはgame | 配布releaseに記録されないfpsは生成設定で明示。既存shardを使う閲覧と、原本を要する再生成を区別 |
| Meiji | multi-camera動画と保存された外部ball注釈 | clipは1カメラの連続列、splitはvideo | camera IDを保持。3カメラのclip数と元video数は異なる |
| Chat annotation | 保存済みball annotationとprepared clip動画 | clipはprepared clip、splitは元YouTube動画 | 注釈の状態と所有範囲を保存。`is_target=false`の文脈区間も注釈対象に含み、教師の採点可否とは別 |

入力位置・split設定・新規生成先は[生成設定](../configs/generate_dataset.yaml)、
正規化された注釈schemaと座標系は[store.py](store.py)、各sourceの変換は
[生成reader](../generate_dataset/frame_store/sources)を参照してください。
保存画像が縮小される場合、座標も同じwidth-ratioで変換されます。画面の位置は保存画像pxです。

レビュー画面の「教師の正例」「教師の負例」「教師対象外」「未レビュー」は、
[レビュー判定](annotation_states.py)のobserved-only方針から求める互いに重複しないframe区分です。
point_kindの件数はinstance数です。複数球を含むframeでは、観測点があっても
他の位置不明・推定instanceによりframe全体が採点対象外になる場合があります。
source名や`observed`というkindだけでは、注釈者や注釈品質が独立に保証されたとは判断できません。

`v2`は採用時の教師maskを[teacher_masks.py](teacher_masks.py)の2列で保存します。
`teacher_heatmap`は0=対象外、1=負例、2=正例、`teacher_coordinate`は0=対象外、1=単一観測球です。
両列255は既存clipの解釈を維持する明示的なlegacyモードで、clip内ではモードを混在できません。
新規採用clipでは、未レビュー・文脈・未解決・補間・遮蔽推定・採用を妨げる注記を教師へ昇格させません。
レビュー済みの空frameでも、不在が確定しなければヒートマップの負例にはなりません。


`annotated`・元の座標・point_kindはレビュー事実として保持し、maskと混同しません。
レビュー画面の教師区分でmaskを適用します。
clipの意味的hashには明示maskも含める一方、legacyモードの既存clipは元のhashを保ちます。
`v2`でmask欠落・不正・注釈との矛盾があれば読込みを失敗させます。
既存生成CLIは引き続き`v1`を出力し、ここで既存storeを書き換えることはありません。

同じversionに追記されたstoreは、version名だけでは同一内容と判断できません。
`metadata.json`の`append_history`と`index.npz`を確認します。
派生pose storeはmanifestの元snapshotへ固定されており、元snapshot後に追加されたclipへ
poseを補完しません。採用済み・要確認・レビュー待ち・未生成・対象外・生成エラーを区別します。
画面は保存結果を読むだけで、生成やレビューcampaignを再開しません。

旧Web/static/temporal・staged・SSL収集の学習入力は、
[`515370dfc9a09012d8201e497a89b884d2b07c9e` の整理](https://github.com/Motoki0705/tennis-lab/commit/515370dfc9a09012d8201e497a89b884d2b07c9e)で廃止されています。
旧版や旧原本が手元にないことを、現行レビューUIの不足データとは扱いません。

新規生成・split変更には新しいversionを明示し、既存データを閲覧だけのために作り直さないでください。
