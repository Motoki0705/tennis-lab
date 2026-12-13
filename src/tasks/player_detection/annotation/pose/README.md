# 修正bboxからの追跡・ID・pose公開

注釈用検出の再実行はしない。`corrected.py` が採用bbox revisionと対応するWebの保存画像を照合し、
修正・手動追加した実観測をCLIP-ReID → poseなしStrongSORT++/AFLinkへ渡す。
実観測のbbox・観測ID・frame/source PTS・bbox hash・score由来を保存する。
手動bboxのscoreはmissingのままとし、model scoreを捏造しない。
[person_tracking](../../../person_tracking/README.md)の生成profileは変更しない。
trackerが確定trackへ出さなかった実観測も、独立したレビュー行として残す。

## 保存済みのposeとレビュー

レビュー用の保存先は `data/player_detection/poses-{web,tracknet,meiji}/`。
[画像dataset](../../../ball_detection/data/datasets/README.md)と同じdata rootに置く。
各ディレクトリは承認したclipだけの集合でもよい。再推論と生成campaignの復元は不要。
[reader.py](reader.py) の `PlayerPoseStore.open(directory, data_root)` は `manifest.json` の `ball_dataset.name` から
`data/ball_detection/<name>` を開く。TrackNetとMeijiは記録したdataset digestを照合する。
Webは同じルートにclipを追加できる。公開時の全体digestは来歴として残し、利用時には
対象clipのID・寸法・時刻・split・元注釈・JPEGの内容を照合する。
`read_clip(clip_id)` は採用後の配列、`observations(clip_id)` はraw・レビュー・採用結果と画像の参照を返す。

| 保存物 | 内容 |
|---|---|
| `manifest.json` | 出自、dataset digest、clip ID、寸法、fps・time base、元動画・元注釈・JPEGのSHA-256、frame番号・PTS・区間とJPEGのbyte範囲などのdigest、各成果物のSHA-256 |
| `clips/*.npz`、`reviews/*.json` | 採用後のframe×選手配列、raw ID区間の判定とレビュー画像名 |
| `raw/<key>/` | 生成記録、入力の画像識別、人物×frameの `tracks.npz`、`evidence/` にレビュー済みの画像一覧 |

`<key>` は画像datasetと同じくclip IDの `/` を `+` に置換した値。
`raw_kind=boxes` はrawの人物枠と追跡情報だけがあり、`keypoints` はrawの関節点もある。
採用後の関節点はどちらも `clips/` にある。未観測は `detection_rows=-1` で、人物枠を補完しない。
[person trackingの閲覧方法](../../../person_tracking/review/README.md)と
[ball reviewの人物表示](../../../ball_detection/visualization/review/players/README.md)を参照。

## 固定入力とAPI

共通の `AnnotationLayout.production()` と `ArtifactRef` を用いる。annotation rootや
公開versionは自由な実行時pathではなく、production planとrole rootから決定する。
数値閾値をここで決めず、`PosePolicy(presence_threshold, chunk_frames)` をplanの
player/pose `generation_policy` に固定する。存在率の分母は明示的に `reviewed=True` の対象frame、
分子はそのうち画面外の点種・画面外申告を除いて球の記録があるframe。全対象frameが確認済みで
存在率が閾値以下なら理由付き対象外とする。処理済みでも `reviewed=False` または `None` の対象frameが
あればclipを保持し、確認済みの分母が0なら存在率を未定義とする。

1. `pin_input(layout, BboxInput(id_review=..., web_dataset=...))` でWebの `hashes.json` のdata参照を検査する。
   戻り値は `PinnedBboxInput` の参照で、bbox採用revisionと対象clipのJPEG、index、注釈、メタデータ、
   splitを固定する。Web追記後もこれらが一致すれば、過去の公開receiptと累積公開のbaseを検証できる。
   `id_review` はbbox workerの `WorkOutcome.receipt`（`IdReviewBinding`）。版・観測ID・画像証拠を再検証する。
   `chat_annotation/<video_id>__<canonical clip ID>` を開き、元動画・media・寸法・native frame/PTS・対象区間を照合する。修正bboxには原寸のJPEGを使う。
2. `track_corrected(..., models=TrackingModels(clip_reid, aflink), extractor=..., aflink=...)`。
   poseなし `FeatureExtractor` を注入する。入力・重み・profile・CLIP-ReID正規化の版ごとに追跡receiptを保存する。
   campaignを再開するときは生成時の版を照合する。旧版で生成したcampaignから追跡をやり直す場合は、
   同じ固定bbox入力で新しいcampaignを作る。承認済みの教師は固定参照を通して読み込める。
3. `IdentityReview(tracking, decision, images, required_sheets)` を保存する。
   decision形式は [reviews.py](reviews.py) の `REVIEW_SCHEMA`、画像レビュー指示は [WORKER.md](WORKER.md)。
   全実観測を区間ごとにplayer/non_player/duplicate/unknownへ分類し、匿名 `player_N` を割り当てる。
   画像refとdecision、全観測coverage、同時ID衝突、重複の相手を検証する。
4. `finalize_review(layout, identity_review_ref)`。承認済みID判断を最終bboxへ戻し、入力revisionをsealする。
   非選手・重複の観測履歴は残し、教師から除く。追加bboxも維持する。
   教師maskと観測ID→匿名IDを `FinalReview` に固定し、ID確定後の中断は同じ入力で回復する。
5. `generate_pose(layout, final_review_ref, policy_ref=..., weights=..., model_factory=..., reuse=...)`。
   承認実観測だけにViTPoseを呼ぶ。非選手・重複・推定/補間・欠測には呼ばない。
   clip/media/native frame/PTS/JPEG bytes/bbox revision/最終labels/IDレビュー全体/選択/重みを照合する。
   同一identityのapproved結果のみ再利用できる。chunkの完了receiptがない部分だけを再実行する。
6. `PosePublisher(layout).publish(PosePublicationRequest(plan=..., web_dataset=..., image_clip_ids=..., results=...))`。
   planの `player_detection/<version>/player_pose` へ不変snapshotを原子的に公開する。
   既存pose snapshotはplanのbaseから保持し、追加結果だけを渡す。要求したWebのclip IDを既存分と追加分が重複なく被覆する必要がある。
   `validate_pose_receipt(layout, receipt_ref)` で公開済みの `PoseSnapshot` と参照先を検証する。
   各clipの `result` は `validate_result(layout, result)` で検証し、採用した配列を取得できる。

GPUモデルの構築・使用は必ず共有training queueのallジョブで行う。APIのモデル注入は
CPU合成テストにも使うため、実モデルのadmissionは呼出し元が担当する。
低位のcampaign実行入口もtask配下へ移設した。`generate-clip` は `corrected_inputs` に
clip ID→`BboxInput` refがない場合、モデルをロードする前に停止する。
CLI入口は `.venv/bin/python -m src.tasks.player_detection.annotation.pose`。
`init --campaign <絶対パス> --config <JSONの絶対パス>` の設定で `source`（web・tracknet・meiji）、
`image_root`（その画像datasetの絶対パス）、`dataset`（新しいpose出力の絶対パス）を指定する。
`reuse_dataset` を指定すると、同じ出自で画像と時刻・注釈の一致する採用済みclipを再利用できる。
`corrected_inputs` に指定した参照と、旧rawの入力・生成記録の両方が一致する場合だけ再利用する。
入力指定があって旧記録に由来がない場合や修正済みの枠が異なる場合は新規生成に回す。
Webだけが修正bboxからの新規生成に対応する。TrackNetとMeijiでは計画作成・採用済みclipの再利用・閲覧に対応し、
`orchestrate` は新規生成の必要な計画をqueue投入前に拒否する。
IDレビューの承認時に起動記録から提出画像のSHA-256を固定し、公開前とコピー時に再照合する。
新規公開と再利用のどちらでも、保存したファイルを `PlayerPoseStore` で検証してからmanifestを承認済みに更新する。
`--index` は固定済みの作業計画内の項目を選ぶ。画像はその項目のclip IDで取得する。
#1088の公開・学習連携では、上記の固定plan・共通publication receiptを使用する。

## 状態と保存物

`needs_review` / unknown ID は保留で、最終教師・poseの公開を拒否する。
承認済み `FinalReview` だけでpose resultがなければ未生成である。
`PoseResult.status` は `generated` / `reused` / `not_applicable` を区別し、対象外理由を必須にする。
公開済みは共通publication receiptで判断する。公開検査では全依存refとreceiptの追加/既存membership、
採用receipt・plan・結果との一致を再検証する。結果の配列は理由付き対象外の場合だけ `None` になる。
画像はballの既存JPEG shardを参照し、pose出力には複製しない。

bbox教師の累積公開は [generate_dataset/publishing](../../generate_dataset/publishing/README.md) が担当する。
存在率によるpose対象外でも、bboxの正例・確認済み負例を公開できる。

CPU合成テストは `tests/integration/tasks/player_detection/test_annotation_publication.py`。
修正/追加bbox、score由来、ID保留、推定除外、identity差異、chunk再開、ID seal後と
公開rename後/receipt前の障害を検証する。実モデルの画質・追跡品質・閾値の採用判断は本番受入で行う。
