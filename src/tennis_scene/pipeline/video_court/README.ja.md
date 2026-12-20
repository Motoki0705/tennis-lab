# 動画共有コート成果物

[English](README.md) · [简体中文](README.zh-CN.md)

既定の `court_kp.mode=clip` は維持する。`video_shared` は明示したdataset・video・cameraごとに共通Hを作る。モデル候補を初期値に複数frameのRGB白線を測り、線の有限端とセンターサービス線で対応を確かめる。同等の解から線残差で1つを選び、Hの係数は平均しない。幾何と単位は[共有幾何](../../../tasks/court_detection/geometry/video_shared/README.ja.md)を参照。

現在のbuild入力はhashを固定した**凍結モデル候補**。新たなモデル推論は呼出側の責務で、入力不足時にモデルへ切り替えない。CPUだけで準備できる。

`court_kp.video_shared` で取得方法を明示する。

|項目|build|load|
|---|---|---|
|`action`|`build`|`load`|
|`directory`|ARTIFACT root相対のstore|同じstore|
|`dataset_id`, `video_id`|対象ID必須|対象ID必須|
|`request`, `request_sha256`|ARTIFACT相対のrequestとhash|`null`|
|`artifact_digest`|`null`|準備APIが返したdigest|
|`rebuild`|明示再計算・破損修復を許可|`false`|

通常の単一clipコマンドに、例えば次を追加する。

```bash
court_kp.mode=video_shared \
court_kp.video_shared.action=load \
court_kp.video_shared.directory=tennis_scene/court_shared/match \
court_kp.video_shared.match_id=match_001 \
court_kp.video_shared.artifact_digest="$ARTIFACT_DIGEST" \
clip_id=match_001/clip_000
```

build requestは次のfieldだけを持つ。

```json
{
  "schema": "video_court_build_v2",
  "profile": "temporal_rgb_candidate_consensus_v1",
  "match_directory": "tennis_multiview/matches/match_001",
  "candidate_manifests": {},
  "seed_clip_ids": null,
  "fit_clip_ids": null,
  "bootstrap_clip_ids": null,
  "fit_numerators": [1, 2, 3],
  "diagnostic_numerators": [0, 2, 5],
  "denominator": 5,
  "workers": 1
}
```

`candidate_manifests` には**全**cameraの `{path, sha256}` 参照をARTIFACT root相対で指定する。clip選択がnullなら同じvideoの全clip。明示した選択では空・重複・別video・不明IDはエラー。frameは `floor(numerator*(N-1)/denominator)` で選び、重複するsource frameを拒否する。bootstrapがnullならfit対象の先頭・中央・末尾clipを使う。

候補ファイルは `court_seed_manifest_v1` で、dataset/video/cameraの範囲、`size_wh`、`provenance`、`candidates` を持つ。各候補は `candidate_id`、`clip_id`、`frame_index`、crop画素の `matrix`（またはnull）、`model_accepted`、`region_xyxy`、`source_sha256` を記録する。provenanceには `source_frames["<clip_id>/<frame_index>"] = {media_sha256, rgb_sha256}` が必須で、準備時に実際の動画とdecode後のRGBへ照合する。有限な不採用モデルHは初期値に使えるが、失敗したsolveを作り出すことはない。

共通APIは `prepare_video_court(config, resolver, code_identity=...)`。返された成果物を各 `ClipExecution` の `standard_definition(..., video_court=artifact)` に渡せる。orchestratorは単一clipと既存dataset入口で準備・束縛する。`run_video_batch` は複数clipの計画を組む前に取得し、対象の全clipへ束縛する。設定方法は[一括CLIの案内](../../README.md#登録済みクリップでのモデル一括評価)を参照する。

`run.json` はbundleとcameraのdigestを記録する。loadではCourt checkpoint、検出、build、暗黙修復は不要。camera内容hashがclipのcourt node identityへ入り、bundleのcamera参照がdataset marker identityへ入る。1cameraの変更はそのcourtと依存nodeを無効化し、同じ実装の人物・ボールrootは再利用できる。既存のPython全体fingerprintによる実装変更時の全cache無効化は維持する。

共通H不成立は失敗。整合する3px超はwarning、信頼できる測定変位が平均10px超または最大25px超なら失敗する。`court_kp.video_shared.unobservable_policy: warn|fail` で検査不能の扱いを明示する。既定の `warn` は検査不能・線の矛盾を理由とframe付きの警告として共通Hを使い、`fail` は厳格な失敗判定を維持する。確かな閾値超過はどちらも失敗。閾値は1920×1080からscaleする。clipの途中でcameraが動いた場合、自動では検出されないことがある。区間分割・局所Hへの置換はしない。

共有観測はschema v3で、frame 0へ適用した座標と動画来歴を持つ。校正は直接のframe 0観測と呼び替えない。固定幾何import・direct annotation・旧ball3d readerは共有来歴を明示的に拒否する。

## 共通Hを変えずに診断を差し替える

`drift_build.build_video_drift` は、元の成果物・全clipの `ClipSource`・`frame_plan[camera][clip]` の明示frame一覧・来歴・`DriftConfig` を受け取るCPUの準備API。全camera/clipを要求し、動画hash・所属・時間軸を検査して、計測後にも照合する。Hを再fitせず、別storeへ[線offsetによる診断](../../../tasks/court_detection/geometry/video_drift/README.ja.md)を保存する。frameと除外集合は呼出側で評価前に固定する。

元の共通Hを `action=load` し、次の2つを両方追加すると新診断を使う。

```bash
court_kp.video_shared.drift_directory=tennis_scene/court_drift/match \
court_kp.video_shared.drift_digest="$DRIFT_DIGEST"
```

両方省略すると明示的に元のv1埋込み診断を使う。片方だけ・破損・別の共通Hへの診断はエラーで、旧診断へ戻さない。orchestratorの `prepare_video_court()` が返す診断付き成果物と、同じruntime設定を複数clip計画にも渡す。

clip cacheは元のcamera digestと診断camera digestを別々に持ち、dataset markerにも診断参照を含める。receiptとcourt観測へ両digestと全frame判定を残す。診断だけ変わると対象courtと下流を再計算し、共通Hの内容hashは変わらない。元のbuild形式とv1診断は過去の再現用に保持する。

実行方針もcourt nodeと公開identityに含める。切替時はconsumerを再計算し、H・診断bundleは変更しない。`policy.apply_drift_policy` は元の `measurement_status`・値・理由を保持し、適用後の判定を集計する。receiptとgalleryは方針・理由・frameを示す。検査不能を静止確認済みとは扱わない。既定値の根拠は[run 78の人間による共通H承認](../../../../knowledge/nodes/court_detection/000078-run-court-video-drift-lines-20261117.md)を参照。
