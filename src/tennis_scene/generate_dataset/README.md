# 構造化clipへの疑似アノテーション

human_annotationの同期clipを標準TennisSceneOrchestratorへ渡し、SceneResultと品質maskを保存します。
公開するSceneResultの版は[ボールイベントの設定](../pipeline/README.md#ボールイベントの設定)で決まります。
モデル・座標・欠測契約は[tennis_scene README](../README.md)が正本です。
[`pseudo_annotation.generate_pseudo_annotations`](pseudo_annotation.py)は対象clipの列挙、runnerの呼出し、成功/skip/失敗の集約、
`continue_on_error`による継続を担当します。実行計画・cache/load・scene exportと
入力検証・marker公開の共通関数は[pipeline](../pipeline/README.md#実行計画と入口)が所有します。
この入口は各clipについて1clipの計画を使います。
生成設定は[generate_dataset.yaml](../configs/generate_dataset.yaml)、stage設定は
[pipeline.yaml](../configs/pipeline.yaml)を使います。

[`generate_dataset.manifest`](manifest.py) が試合内の `clip.json` の読取契約と書き出し済みクリップの一覧を定義します。
Human Annotationの書き出しと保存済みclipの照合はこの契約を直接使います。

```bash
# GPU実行は共有training queueへ登録する。
.venv/bin/python -m src.tennis_scene.scripts.generate_dataset \
  match_directory=tennis_multiview/matches/match_001 \
  'clip_ids=[match_001/clip_000]' \
  'pipeline_overrides=["event_detection.method=rule"]'
```

checkpoint変更はpipeline_overridesで指定します。Court・人物対応・sideの手動入力は不要です
（[pipeline仕様](../pipeline/README.md#処理単位)）。元clip全体を保存するため、この入口でmax_framesによる切詰めはできません。

成果物は[pipelineの保存規則](../pipeline/README.md#成果物)に従ってclip内に保存します。
`annotation.json`はdataset向けの完成markerで、`scene_result`に採用したimmutableなNPZ exportを記録します。
公開時にscene schema、shape/dtype、status、有効frame数、
clip.json・動画・設定/重みの識別情報（publication identity）を検証します。
展開済みpipeline設定は`configs/<SHA-256>.yaml`に内容アドレスで保存し、exportには書き込みません。
同一入力・同一設定の完成結果だけをskipし、変更時や識別情報の無い旧markerではoverwrite=trueが必要です。
公開時にcomponent storeを削除・置換しません。
共通の`resolve_dataset_clip`でmanifestとdataset recordのcamera数・frame数・FPS・解像度を照合し、
mediaとmanifestのhashを固定します。実mediaの同期条件はorchestratorの`prepare_clip_source`で検証します。
`completed_annotation`で再利用を判定し、実行後に`publish_annotation`がscene契約と入力の未改変を
確認してから完成markerを公開します。公開成功時に同じclipの失敗markerを削除し、
例外時は`record_annotation_failure`がそのclipだけに失敗を記録します。
SLCSとSLCS reviewはこのlayoutの `scene_index` を使って保存済みsceneを読みます。
markerが`scene.npz`を直接指す旧layout（v1）は読めないため、この入口で新しい出力先へ再生成してください。

試合内の全クリップが完成したら、試合相対パスの `manifest.json` と `SHA256SUMS` を作成できます。
`verify` はファイルの増減や変更、完成マーカー、採用したexportから上流の配列までの参照を照合します。

```bash
.venv/bin/python -m src.tennis_scene.match_manifest generate data/tennis_multiview/matches/match_001
.venv/bin/python -m src.tennis_scene.match_manifest verify data/tennis_multiview/matches/match_001
```

partialやemptyもmaskとともに保存します。教師に使える範囲は下流が3D validityで判定します。
失敗はfailure markerへ記録し、continue_on_errorに従って次へ進みます。失敗があればCLIは非0終了です。
