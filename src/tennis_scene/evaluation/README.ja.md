# 固定入力によるball 3D評価

[English](README.md) · [简体中文](README.zh-CN.md)

試合内の `evaluation/splits.json` はクリップの学習・検証・テスト割当を記録します。
`evaluation/player_identity.json` は自動連結の採点用に、4視点で確認した選手IDと追跡結果の
ハッシュを保持します。`evaluation/visual_hitters.json` は、目視した打者を打球と試合内の選手IDで記録し、
未確定のラベルには理由を残します。3つの文書で試合内のクリップ名を使います。 [保存形式](match.py)

`ball3d/` は保存済みcomponentの固定入力を照合し、標準の球軌道をCPUで再計算する。
明治V6の被覆・観測劣化・再三角測量は [感度評価の部品](ball3d/README.md) を参照。

| モジュール | 契約 |
|---|---|
| `bundle.py` | 固定入力、元identity・source hash、完全な依存descriptorを抽出・検証 |
| `contracts.py` | 選択viewだけの方式入力とmask付き3D結果 |
| `baseline.py` | 保存済み検出観測からconsensus・LOESS・三角測量をreplayし、native mapの復号を別途照合 |
| `annotations.py` | 共通readerの選択結果を採点専用配列へ変換 |

## 固定入力と出自

`create_bundle` は元の `scene.json`、選択componentのdescriptorと配列、および推移的な
依存のdescriptorをコピーする。元のpath・identity・code出自・checksumを保持し、
過去storeを現在のpipeline実行と偽装しない。元storeは変更しない。
選択されない依存の配列はreplayに不要なのでコピーしない。

loaderはsource文書、依存鎖、ファイル一覧、配列checksum/型、camera/frame軸、
evidenceの窓の出自、side・校正・観測maskを検証する。`ball_points` はセレクタ `current` の v5 を要求する。
注釈import由来や未宣言ファイルは拒否する。
受け渡し時は外部に記録したdigestを `load_bundle(path, expected_sha256=...)` へ渡す。
動画の移設は `verify_videos` へcamera ID別のpathを明示する。履歴の動画pathを自動探索しない。

`FixedInputBundle` は評価側の容器で、`baseline_reference` はreplay照合専用の保存済み予測。
方式へ渡すのは `inputs` だけ。参照3D・注釈・注釈の欠測状態・store pathは
`MethodInput` に存在しない。

## 標準の球軌道の再計算

各viewはaligned camera、local校正/side、モデルevidence、閾値/gate後の保存済み検出点、
採用ball点と記録されたreplay設定を持つ。座標は元動画の画素。heatmapは固有のH/W格子を保ち、
候補の画素変換はdetectorのW−1/H−1規約を用いる。全source frameと読み取り専用配列を保持する。

`ViewInput.court` はcamera別のraw KP14画素・score/valid・元homographyの採用subsetと
テンプレートの向きを、実際の観測frame（今回は0）だけで保持する。fitted/broadcast座標をrawと偽らない。
camera/frame/nativeサイズと必須項目を照合する。
raw KPは既存bundleの検証済み校正diagnosticsに残っており、bundleのbytes/digestは変更しない。
LINEは型付きで保持できるが、元storeにはsupport要約しかない。`court.lines=None` と欠落理由を保持する。
LINEの実観測を要求するときは `court.require_lines()` または `load_bundle(..., require_court_lines=True)` を使う。
標準の再計算では固定校正済みcameraを使う。

結果はコートmetreの `positions (T,3)`、`valid (T)`、明示的なcamera順の
`used_views (V,T)`。無効座標は0、有効点には2view以上が必要。
任意fieldはPSD共分散 `(T,3,3)`、変更後camera、cameraごとの秒単位offset、診断。

baselineは保存済み復号/gate後観測からproductionのconsensus・LOESS・三角測量を再計算する。
`verify_baseline` はnative mapの再復号、保存点・3D・maskを別途照合し、許容誤差とbit一致を区別する。
`without_loess` は同じconsensus採用maskを保ち、採用した元検出座標を使う。LOESSの座標変更だけを分離する。

## 参照ラベル

`annotations.py` は厳格な [user-reference reader](../ground_truth/README.md) の薄い変換層。
`load_annotations(path, bundle, expected_sha256=...)` は検証済みbundleと動画hashから
`ReferenceIdentity` を構築し、`load_user_reference` と `UserReference.select` で
camera/frame軸を明示的に選ぶ。独自JSON schemaや出自検証を二重管理しない。
参照JSONとともに元CSVを保存しておく。

## 再現とテスト

過去の比較は、[基盤評価の記録](../../../knowledge/nodes/tennis_scene/000033-run-ball3d-foundation-review-20261103.md)
に固定したコードの版とコマンドで再現する。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -n 0 \
  tests/unit/tennis_scene/evaluation/ball3d \
  tests/unit/tennis_scene/pipeline/test_artifact_codec.py \
  tests/integration/tennis_scene/test_ball3d_bundle.py
```
