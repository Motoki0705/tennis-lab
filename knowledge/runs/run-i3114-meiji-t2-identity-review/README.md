# 明治 T2 GT の独立4視点確認

T2 の元検出行と #2746 の GT の重なりから ID が決まらない区間を確認するために、
同期した4視点の画像と判定依頼を一式にまとめます。#3114 の固定入力では、69クリップのうち
12クリップの16区間、2,209実測フレームが対象です。

| 固定対象 | SHA-256 |
| --- | --- |
| 追跡一式の digest | `3571918d7ed13ddc18dc45c61b371ca35bd46219863d866eaed63a5a16e99a4b` |
| `review_bundle.json` | `cee316b50b4c7eedf9b291697ac31af20b4e1e748ac3bc02ff6ca5353748df41` |
| `visual_review.json` | `da8556e94f8a15bb18c52ec80e64efb124c1868035eac8525aca980e02925c66` |

## 独立判定の実施記録

#3157 の別セッションで同期4視点を確認し、16区間の2,209トラックフレームを重複・欠落なく判定しました。
要求区間内の7フレームは保留し、隣接する10実測フレームにも確認結果を付けました。
親は判定の SHA-256 を再計算し、セッションとツールの実行記録を監査しました。13件のコマンドが扱ったパスは
隔離 bundle と判定の出力先に限られ、画像確認も bundle 内のパネルに限られました。
判定の指示には #3157 の本文だけを同梱しました。 [親の受入確認](https://github.com/Motoki0705/tennis-lab/issues/3157#issuecomment-7317007302)

この判定は #3114 の GT（`gt_cross_clip.json` の SHA-256 `1639815bb31db108124709d72c95b63080a6952094b22b6749b0a975b2625543`）に取り込まれ、
公開した multiview-v6 で自動連結を照合する基準になりました。確定 GT 271件はすべて一致しました。 [公開版の監査](../../nodes/tennis_scene/000181-run-i3113-meiji-v6-quality-audit.md)

## 画像の再生成

[同一性 CLI](../../../src/tennis_scene/player_identity/README.md#入力と再現) の `track` で固定入力から
`$TRACKING` を生成し、`$WORK` の配下に置きます。`$WORK` に自動連結・照合の出力があれば
生成前に取り除きます。`$BUNDLE` は `$WORK` と他の入力の外にある未作成のディレクトリを指定します。
実行された bundle はメイン checkout の `.worktree-outputs/parent-2882-issue-3114-visual-bundle/` にあります。

```bash
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

.venv/bin/python knowledge/runs/run-i3114-meiji-t2-identity-review/create_visual_review_bundle.py \
  --v4 "$V4" --v5 "$V5" --observations "$OBSERVATIONS" --old-tracking "$OLD_TRACKING" \
  --tracking "$TRACKING" --work "$WORK" --output "$BUNDLE"
sha256sum "$BUNDLE/review_bundle.json"
```

`review_bundle.json` は匿名 ID の選択肢と #2746 の服装の記述、判定区間、画像のフレーム番号、
候補インデックス、視点別の元検出行と検出箱、全ファイルの SHA-256 を記録します。
別セッションの判定者はこの一式と書式だけを受け取り、各区間を確認します。画像の読み方は
[判定手順](REVIEW.md) にあります。画像は作業用ストアに保存します。

## 判定の記録

`visual_review.json` は bundle と別のディレクトリに書きます。下のテンプレートの clip、track、
フレーム番号を bundle の `requests` で置き換え、全依頼区間を半開区間でカバーします。
ID を確定できた区間は `global_player_id` に manifest の選択肢を記入し、保留は `null` を記入します。
`evidence` にフレーム番号と視点、判断に使った映像上の根拠を残します。
区間の境界を補正する場合は、`reviewable_intervals` に含まれる実測フレームに限ります。

```json
{
  "schema_version": 2,
  "method": "independent_4view_visual_gt",
  "bundle_sha256": "<review_bundle.json のファイル SHA-256>",
  "tracking_sha256": "<review_bundle.json の tracking_sha256>",
  "clips": {
    "video_000/clip_NNN": [
      {
        "player_track_id": 0,
        "start_frame": 0,
        "end_frame": 1,
        "global_player_id": null,
        "evidence": "<フレーム番号、視点、判定根拠>"
      }
    ]
  }
}
```

確定版の [独立判定](visual_review.json) を指定し、上表の SHA-256 を引数で固定します。
以下の変数を設定し、[同一性 CLI](../../../src/tennis_scene/player_identity/README.md#入力と再現) の
`annotate`、`link --staging`、`compare` を順に実行します。最初の判定は
[旧判定の記録](superseded_visual_review.json) に保管しています。

```bash
REVIEW=knowledge/runs/run-i3114-meiji-t2-identity-review/visual_review.json
REVIEW_SHA=da8556e94f8a15bb18c52ec80e64efb124c1868035eac8525aca980e02925c66
BUNDLE_SHA=cee316b50b4c7eedf9b291697ac31af20b4e1e748ac3bc02ff6ca5353748df41
```
