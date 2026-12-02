# 詳細イベント分類の教師生成

固定された候補・窓の train split から、共有入力に根拠のある教師を合成する。pilot の共有入力は対象の前後各1秒、8 fps、cam0・cam3、640×360。VLM側でも release manifest の `shared_settings` を使う。別の設定は `--settings` で `InputSettings` の JSON を指定する。

## 実行

リポジトリのルートから起動する。入力は改訂版の短窓データと、その manifest の固定ハッシュを指定する。

```bash
tl parent-local-jobs start --name i3142-teacher-pilot -- \
  .venv/bin/python -m src.tasks.event_vlm.teacher run \
  --dataset data/event_vlm/meiji-v4-short-windows-v2 \
  --manifest-sha256 f9c21df846b75b19de68eae8af2684dddd37dfc100e19889618f87ecdd133bea \
  --scope pilot --workers 10
```

同じ引数で再開すると、保存済みの入力・応答を照合して最初の未完了工程から続ける。応答の採用には完了した `codex exec`、構造・視点・フレームの検証、その試行の使用量が必要。429で完了できなかった試行は10・20・40・80秒の指数バックオフで再試行する。実行時のエラーで工程が止まった場合は作業領域の試行ログを確認する。

全件に進む際は `--scope full` を明示する。pilot と full は同じ版の別ディレクトリに保存される。両者の作業領域と公開済みデータは分離される。

## 工程と採用

- pilot は候補種別・期待クラス・契約上の除外理由で層化し、各層をハッシュで順序付けて40件を選ぶ。
- 盲検では、共有シート、時刻と視点、V4の共通語彙を新規Codexセッションへ渡す。ラベル照合は出力の検証後に行う。
- 不一致・`unresolved`・学習契約上の保留は、共有シートと最大窓の全視点、GTと照合情報を別セッションへ渡して裁定する。GT疑義は `label-issues.jsonl` に記録する。短窓で根拠を再現できると裁定した場合に、期待ラベルと共有シートだけで再生成し、`label_conditioned` を付ける。負例は入力契約を満たす上流FPを使う。
- 少数クラス、サーブ、ネット、`label_conditioned`、`no_event` は全件を別セッションで監査する。残りは (kind, subtype, 候補種別) ごとに25%以上かつ最小5件を決定的に抽出する。層に5件未満なら全件を対象にする。不合格には修正と再監査を1回ずつ行う。
- 監査合格と `validate_teacher(..., for_training=True)` を通った教師を `teachers.jsonl` に保存する。監査抽出外の下書きは `not_sampled` と採否理由を付けて候補台帳に残す。長窓は裁定の来歴から参照できる。

## 結果と照合

`data/event_vlm/meiji-v4-teachers-v1/pilot/` の `manifest.json` が、使用した入力、設定、Codexモデルpin、実行コード、出力ファイルとハッシュを記録する。`cases.jsonl` は選定した全候補、`audit-plan.json` は層と抽出対象、`attempts.jsonl` は各工程のセッション・試行・token・所要・エラーを記録する。`report.json` は一致率、裁定、監査、採用クラス、実測、V4全件への外挿を持つ。tokenが報告されなかった試行は欠測件数に数える。

生のプロンプト、応答、CodexのJSONL、共有・長窓シートは `outputs/event_vlm/meiji-v4-teachers-v1/pilot/cases/` にある。候補別シートと教師を `outputs/event_vlm/meiji-v4-teachers-v1/pilot/examples/index.html` で閲覧できる。

```bash
.venv/bin/python -m src.tasks.event_vlm.teacher verify \
  --dataset data/event_vlm/meiji-v4-short-windows-v2 \
  --manifest-sha256 f9c21df846b75b19de68eae8af2684dddd37dfc100e19889618f87ecdd133bea \
  --scope pilot
```
