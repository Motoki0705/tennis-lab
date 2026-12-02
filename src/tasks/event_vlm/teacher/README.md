# 詳細イベント分類の教師 pilot

明治V4の版付き教師層 `meiji-v4-teachers-v1` は、短窓 v2 の固定 manifest と、そこから層化抽出した train の40候補に対応する。共有入力は前後各1秒、8 fps、cam0・cam3、640×360。学習側は release manifest の `shared_settings` を参照する。

教師層はpilotの採用22件で確定した。全件やWeb由来候補まで対象を広げるには、人間の判断と新しい版が必要になる。[2026-12-02の判断](https://github.com/Motoki0705/tennis-lab/issues/3142#issuecomment-7340053817)

## 保存済みのpilotから再構築

作業領域に元のシート、依頼、完了イベント、応答と試行台帳を置く。次のコマンドはリポジトリのルートからローカル再構築を起動する。公開済み教師を別の場所で照合してから差し替えられるよう、再構築先を明示する。

```bash
tl parent-local-jobs start --name i3142-teacher-rebuild --cpu-slots 2 -- \
  .venv/bin/python -m src.tasks.event_vlm.teacher run \
  --dataset data/event_vlm/meiji-v4-short-windows-v2 \
  --manifest-sha256 f9c21df846b75b19de68eae8af2684dddd37dfc100e19889618f87ecdd133bea \
  --scope pilot --workers 2 --output data/event_vlm/meiji-v4-teachers-v1-rebuild
```

再構築は固定窓からPNGを描き直して、保存済みシートの由来とバイト列を照合する。試行記録の保存前に中断した場合は、依頼・完了イベント・応答が一致すれば同じ試行IDで回収する。試行時間はこの場合に限りイベントログの更新時刻から復元する。必要な記録が欠けるか不一致ならエラー終了する。

## 生成と採用の来歴

- 元のpilotは、候補種別・期待クラス・契約上の除外理由で層化した。盲検では共有シート、時刻と視点、V4の共通語彙を新規Codexセッションに渡し、生成後にラベルと照合した。
- 不一致・`unresolved`・学習契約上の保留は、共有シートと最大窓の全視点、GTと照合情報を別セッションに渡して裁定した。GT疑義は `label-issues.jsonl` に記録した。共有入力で裏付けられると裁定した場合に、期待ラベルと共有シートで再生成し `label_conditioned` を付けた。負例は入力契約を満たす上流FPを使った。
- 少数クラス、サーブ、ネット、`label_conditioned`、`no_event` は全件を別セッションで監査した。残りは (kind, subtype, 候補種別) ごとに25%以上かつ最小5件を抽出し、層に5件未満なら全件を対象とした。不合格には修正と再監査を1回ずつ行った。
- 監査に合格して `validate_teacher(..., for_training=True)` を通った教師が `teachers.jsonl` に入る。採用した各行は、生成または修復の応答と、その応答を対象にした監査の試行ID・応答ハッシュに結び付く。

## 結果と照合

`data/event_vlm/meiji-v4-teachers-v1/pilot/` の `manifest.json` が入力、設定、完了試行のハッシュ、出力のファイルハッシュを記録する。`cases.jsonl` は全候補と採用来歴、`audit-plan.json` は監査対象、`attempts.jsonl` と `responses.jsonl` は試行と応答、`report.json` は品質、実測費用、判断時に使った費用の外挿を持つ。

生のプロンプト、CodexのJSONL、共有・長窓シートは `outputs/event_vlm/meiji-v4-teachers-v1/pilot/cases/` にある。候補別のシートと教師を `outputs/event_vlm/meiji-v4-teachers-v1/pilot/examples/index.html` で閲覧できる。

```bash
.venv/bin/python -m src.tasks.event_vlm.teacher verify \
  --dataset data/event_vlm/meiji-v4-short-windows-v2 \
  --manifest-sha256 f9c21df846b75b19de68eae8af2684dddd37dfc100e19889618f87ecdd133bea \
  --scope pilot
```
