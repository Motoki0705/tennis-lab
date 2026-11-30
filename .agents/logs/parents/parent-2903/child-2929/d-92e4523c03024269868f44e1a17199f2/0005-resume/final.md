{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 2941,
  "outcome": "repaired",
  "head_sha": "fff1e4de3cee8864fb9bd8e679df82478a5c91ce",
  "summary": "待機テストのcheckoutで相対symlinkを保持し、controllerが待機プローブを読み込むようにしました。マージ確認の再利用応答では、既存の期待値に runtime.mode=checkout を加えました。PR本文に検証結果を記録し、同じブランチへpushしました。",
  "verification": [
    "修正前に待機タイムアウトと応答差を再現。修正後はCIで失敗した3件が26.29秒で成功し、関連4件も15.24秒で成功。",
    "pre-commitのruff・mypyと差分検査が成功。",
    "共有memoryの3診断はCIのベースコミットでもUTCの11月29日に再現し、JSTの11月30日では0件。日付境界は09:00 JST。",
    "注釈のorphanケースはCIベースと同じソースで単独再実行し、4.70秒で成功。CIの [local path]<pid>[local path] 権限エラーは再現しなかった。",
    "全体pytestとpush後のPR CIは未確認。"
  ],
  "parent_request": null
}