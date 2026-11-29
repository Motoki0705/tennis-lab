{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 2798,
  "outcome": "repaired",
  "head_sha": "693e9294ddc3d100058f2f827d208dffd29bb43a",
  "summary": "main の #2794 を取り込み、設定分割とボール・コート分割の両方の正規 import を反映して競合を解消しました。PR本文のキャッシュ差分と検証証拠を更新し、同じブランチに push しました。",
  "verification": [
    "単一clip・pipeline設定・video batch設定の77件と、冷起動・保存済みバッチ・multiviewの15件が通過しました。",
    "追跡対象3,248ファイルのASTで静的importの解決と設定シンボルの所有を確認し、Blenderの間接importを挿入する故障注入も検出しました。",
    "競合ファイルとPR変更ファイルの Ruff・mypy、git diff --check が通過しました。統合したmainを基準にキャッシュ identity を再計測しました。",
    "全回帰スイートの再実行と、新HEADのPR CI結果確認は未実施です。"
  ],
  "parent_request": null
}