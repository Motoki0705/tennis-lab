{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3346,
  "outcome": "repaired",
  "head_sha": "09503f326572ada033e8d1a77655ef1dd59ecdff",
  "summary": "CIで失敗したレシピグラフ6件の期待値に、CLIP-ReID正規化の版を反映しました。分割前のfixtureを保存し、影響を受けた公開モデルとノード設定のハッシュへの適用を比較テストに限定しました。PR本文に検証結果を追記し、同じブランチへpushしました。",
  "verification": [
    "正規化の版の設定を外すと全9グラフが分割前の期待値と一致しました。設定を戻すと公開モデル18件とノード設定53行のハッシュに差が出ることを照合しました。",
    "test_recipe_graphs.py と test_declared_model_identity.py は37件成功しました。CIで失敗した6件を含みます。所要22.74秒。",
    "修正差分を対象とした prepush --list が選んだ規約テスト4件を pytest で実行し、すべて成功しました。所要66.29秒。pre-commit の Ruff・mypy も成功しました。",
    "修正はテスト1ファイルです。GPU検証の再実行とpush後のCI完了確認は未実施です。"
  ],
  "parent_request": null
}