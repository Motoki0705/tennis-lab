## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T163352Z_642857dc618b_i3450-recorder-before",
      "name": "i3450-recorder-before",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 3632.886,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise FileNotFoundError(\nFileNotFoundError: DINO git submodule is not initialized. Run: git submodule update --init third_party/DINO (missing: ./third_party/DINO/models/__init__.py, ./third_party/DINO/util/__init__.py)"
    }
  ]
}
