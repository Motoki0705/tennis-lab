参照ファイルの読み込み順を検証するテストを修正しました。比較スクリプトは pytest の一時ディレクトリにコピーして読み込みます。以前の実行で生成されたキャッシュを除去し、テスト後も knowledge の記録先に `.pyc` が残らないことを確認しました。

単独実行は1件通過（8.36秒）、`-n auto` は77件通過（16.34秒）でした。推論途中に `projects.json` の読み込みを挿入すると、想定どおり失敗しました。pre-commit は通過し、knowledge 検証は854ノードでエラー・警告0件でした。

完全HEADは `cc82bbee161e6a67f6fba8656e6e005e451f509a` です。この版の push 前規約テストを再投入しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T052810Z_cfd40d53f973_c18-cache-isolated-prepush"]}}