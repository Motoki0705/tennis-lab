# 追加指示: PR CIの失敗（逆向きのimport）

HEAD `bcfe0b9d` の PR CI の `Python` job が、次の失敗で落ちた。

```
FAILED tests/e2e/development/test_real_rgb_entrypoints.py::test_production_code_has_no_reverse_imports_from_root_scripts
AssertionError: ['src/tennis_web/tests/api_support.py:16', 'src/tennis_web/tests/test_read_api.py:17']
```

`src/` のコードが、ルートの `scripts/tennis_web/admin.py` を import している（`from scripts.tennis_web.admin import main as web_admin`）。この規約に従って直す。

- 管理CLIの実装を `src/tennis_web/` 配下（例 `src/tennis_web/backend/admin.py`、`python -m src.tennis_web.backend.admin`）へ移す。テストはそこから import する。
- ルートの `scripts/` に入口を残すかどうかは、repoの規約（`scripts/` の位置付けと、上の検査）に合わせて決める。二重管理にならないようにする。
- README・deployment手順のコマンドを更新する。
- 失敗した検査をローカルで実行して通し、テスト一式・prepushを通してから、同じPRへpushする。
