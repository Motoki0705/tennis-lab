# 追加指示: main取り込み後のCI失敗の修正（PR #3632、HEAD 43bfebeb）

mainをマージした後のCIで、「PostgreSQL analytics integration tests」が2件失敗しています（「Python」の失敗は、このジョブの結果が必要なための連鎖）。

```
FAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt
  AssertionError: assert 'Cannot downgrade analytics to 0006 without losing data' in 'analytics: Serve analysis snapshots require analytics revision 0012\n'
FAILED tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids
  AssertionError: assert 'Shot analysis snapshots require analytics revision 0011' in 'analytics: Serve analysis snapshots require analytics revision 0012\n'
```

#3626（0011）の版の前提で書かれたテストが、このPRの0012で先に別の理由で止まるようになっています。してほしいこと:

1. 2件が何を検証しているか（downgradeの拒否、ショット分析の版の要求）を読み、その意図を保ったまま、0012のあとでも成り立つように直す。メッセージの期待値を書き換えるだけで意図が失われるなら、検証する版や手順を合わせる。0012の版チェックの順序が意図どおりか（下流の版の要求が上流の拒否を隠していないか）も確かめ、実装側の問題ならそちらを直す。
2. 使い捨てのPostgreSQL（`docker run` で既定のbridge、担当専用のコンテナ名・ポート）で `tests/integration/tennis_scene/analytics/` を全件実行して成功を確認する。共有の開発用DB（`tennis-web-dev`）・研究用DB（`tennis-lab-3523-pg`）・他担当のコンテナは触らない。
3. push する。

frontendの「Screens at 1440px and 390px」の失敗（390pxのoverlayの数）は、main側の既知の不具合（#3648、別担当が修正中）なので、このPRでは直さない。
