修正版 `e828ed96eee0268acc884c1333a176a48f9ac214` で、同じ入力・設定の標準 CLI を両環境で開始しました。

- meiji-ia は LSF `3455` が `RUN`、CPU 1スロットです。Drive の記録は `preflight` で、初回 run との `resume_of` を確認しました。運用記録は `operations/meiji-ia/e2e-3095/20261202T131617Z-5ca6/` です。 [#3095](https://github.com/Motoki0705/tennis-lab/issues/3095)
- WSL は共有キューの `0-8203782620600548740_2026-12-02T13-16-19-399451259Z_1404151_e2e-3095-clip037-fixed.job` が実行中です。出力された実行情報で同じ commit を照合しました。
- DINO の修正は ready PR にしました。対象テスト50件、pre-commit、push 前規約テスト163件が成功し、CI が起動しました。 [PR #3262](https://github.com/Motoki0705/tennis-lab/pull/3262)

LSF 終了後に Drive の終端記録と成果物を照合・回収するジョブを、CPU 1枠・384 MiB で登録しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T131740Z_3d7eba6fb93a_e2e-3095-meiji-fixed-recover"]}}