正式レビュー（run parent-3524-4e98047afd784a5fb53a9ef9d5c476d9）の major 2件を採用する。修正を同じbranch・PR #3620 にpushしてほしい。

1. 共有コート向きの入力固定で球 v4・選別 v2 を引き続き受け付ける。版の検査が `PinnedSideInputs.assemble()` に限られるため、来歴とチェックサムが正しい旧ストアに対して README が案内する `from_store(...).digest` は入力の固定に成功する。公開 API `build_video_court_side()` は同じ実装識別子で既存のビルドを再利用するとき、版を検査しない `assert_current()` だけを実行して結果を返すため、同じ旧入力が新規ビルドでは拒否され、再利用では受理される（`video_court_side/inputs.py` L81–127、`prepare.py` L115–127）。
   - 入力を固定する時点で現行の schema・版を照合し、旧版を明示的なエラーにする。既存の再利用テストで旧版の拒否を確認する。保存済み判定を digest で開く `action=load` は別経路なので変えない（固定V6・#3491 の読込を壊さないこと）。
2. `pipeline/README.md` L564–569 のエンジン作成手順が、加算 mask 導入前の B=1 plan をそのまま使えると案内している。現行の bind は `attention_mask=additive-finite` を必須とし旧 manifest を拒否するので、説明を現行の要件と `export gvhmr` からの再ビルド手順に合わせる。3言語版があれば揃える。

関連テスト、固定V6 `clip_000` の読込、analytics、pre-commit、prepush を通してpushし、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
