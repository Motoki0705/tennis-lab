親 registry の読込・照合・保存を `tl-registry` に移し、Python の全件読込と `deepcopy` による差分計算を削除しました。Python が検証済みの FD とロックを管理し、Rust はファイル指紋が変わった記録を再検証して、変更分を保存します。契約試験20件には、実行ファイルが欠落した場合の `native_binary_unavailable` も含まれます。実装 HEAD は `5045137437889a52b68cbe2cda3975b9bfb7e140` です。[実装 PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951)

同じ `.venv` での比較では、c5・遅延50 ms・warm の書込み3コマンドが CPU p95 と registry CPU 削減率の目標を満たしました。

| コマンド | CPU p95（秒） | registry CPU 削減 | 壁時計 p95（秒） | lock 待ち p95（秒） |
|---|---:|---:|---:|---:|
| register | 5.64 → 1.11 | 96.7% | 29.54 → 7.07 | 23.04 → 5.21 |
| delegate | 12.59 → 1.18 | 98.2% | 60.11 → 6.30 | 44.53 → 1.81 |
| review-request | 13.33 → 1.07 | 98.4% | 62.90 → 4.86 | 47.06 → 1.30 |

同じ68件の重複キー検査付き parse は Python 58.59 ms、Rust 45.15 msでした。`wait-worker` と `merge-status` は CPU・壁時計とも短縮しました。`status` の壁時計 p95 は初回に0.048秒増え、実行順を入れ替えた追試では両順序で短縮しました。各版60件の追試集計は CPU 0.837→0.714秒、壁時計1.847→1.774秒です。

初回と追試の両方を記録しました。記録 HEAD は `175219701acc91d00ef5d469d4126fbb7c9e9f50` です。保存した456行の再集計が一致し、knowledge 検証はエラー・警告とも0件でした。記録PRの CI は起動済みです。[記録 PR #2969](https://github.com/Motoki0705/tennis-lab/pull/2969)

agents_ops 全体は main 取込み前の同一実装で13,346件成功、4件スキップ（Playwright 未導入）でした。現 HEAD の関係試験94件と PR CI も成功しました。[実装の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46345459544)

実装PRは draft です。C5 の現行版との試行マージでは12ファイルが衝突しました。C5 のマージ後、継続指示を受けて入口・ロック構成を統合し、その HEAD で再検証する作業が残っています。[C5 PR #2950](https://github.com/Motoki0705/tennis-lab/pull/2950)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}