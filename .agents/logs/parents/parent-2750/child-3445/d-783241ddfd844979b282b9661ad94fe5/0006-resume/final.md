M4 A1 の高速化を実装しました。ローカル HEAD は `340f3749fd2778f6b3ce7c307d179566ce0de6db` です。push 前規約テストを実行中で、成功後に [draft PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452) を更新します。

- 入力テンソルを一度だけ保存し、複数 worker・先読み・pin memory で読み込みます。M4 の実例2件では再処理が2.703秒、保存済みテンソルの読み込みと照合が0.229秒で、テンソルは一致しました。
- 実効 batch 16と監督 token の平均損失を維持しました。凍結視覚系を `no_grad` で実行し、監督位置だけを語彙へ射影します。小型 Qwen3.5 で全位置を射影した参照実装との loss・勾配の一致を確認し、関連 pytest 25件が通過しました。
- FLA 0.6.1 と `causal-conv1d` 1.7.0 を導入し、Transformers が両方の実装を選ぶことを確認しました。FlashAttention 2 は初回ビルドで C++20 要件に抵触し、同じ固定版を CPU LSF `3490` で再ビルド中です。[実装と測定の記録](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7397959106)

train 入力の配置・照合は CPU LSF `3487`、全件のテンソル作成は後続の `3489` です。GPU 投入は0件です。最速構成の選定は A100 での比較後に行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T010057Z_1b70b7ac2c32_i3445-meiji-cpu","20261204T012805Z_eff67c4ea352_i3445-meiji-encode","20261204T013111Z_89009c079cbf_i3445-meiji-flash20","20261204T013154Z_e709ecd86c5a_i3445-opt-prepush"]}}