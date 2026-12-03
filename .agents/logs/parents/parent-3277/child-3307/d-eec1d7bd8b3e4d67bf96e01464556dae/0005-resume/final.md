[PR #3317](https://github.com/Motoki0705/tennis-lab/pull/3317) のmajor 2件を修正し、`ec9995b60205a6873e7ae59da1ca99a71e36bf03` にコミットしました。

採点前にCPU基準を公開SceneResultと照合します。許容幅はroot位置1 mm、物理headingとscene yawの円周差0.25°です。最終testはGitにコミットした `state.md` から候補commitと実効overrideを読み、参照・基準・候補のreceiptを照合します。

関連pytestは85件通過し、pre-commitも通過しました。修正HEADの規約テストとv6 validation 11 clipの独立2回再生を起動しました。結果を受け取り、同等性と全指標の差が0であることを確認してから同じPRにpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T014523Z_6b4862ba4f0f_i3307-review-prepush","20261203T014528Z_5b9e5c86bc62_i3307-review-v6"]}}