承認条件を事前計画に記録し、`fd8c1ae193e9b788597085f4cea6e9608b41f77a` でコミットしました。続く `0b84723db2a226307d384e814e4df9d4a07e62a5` で、C15の局所結果と得点候補をC21のDB・統計へ接続し、実験方式を明示するスコープを追加しました。関連テスト28件とpre-commitが通過しました。 [事前計画](https://github.com/Motoki0705/tennis-lab/blob/0b84723db2a226307d384e814e4df9d4a07e62a5/knowledge/runs/run-i3449-sequence-error-propagation/plan.md)

未編集入力でC15・C18・C21を照合する最初のジョブを投入しました。`20261203T170634Z_3bb73623a708_c23-unedited-control-parity` は、最終確認時点でCPU枠待ちです。対照の一致、劣化再生と採点の実装、本測定、PR作成が残っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T170634Z_3bb73623a708_c23-unedited-control-parity"]}}