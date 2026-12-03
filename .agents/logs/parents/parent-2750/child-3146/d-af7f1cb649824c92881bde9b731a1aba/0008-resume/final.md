push前ジョブは5 manifestのSHA-256再現に成功し、knowledge整合検査で停止しました。分岐後に `main` へ追加された #3136 の記録6件と採番更新が、`main` 先端との直接比較で削除扱いになっていました。仮マージで全7パスが保持されることを確認しました。

比較元を共通祖先に修正し、HEAD `ad84b02581373146d9ac7819e6623875e44f7d9c` のknowledge整合検査とpush前規約テストを再投入しました。結果確認後にPR #3248へpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T083745Z_e85b46052bc6_tennis-corpus-curation-prepush-r1-base"]}}