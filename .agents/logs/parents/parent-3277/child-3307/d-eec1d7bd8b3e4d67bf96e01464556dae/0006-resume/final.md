正式レビューのmajor 2件を修正し、同じready PRにpushしました。HEADは `ec9995b60205a6873e7ae59da1ca99a71e36bf03` です。 [PR #3317](https://github.com/Motoki0705/tennis-lab/pull/3317)

- v6 validation 11 clipすべてで、CPU基準が公開SceneResultとの同等性照合に合格しました。root位置の最大差は **0.0772 mm**、物理headingとscene yawの最大円周差は **0.07360°** でした。許容幅はそれぞれ1 mmと0.25°です。独立2回の再生で、全11指標の差と95%区間は厳密に0でした。
- 最終testはコミット済みの `state.md` に候補commitと実効overrideを結び付け、3つのreceiptを照合します。正常系と差し替えの拒否を人工データで確認しました。
- 関連pytest **85件**、規約テスト **292件**（314.98秒）、pre-commitが通過しました。実testとGPUの実行は0件です。

PR本文に実測を追記し、新しいHEADのCI起動を確認しました。CIの完了確認と統合レビューは親へ引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}