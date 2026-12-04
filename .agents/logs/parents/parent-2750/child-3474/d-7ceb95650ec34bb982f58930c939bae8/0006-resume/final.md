非思考64件の9条件を順次投入する独立ジョブを起動しました。先頭の M4 tool call は LSF の受付票待ちです。M4 の質問明確化、M1〜M3 の順で、直前のジョブが RUN になってから次の1本を投入します。投入直前に他の利用者の PEND も確認します。

M4 自由生成の対照には、同じ64件と生成設定を照合済みの LSF 3493 を使います。M4 思考の tool call は、#3388 に推奨構成が記録された後に投入します。

実行 HEAD は `35fe95529db7c31462418cdcbab268bacdcda430` です。[Draft PR #3477](https://github.com/Motoki0705/tennis-lab/pull/3477)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T050506Z_9d8d06451897_meiji-3474-nonthinking-64"]}}