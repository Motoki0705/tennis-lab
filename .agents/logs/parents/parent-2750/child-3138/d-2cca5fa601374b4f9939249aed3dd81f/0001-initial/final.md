#3138 の軸Aをコミットしました。文献14件のレビューと、知識体系・品質rubric・混合比・split・終了基準・CPT形式を含む採否案9件を記録しました。起点3件は `Papers`、追加11件は引用探索の書誌ノードに登録しました。

- [軸Aレビュー](https://github.com/Motoki0705/tennis-lab/blob/7de5f157bbaf7405bf603f81aca42ee8be9cc9fd/knowledge/reports/tennis-vlm-cpt/axis-a-domain-adaptation.md)
- [軸Aの設計提案](https://github.com/Motoki0705/tennis-lab/blob/7de5f157bbaf7405bf603f81aca42ee8be9cc9fd/knowledge/reports/tennis-vlm-cpt/axis-a-proposals.md)

既存VLMへのテキストSFTでは、画像評価の改善と退行が同じモデルで観測されました。指定VLMへの自然文CPTが短時間のテニス映像認識に与える効果は未確認です。知識QA、動画の時系列への依存、指示追従をCPT前後と動画SFT後に個別に測る案をまとめました。 [VFA（ACL 2026）](https://aclanthology.org/2026.acl-long.407/)

- ブランチ `codex/parent-2750-issue-3138-primary`
- コミット `7de5f157bbaf7405bf603f81aca42ee8be9cc9fd`
- 取得した `main` までfast-forwardして検証しました。ナレッジ検証はエラー・警告ともに0件、相互リンク79件を確認し、既存pytestは214件成功しました。pre-commitは完了し、Pythonフックは対象ファイルなしでスキップされました。

軸B・C・Dのブランチ名を継続指示で受け取り次第、4軸を統合し、`Closes #3138` を含む記録専用PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}