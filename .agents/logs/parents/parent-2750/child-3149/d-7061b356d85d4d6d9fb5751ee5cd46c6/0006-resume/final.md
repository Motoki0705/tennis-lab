[PR #3298](https://github.com/Motoki0705/tennis-lab/pull/3298) をreadyで作成し、CIの起動を確認しました。branchは `codex/parent-2750-issue-3149-fixer`、v2対応のcommitは `fc9e07552e23929d75920dc19eaff09b1673f9cf`、PRのHEADは `6e0dd14993519f8763f00af5637558986c36afc9` です。

関連pytestは108件（追加17件、3.39秒）、push前規約テストは223件（213.93秒）通過しました。pre-commitのruff・mypyも通過し、再実行で6 manifestと計測JSONの一致を確認しました。旧版の5 manifestも固定SHA-256と一致しています。

### `curated-3149-r1` の実測

| 指標 | 旧N → 新N | 旧M → 新M |
| --- | ---: | ---: |
| 行数 | 77 → 45 | 96 → 68 |
| Qwen本文token | 19,536 → 6,910 | 24,025 → 10,835 |
| 本文に結ぶ知識ID | 35 → 10 | 40 → 29 |
| `D_m` | 1.792 → 1.447 | 1.665 → 2.677 |
| 条件保持 | 202/503 → 87/503 | 208以上[local path] → 139/503 |
| 例外保持 | 78/273 → 38/273 | 78以上[local path] → 53/273 |
| 出典数を満たした必須セル | 19/34 → 14/34 | 19/34 → 19/34 |
| 重複した知識IDリンク | 25/60 → 5/15 | 59/99 → 15/44 |

同じ出典台帳を分母に使いました。旧Mの合成は115文中26文を既存裁定と照合したため、旧Mの保持数は下限です。新Mでも硬式のバウンドと用具・コートの出典数が不足しています。

全68行は `approved`・`full_gate` です。MはNの自然shardを共有し、29親系列・76例を追加しました。Qwen本文での合成比率は実測36.225%です。

### 審査と対応

| 対象 | 審査済み 件／候補token | うち却下 件／候補token | 未審査で除外 件／候補token |
| --- | ---: | ---: | ---: |
| 知識項目 | 59／14,531 | 23／5,419 | 9／1,861 |
| 自然抜粋 | 104／25,777 | 59／18,880 | 0／0 |
| 合成例 | 223／10,975 | 147／7,279 | 45／1,995 |

規則版が未確定の自然候補5件・3,154 tokenは入力段階で保留しました。主な除外理由は、自然抜粋の条件・例外の欠落17件と研究根拠の不足10件、合成の根拠・知識アンカー不成立31件と系列上限21件です。

- **案1** `source_inventory` で既知300項目を台帳に結び、82章節の未確認箇所と理由を記録しました。`test_inventory_requires_every_section_and_known_fact_before_drafting`
- **案6** 抜粋の成立条件と、合成文ごとの正例・対比を検査しました。`test_excerpts_cannot_drop_conditions_established_before_a_claim`、`test_sentence_positives_are_checked_instead_of_inheriting_both_item_labels`
- **案7** 研究の結果を方法と実測範囲に結びました。`test_study_claim_requires_methods_and_results_and_respects_positive_scope`
- **案5** 収集から本文への出典セルの回帰を検出し、観測条件を変えた対比例を優先しました。`test_coverage_regression_uses_eligible_exact_locators_and_unchanged_floors`、`test_initial_synthetic_prefers_a_contrast_and_caps_each_parent_family`
- **案3** JSTAの公認球と東京都の車いすテニス入門を、資料に帰属する説明として扱いました。`test_attributed_intro_keeps_original_context_without_admitting_a_rule`

第2段の取得は0件です。追加枠は既存草稿の審査1件に使いました。Duら、小山ら、UGA、Oak、JSTA、ITF Coaching & Sport Science Reviewの候補と、利用条件・対象版の確認事項を記録しました。Tennis Canada 2026は書面許可、USTA・ATPは個人利用制限、World TennisのITF Rules PDFは人間判断による除外です。 [改修記録](https://github.com/Motoki0705/tennis-lab/blob/6e0dd14993519f8763f00af5637558986c36afc9/knowledge/runs/run-i3149-domain-corpus-fix/README.md)

### SHA-256と費用

| Manifest | SHA-256 |
| --- | --- |
| `clean-manifest.json` | `7860426c2c53cfa412c2300bed4b0a55fe1604aaa6a1c5ea330385ed0df809cd` |
| `knowledge-manifest.json` | `1861304529902d79f899649f9da3e7c73e35fa924507e9d90ce24502bda61179` |
| `n-manifest.json` | `8b05f0c714805b2d8f6e18977df21a84d080e07df5b83128e41e2d8873d229f7` |
| `m-manifest.json` | `facbf67444781254e8654139868e741de18e207cbf5363f6d248a52109d45a3e` |
| `training-manifest.json` | `a0fc278d09e60727a9418d71923a0900046fabef0e4533ddcff1975a2a3e7c87` |
| `release-manifest.json` | `2aba77a1c6a9a354eaafdfc5d1c507b008b47df4a1a1b8872320c23d917e1fc0` |

内部Codexは27起動で、入力18,764,621 token（cache除外2,202,317）、出力808,432 tokenでした。調整セッションの最終応答前の観測値は、入力25,177,567 token（cache除外884,703）、出力130,777 tokenです。

本文の正確性と教材品質は独立レビュアーのround 2で判定します。CPTと学習による下流効果は未検証です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}