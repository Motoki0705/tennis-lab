正式レビューのmajor 4件を修正し、[PR #3234](https://github.com/Motoki0705/tennis-lab/pull/3234) にpushしました。ブランチは `codex/parent-2750-issue-3145-primary`、修正commitは `45aaa113028ee6bb112779ef623cb6203ab5c276`、新HEADは `70c5072cb5de9d75209e301fe6a95a4178117932` です。

全cleanファイルを未選定分も含めてmanifestのSHA-256と照合するようにしました。同token数の本文改変と未選定JSONの破損・欠落を拒否することを確認しました。規則セルでは、適用範囲や分類の欠落、大会限定、版未確定、部分根拠を一般の出典数から外し、理由を記録します。

| 版 | 充足／版未確定／不足 | Manifest SHA-256 |
|---|---|---|
| `pilot-3145-v2` | 10／5／19 → **9／5／20** | `621848b359249e34e2fdf2fbae0ff5c5fafc65110be7c63062064ba0eee1f54d` |
| `expanded-3145-v2` | 23／5／6 → **21／5／8** | `9329fc8fb3e8e620725bd8bd1888800dec9619fb403d9a98432aae4ad21a8718` |

両v2版の原文・抽出JSON・台帳はv1とバイト一致しました。拡張版の選定は **124章節・71,817 token** です。

#3146の入力は `expanded-3145-v2`、選定SHA-256は `40126d482f3137d4096cc344f8f91a07adcec2224e175cbd583a93ecb681defe` です。

- `tennis-canada-shot-playbook` の `section:10#panel-how-a-service-game-works-b27874-l2-title` は、同団体の得点・規則解説とチェンジエンドの説明が食い違うため、節全体を選定から外しました。硬式 `service_let` は必須の例外を裏づける公式根拠が不足しています。
- `jalali-tennis-occlusion-2019` の `section:10#sec6`、`section:11#sec6`、`section:13#sec10` を硬式 `unknown` の根拠から外しました。選定済み5章節は接触前のフォアハンド方向予測の補助資料に限定します。
- 高砂市協会の `section:1` はポスト接触の部分根拠、レッツの `#page=7` は一般のバウンドの補助資料に分類しました。[出典・章節別の差分](https://github.com/Motoki0705/tennis-lab/blob/70c5072cb5de9d75209e301fe6a95a4178117932/data/tennis_domain_corpus/expanded-3145-v2/collection-review-delta.json)

関連pytest **54件**、push前規約テスト **222件**、knowledge検証が通過し、両v2版の再監査結果は保存済みJSONと一致しました。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46821510691) と [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/46821510628) は起動済みです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}