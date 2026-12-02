# 広いテニス本文 pilot の監査計画

初回比較の対象は `wide-3275-pilot` の自動選別を通過した自然文章節。出典の版、選別設定、取得・抽出・評価隔離の証拠、候補と除外の章節ID、原資料グループとsplitを監査開始前に固定する。そのmanifestのSHA-256と抽出結果のSHA-256を別途コミットする。2026年12月の日本語・11月の英語のWikipedia公式ダンプ、Europe PMCで検索しPMC OAI-PMHで本文を得たCC BY論文、固定済みの `expanded-3145-v2` を対象とする。 [設計正本](../../../src/tasks/event_vlm/domain_corpus/DESIGN.md#用途別の受入)

## 抽出と判定

- 4層は硬式／ソフト×日本語／英語。原資料群IDを層内で重複なく並べ、UTF-8で `3275-wide-text-v1\0<標本種別>\0<競技>\0<言語>\0<群ID>` をSHA-256に通した値の昇順を使う。同値時は群ID順。
- 初回比較は採用候補から各層59群。母集団が59群以下なら全数とする。仮採用の各群で使った章節をすべて原資料と照合する。規則の適用判断、希少セル、高リスクの版や抽出を含む群を別途全数照合し、層の標本との重複を数える。版不明の規則適用判断は選別時に保留する。
- 除外した関連性候補の別標本は、層ごと24群または全数。同じ群に採用候補があっても、除外した節を調べる。競技・言語不明の候補は別の診断用24群または全数。権利・評価隔離・splitのゲートに抵触する本文は再採用の分母から除き、本文を取得していない資料は経路の集計に残す。
- Codexが章節ごとに1回判定する。各標本・全数確認集合の和集合のうち、層ごとの `ceil(0.1 × 群数)` を別の `recheck` 順で先に固定し、初回の判定を伏せて再判定する。判定が割れた数と型を残す。
- 群に1節でも、権利・来歴や評価隔離の漏れ、競技や版の取り違え、必要条件・例外を歪める抽出、プレー上の結論を変える事実誤り、不要な個人識別情報があれば重大欠陥1群。原資料が確認できない群は未判定として記録し、受入不可。除外側ではゲートを通るプレーの説明を1節以上見逃していた群を取りこぼしとする。
- 層ごとに欠陥群数／確認群数、片側95% Clopper–Pearson上限、全数なら母集団の実測率を記録する。空の層は率を算出できない。除外側も同じ単位で記録する。既知の重大欠陥を修正した場合は改訂版の母集団を固定する。
- 初回比較の抽出数は固定する。審査後のtrain本文10万tokenと4層の充足が見込める場合のみ、別の固定標本種別で受入段階へ進む。受入は層ごと86群で重大欠陥0件、86群未満なら全数で0件。高リスク群も重大欠陥0件を要する。4層同時の判定には片側の層別有意水準0.0125を使用する。 [標本数の根拠](../../reports/tennis-vlm-cpt/axis-e-proposals.md#抜き取りの単位と合格値)

## 検証の範囲

取得層では既存の `test_collect_stops_on_disallow_or_uninterpretable_robots` と `test_robots_specific_exception_and_persistent_host_interval` を再実行する。新規の小さいHTTP・SQL・XML fixtureでは、Range無視・異なるContent-Range・robots拒否時に本文を読まないこと、保存済みバイトの改変を拒否すること、カテゴリ同名の異なる名前空間やfile項目を取り込まないこと、索引とrev IDの取り違えを検出することを確認する。在来の `test_pmc_frame_is_unique_license_filtered_and_complete`、`test_oai_holds_inconsistent_license_or_identity`、`test_meiji_contamination_screen_finds_lineage_exact_text_and_near_variant`、`test_minhash_requires_review_and_supports_per_language_calibration` を関連付けて実行する。追加の単体確認は、日英の誤判定、同じ原典のsplit漏れ、監査の標本数と全数の境界を合成入力で確かめる。実サイトとQwenのtokenizerを使う確認は実測runで行い、pytestのfixtureは外部通信なし・1ケース5秒以内を目安とする。
