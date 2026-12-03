# テニス知識コーパスの先行研究

短時間のテニス映像から詳細イベントを判別するVLMに向け、テニス・ソフトテニスの知識コーパスの設計根拠を4軸で調べた。採否と設計値は #3138 の親の判断記録を参照する。 [親 #2750](https://github.com/Motoki0705/tennis-lab/issues/2750) · [調査 #3138](https://github.com/Motoki0705/tennis-lab/issues/3138) · [親の判断記録](https://github.com/Motoki0705/tennis-lab/issues/3138#issuecomment-7316424103) · [設計と収集基盤 #3143](https://github.com/Motoki0705/tennis-lab/issues/3143)

## 4軸のレビュー

| 軸 | 知見 | レビューと提案 |
| --- | --- | --- |
| A　ドメイン適応と能力保持 | テキストの追加学習で専門知識が得られる場合がある。既存VLMの言語側を更新すると、元の視覚・言語課題にも影響する。データ混合、LoRAと更新範囲、学習率、実token数を記録し、獲得と保持を前後で比べる根拠を整理した。 | [レビュー](axis-a-domain-adaptation-review.md) · [採否案](axis-a-proposals.md) |
| B　Web資料の選別と多様性 | 本文抽出、教育価値の選別、重複除去には利得がある一方、言語や候補集合の選別済み度で変わる。採用側と除外側の両方を監査し、少数クラスの知識や規則の条件が失われる箇所を見つける。 | [レビュー](axis-b-web-corpus-review.md) · [採否案](axis-b-proposals.md) |
| C　合成教材と混合 | 教材の形式、章節の構成、混合比、loss対象の選び方は別々の操作。形式変換や教材の構成で改善する実験がある。日英のテニス文書では出典・前提・例外を保ったまま加工できるかを先に監査する。 | [レビュー](axis-c-synthetic-data-review.md) · [採否案](axis-c-proposals.md) |
| D　スポーツ映像と資料の利用条件 | 接触時刻、打法、規則による判定、説明を支持する映像の根拠には異なる観測が必要。撮影視点と元の試合を追跡し、硬式とソフトテニスの規則・用語の対応、資料へのアクセス条件を出典ごとに確認した。 | [レビュー](axis-d-sports-video-review.md) · [資料の所在と利用条件](axis-d-source-survey.md) · [採否案](axis-d-proposals.md) |

## 追加調査 E　DAPTのデータ量と審査

#3261で、文献上の知識獲得の条件と、方針内で取得できるテニス本文の量を調べた。#3149の監査費用・欠陥と照合して、検証済み知識、広い本文、合成教材の受入条件と、根拠提示を先行する比較を提案した。 [文献レビュー](axis-e-dapt-scale-review.md) · [供給量と再現手順](axis-e-supply-inventory.md) · [採否案](axis-e-proposals.md)

## テキストのみのCPTがVLMへ与える影響

- **効果。** PITでは先に指示学習したテキストLLMが、新しい文書のCPT後に、学習した事実を質問から取り出す成績を改善した。VFAの既存VLMへのテキストSFTでも、画像を伴う推論課題の一部が改善した。実験で使った目的関数と入力は異なり、親指定のVLMへの自然文CPTが短時間のテニス映像の認識・時系列への依存を改善するかは未確認。 [PIT](axis-a-domain-adaptation-review.md#pit) · [VFA](axis-a-domain-adaptation-review.md#vfa) · [スポーツ映像研究の比較条件](axis-d-sports-video-review.md#テキスト-cpt-と映像による認識)
- **悪影響。** VFAのQwen2.5-VL-7Bでは直接テキストSFT後に汎用画像課題の平均が上がり、多言語画像課題の平均は46.29から34.37へ低下した。画像エンコーダとprojectorを固定しても、共有LLMの応答は更新で変わり得る。逐次画像SFTのCoINでは、回答形式を求める採点と意味中心の採点で忘却の測定値が異なった。本件の自然文CPT後の評価では、形式の遵守、回答の内容、動画の根拠を個別に測る。 [VFA](axis-a-domain-adaptation-review.md#vfa) · [CoIN](axis-a-domain-adaptation-review.md#coin)
- **対策と検証。** 視覚側を凍結したLLM側LoRA、学習率とtoken予算を抑えた更新、一般テキストや画像・動画と言語の対のreplayが比較候補。事前学習済みの同じcheckpointから始め、CPT前後と同一条件の動画SFT後で独立した知識QA、汎用動画、指示追従、詳細分類と根拠を測る。映像入力を隠した条件やフレーム順を変えた条件で、言語だけの推測と時間順への依存も調べる。凍結範囲、replay比、学習率、実token数の有効な組み合わせは未確認。 [軸Aのパイロット案](axis-a-proposals.md#パイロットで比較する条件) · [学習率とreplay](axis-a-domain-adaptation-review.md#lr-replay) · [LoRA](axis-a-domain-adaptation-review.md#lora) · [動画認識の保持](axis-a-domain-adaptation-review.md#vilco)

## 設計論点と根拠

| 論点 | 出典から確認できること |
| --- | --- |
| 知識体系 | F³Setは接触時刻と打法等の複数属性を扱い、TennisVARは回答と根拠打球を採点する。競技や施行版で同じ観測の意味が変わる例は公式規則の比較に根拠がある。 [映像ラベルと根拠](axis-d-sports-video-review.md#f3set) · [競技差](axis-d-source-survey.md#rules-and-stroke-differences) |
| Source policy | 一般評価で収集制限の影響が小さい場合でも、専門領域は特定の出典に依存し得る。軸Dの公開条件の調査では資料ごとに権利・到達性・robots.txtの判定が異なり、同じ資料でも本文・映像・注釈・コードに別の条件がある。 [収集制限の研究](axis-b-web-corpus-review.md#web収集のオプトアウトと専門知識) · [資料調査](axis-d-source-survey.md) |
| 品質rubric | FineWeb-Eduの英語での教育価値はテニス知識の正しさと別の測定対象。FineWeb2は言語別の選別結果を、MatchTimeは映像と説明の時刻ずれの影響を示す。 [Webの品質評価](axis-b-proposals.md#本文抽出と除外監査) · [映像の根拠](axis-d-sports-video-review.md#matchtime) |
| 知識密度 | 重複除去は可読な本文の量を変え、合成は同じ事実の出現回数を増やせる。文面の一致と、競技・版・前提を含む事実の同一性を照合してから、独立知識の数とカバレッジを評価する。 [重複候補の評価](axis-b-proposals.md#重複split独立した知識量) · [密度の算定案](axis-c-proposals.md#知識密度とカバレッジ) |
| 自然文と合成の混合 | FinePhraseの形式比較とDemystifyingの学習loss比較では、基準コーパス・モデル規模・予算が異なる。両者は同じ出典群と予算で比較する動機になり、固定比の転用を支える証拠は未確認。 [混合の比較条件](axis-c-synthetic-data-review.md#条件をそろえて解釈する) |
| Split | Leeらは長い一致部分と文書近似の両方で評価汚染を調べた。F³Set・TennisTV・TRACEは元資料を共有するため、派生データの元資料や元試合まで確認する必要がある。 [文書](axis-b-web-corpus-review.md#lee-ほかの重複除去研究) · [映像](axis-d-sports-video-review.md#起点と引用関係) |
| 終了基準 | 選別や教材化の集計平均に加え、希少セルの不足を追跡する必要がある。固定監査で版を比較し、根拠付き教材のcoverageと欠陥を記録する。能力保持と下流性能は後続段階の測定対象。 [監査と版の固定](axis-b-proposals.md#比較条件と終了判定) · [文化・言語別の比較](axis-a-domain-adaptation-review.md#vfa) |
| CPT形式 | PITは文書の次token予測とQAの回答部分のlossを個別に定義した。Beyond Rephrasingは同じ本文でも文書境界を変えた条件を比較した。章節のpackと映像SFTの教師形式を検査する根拠になる。 [PIT](axis-a-domain-adaptation-review.md#pit) · [章節境界と学習](axis-c-synthetic-data-review.md#beyond-rephrasing) · [映像教師の例](axis-d-sports-video-review.md#nvidia-sports-intelligence-playbooks) |

## 食い違い

| 論点 | 軸ごとの提案と適用条件 |
| --- | --- |
| 混合候補を作る時点 | Cは自然文と合成の比を100対0と80対20にした暫定候補を提示。AとBは自然文のみと混合を比べる案を出し、混合側の数値は保留。Dは映像付きSFTからの外挿を保留し、候補比率を次段階で絞る案を出した。試料を作る比率と、学習結果で選ぶ最終比率に関する記載を区別して読む。 [Aの採否案](axis-a-proposals.md) · [Bの採否案](axis-b-proposals.md) · [Cの採否案](axis-c-proposals.md#採否案) · [Dの採否案](axis-d-proposals.md#設計提案) |
| 知識密度の分母 | AとBはEOS等の特殊tokenの扱いを版で固定する案。Cは本文tokenの分母から除き、Dは本文と学習投入時のEOS等のtokenの別記を提案した。密度の比較と、packing・反復を含む実投入tokenの比較で分母が変わる。 [Aの採否案](axis-a-proposals.md) · [Bの重複・密度](axis-b-proposals.md#重複split独立した知識量) · [Cの密度算定](axis-c-proposals.md#知識密度とカバレッジ) · [Dの採否案](axis-d-proposals.md#設計提案) |
| 終了判定の段階 | Aは学習pilotでの最小改善幅と保持の許容差を含む案を提示。B・C・Dは今回のデータ版を品質監査と学習前検査で判定し、実学習の結論を後続に置いた。調査資料を作る工程と、同じデータを使って学習効果を確かめる工程で必要な証拠が異なる。 [Aのパイロット案](axis-a-proposals.md#パイロットで比較する条件) · [Bの終了案](axis-b-proposals.md#比較条件と終了判定) · [Cの終了案](axis-c-proposals.md#比較と終了判断) · [Dの終了案](axis-d-proposals.md#設計提案) |
