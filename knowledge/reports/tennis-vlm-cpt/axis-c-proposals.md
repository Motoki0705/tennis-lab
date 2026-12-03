# テニスVLMコーパスの設計提案　軸C

#3138から統合担当へ提出する採否案。設計の採否と数値の確定は親が行う。データ版の根拠は、照合済みの知識、固定した監査、4モデルのtokenizer検査で揃える。CPT後の性能は次段階の評価に引き継ぐ。 [文献レビュー](axis-c-synthetic-data-review.md) · [#2750 §5.3.3–7・進捗概要](https://github.com/Motoki0705/tennis-lab/issues/2750) · [設計 #3143](https://github.com/Motoki0705/tennis-lab/issues/3143) · [整備 #3146](https://github.com/Motoki0705/tennis-lab/issues/3146) · [レビュー #3149](https://github.com/Motoki0705/tennis-lab/issues/3149) · [版固定 #3151](https://github.com/Motoki0705/tennis-lab/issues/3151)

## 採否案

| 対象 | 案 | 適用条件と根拠 |
| --- | --- | --- |
| 知識体系 | 採用 | 既存13 subtypeとの対応と、ソフトテニス／硬式・規則版を明示したtaxonomyを固定し、項目を条件・例外・出典付きで表現。各クラスタは候補整理に使い、基礎→時系列→対比→例外を章節にする。前提を同じ文脈に収められる長さを4 tokenizerで確認する。 [Cosmopedia v2](https://huggingface.co/blog/smollm#from-cosmopedia-v1-to-v2) · [Beyond Rephrasing](https://arxiv.org/html/2607.28109v2) · [ACER](https://arxiv.org/html/2510.26336v1) |
| source policy | 採用 | 人間合意の取得条件をsource registryへ記録し、取得・内部学習・生成器への入力・公開の可否を追えるようにする。複数出典の生成では各主張に根拠を対応付け、用途が未確認の資料に依存する項目を審査へ戻す。 [#2750 §5.3.4・進捗概要](https://github.com/Motoki0705/tennis-lab/issues/2750) · [Beyond Rephrasing Appendix I](https://arxiv.org/html/2607.28109v2) · [文化庁「AIと著作権について」](https://www.bunka.go.jp/seisaku/chosakuken/aiandcopyright.html) |
| 品質rubric | 採用 | 利用条件・分割・根拠・競技と版の整合を必須にし、合格文書の専門性・判別有用性・coverage・冗長性・構成・費用を個別に比較。自動検査は候補抽出、独立レビュアーは出典に戻って判定する。 [FinePhrase §5.2、Appendix E](https://arxiv.org/html/2604.13977v2) · [Beyond Rephrasing §6・8](https://arxiv.org/html/2607.28109v2) · [#2750 §5.3.7A](https://github.com/Motoki0705/tennis-lab/issues/2750) |
| 知識密度 | 採用 | 根拠を照合済みの意味的に独立した知識項目を、対象tokenizerの本文1,000 token当たりで数える。独立出典数、見えている条件と例外、分類に直結する知識、稀なセルのcoverageを併記。学習効用との対応は次段階で検証する。 [#2750 §5.3.7A](https://github.com/Motoki0705/tennis-lab/issues/2750) · [EntiGraph §4](https://arxiv.org/html/2409.07431) · [Rho-1 §2](https://proceedings.neurips.cc/paper_files/paper/2024/file/3322a9a72a1707de14badd5e552ff466-Paper-Conference.pdf) |
| 自然文と合成の混合 | 採用 | 正規化済み自然文を基準にし、出典に立脚する教材を同じtoken予算で一部混合する試料とmanifestを用意する。比率はモデル別に計測する。FinePhraseとDemystifyingは混合に利点を示す一方、生成方式・基準コーパス・評価尺度が異なる。 [FinePhrase §4.3、Appendix E.2](https://arxiv.org/html/2604.13977v2) · [Demystifying §4–5](https://arxiv.org/html/2510.01631v1) |
| 自然文と合成の最終比率 | 保留 | 比較用の暫定候補は自然文:合成を100:0と80:20。20%は自然文を主に残した小さな差分として試料化するための案。本件の最適値と学習時の再サンプル比率は未確認。出典の多様性、競技・言語・rareのcoverageを確保し、同予算の下流比較で選ぶ。 [Demystifying Figure 4](https://arxiv.org/html/2510.01631v1) · [DoReMi §6](https://arxiv.org/html/2305.10429v4) |
| split | 採用 | 出典の系統を生成前に固定し、翻訳・転載・近似重複・多出典の合成・同一文書の版を追跡する。既存映像val/testの派生物と独立知識QAを隔離し、ID・hash・近似一致を突合する。 [#2750 §5.3.4](https://github.com/Motoki0705/tennis-lab/issues/2750) · [Beyond Rephrasing Appendix I](https://arxiv.org/html/2607.28109v2) · [WRAP++ §2–3](https://aclanthology.org/2026.emnlp-main.1025.pdf) |
| レビュー終了 | 採用 | #3149の必須ゲート、重要欠陥ゼロ、coverage、改善の停滞と予算で判断する。固定監査と新規層化サンプルを用い、下流効果は未確認として残す。 [#3149](https://github.com/Motoki0705/tennis-lab/issues/3149) · [FinePhrase §5.1–2](https://arxiv.org/html/2604.13977v2) |
| CPTデータ形式 | 採用 | 根拠付きの本文を連続した次token予測用テキストとして保存し、出典・生成・splitのメタデータはshard上で追跡可能にする。FAQ等を含む章の境界と文章順を保持し、SFTの対話テンプレート・assistant側loss契約はSFT側で扱う。 [#2750 §5.3.5](https://github.com/Motoki0705/tennis-lab/issues/2750) · [Beyond Rephrasing §4–5](https://arxiv.org/html/2607.28109v2) |
| 出典なしの量産、合成100%の本候補、密度だけの順位付け | 不採用 | 出典不一致とテンプレート反復が蓄積し、自然文・稀なカテゴリ・例外のcoverageが落ちる。教材の使い分けと自然文の比較条件を残す。 [Cosmopedia](https://huggingface.co/blog/cosmopedia) · [FinePhrase Table 7、§5](https://arxiv.org/html/2604.13977v2) · [Demystifying Figure 1・4](https://arxiv.org/html/2510.01631v1) |
| DoReMiによる自動混合、Rho-1のloss mask、教材難度順の学習 | 保留 | 十分な大きさの独立検証層と参照モデル、追加の学習予算が必要。稀な例外、日英両方、指示追従と視覚能力を維持できる条件を次段階で調べる。 [DoReMi §6](https://arxiv.org/html/2305.10429v4) · [Rho-1 Appendix C](https://proceedings.neurips.cc/paper_files/paper/2024/file/3322a9a72a1707de14badd5e552ff466-Paper-Conference.pdf) · [ACER §4–5](https://arxiv.org/html/2510.26336v1) |

## 知識から教材を作る

1. 資料を競技・言語・版／施行時期・既存カテゴリに結び付け、同じ用語でも競技・版で意味が変わる場合は区別する。taxonomyの項目へ資料を割り当てた上で、同じトピック内で似た抜粋をクラスタ化する。クラスタに割り当たらない少数事例も付録や未解決項目に残す。 [Cosmopedia v2](https://huggingface.co/blog/smollm#from-cosmopedia-v1-to-v2) · [Beyond Rephrasing §3](https://arxiv.org/html/2607.28109v2)
2. 知識項目ごとに主張、適用条件、例外、競技・版、既存のラベル参照、`source_id`とページ・節・段落範囲を保持する。技術指導では典型的な手掛かりと分類の必要条件の強さを記す。多出典の結論には前提と結論を結ぶ根拠を保存し、意見の相違や図だけに依存する資料は状態を明示する。 [#2750 §5.3.3–4](https://github.com/Motoki0705/tennis-lab/issues/2750) · [WRAP++ §2](https://aclanthology.org/2026.emnlp-main.1025.pdf)
3. 章の前提・定義から順に説明し、比較表では競技・版・成立条件・反例と観測不能時の扱いを見出しに含める。FAQは審判判断の条件、手順教材は観測の順序、ケース教材は類似クラスの境界に使う。たとえば「ストロークとボレーの対比」を1節に置き、接触前のバウンドを確認できる場合・遮蔽で確認できない場合を別のケースにする。実映像の事実は元映像と許可を照合した教材でのみ扱う。 [FinePhrase §2.2・4.1](https://arxiv.org/html/2604.13977v2) · [#2750 §5.3.7B](https://github.com/Motoki0705/tennis-lab/issues/2750)
4. 独立監査は原資料からの前提・否定・例外・時系列の欠落、資料と矛盾する事例、競技や版の混同、機械的な導入文の反復を確認する。生成モデルの版、prompt版、入力出典と箇所、候補数と採否、改修履歴、token・時間を記録する。複数形式は新しい説明上の用途があるものを優先し、同じ知識IDを引き継ぐ。 [FinePhrase §5.2](https://arxiv.org/html/2604.13977v2) · [EntiGraph §7](https://arxiv.org/html/2409.07431) · [整備 #3146](https://github.com/Motoki0705/tennis-lab/issues/3146)

## 監査票の判定案

| 粒度 | 記録する判定と処置 |
| --- | --- |
| 出典 | URL・発行組織・取得日・文書版・content hash・取得根拠を結ぶ。明示ライセンスまたは親合意の内部学習経路を記録し、ログイン・有料契約・robots.txt・利用規約と許容用途を照合。原文は許可された非公開保存先で追跡する。用途が不明なら保留し、合成物にも来歴を継承する。 [#2750 §5.3.4・進捗概要](https://github.com/Motoki0705/tennis-lab/issues/2750) · [設計 #3143](https://github.com/Motoki0705/tennis-lab/issues/3143) |
| 主張 | 出典で支持、矛盾、根拠不足のいずれかとし、成立条件・例外が保たれたかも記す。重要主張に競技・版の混同や条件の欠落がある場合は当該教材を差し戻す。出典支持率と条件保持率は分母も示す。 [#2750 §5.3.7A](https://github.com/Motoki0705/tennis-lab/issues/2750) · [EntiGraph §7](https://arxiv.org/html/2409.07431) |
| 章節 | 分類に必要な観測、比較相手、前提、判定保留の条件を教材から読み取れるか確認する。章を通して条件が追える、別節の補助が必要、判断材料が不足の三段階を例として使う。定型文反復や冗長な例は件数を記録し、妥当な反復は役割を記す。 [Beyond Rephrasing Appendix B.5](https://arxiv.org/html/2607.28109v2) · [FinePhrase §5.2](https://arxiv.org/html/2604.13977v2) |
| 版 | 版/hashとrubricを固定し、基準版と対応する監査サンプルに加えて、合成・少数クラス・境界・出典の弱い層から新規サンプルを選ぶ。抽出対象と件数を記録し、自動検査が拾った候補と通過例の両方を確認する。レビューから改修に渡す際は、再現箇所、重大度、修正案、想定効果、再検査基準を残す。 [#2750 §5.3.7B–C](https://github.com/Motoki0705/tennis-lab/issues/2750) · [レビュー #3149](https://github.com/Motoki0705/tennis-lab/issues/3149) |

## 知識密度とカバレッジ

- **数える単位**　出典照合で採用された、独立に判定できる主張を一つとする。競技と規則版、成立条件・極性・例外を含めて意味を照合する。同じ定義の翻訳、語順の変更、複数形式への展開、同一原典の転載は同じ知識IDにする。成立条件を変える例外は、出典で検証できれば独立した対比項目として数える。版の改訂は意味の変化を検証してから別IDにし、同じ主張を裏付ける追加出典はその主張の根拠に加える。 [#2750 §5.3.7A](https://github.com/Motoki0705/tennis-lab/issues/2750) · [EntiGraph §2・7](https://arxiv.org/html/2409.07431)
- **計算**　モデル `m`・固定対象 `S` について、`D_m(S) = 1,000 × S にある検証済み知識IDの集合の要素数 / S の tokenizer m による本文token総数`。分母は採用された各出現を含み、padding・メタデータ・EOS等の特殊tokenを除く。分母ゼロは算出不能とし、各集計範囲で集合を取り直す。分類に直結する項目の部分集合でも同じ分母で計算し、絶対項目数を併記する。packing・繰り返しを含む入力token／loss対象tokenは実コスト比較に別集計する。truncationがあれば失われた項目を記録する。 [#2750 §5.3.5・7A](https://github.com/Motoki0705/tennis-lab/issues/2750) · [Rho-1 Table 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/3322a9a72a1707de14badd5e552ff466-Paper-Conference.pdf)
- **監査と集計**　同じスナップショット、tokenizer revision、知識同一性ルールで文書・節・shard・全体を集計する。層化サンプルを独立に二重採点し、根拠支持、条件保持、同義判定の一致率と不一致理由を残す。標本のみ照合したときは確認した範囲と母数を併記し、観察したユニーク数を全体件数に比例拡大しない。独立原資料数、重複率、未確認率、言語・競技・13 subtype・境界事例のカバレッジを件数とともに併記。適用不能セルと必要セルを事前登録し、必要セルの空きを明示する。 [#2750 §5.3.7A](https://github.com/Motoki0705/tennis-lab/issues/2750) · [レビュー #3149](https://github.com/Motoki0705/tennis-lab/issues/3149)

## 分割と学習前検査

- 取得段階でcanonicalな原資料のグループを作る。同じ原典の転載、翻訳、近似文書、新旧版を同一splitに割り当てる。同一グループの旧版は適用時期を個別に保存する。生成は一つのsplitの出典集合を入力にし、全祖先IDをたどれるようにする。異なるsplitの祖先を持つ生成物は隔離し、必要なら同splitの根拠だけで再生成する。 [#2750 §5.3.4](https://github.com/Motoki0705/tennis-lab/issues/2750) · [Beyond Rephrasing Appendix I](https://arxiv.org/html/2607.28109v2)
- meiji-4camのval/test映像・GT・教師説明と派生物は元動画・clip IDや来歴hashで検査する。独立知識QAは別グループの出典と独立に作った質問を使い、同一・近似テキスト照合、翻訳・言い換え候補の確認も行う。独立に発行された資料が同じ一般知識を扱うことはあり得るため、知識IDの一致だけで評価項目を捨てず、同一出典・同一設問の流入を調べる。最終testはレビューによる再選定から隔離する。 [版固定 #3151](https://github.com/Motoki0705/tennis-lab/issues/3151) · [Beyond Rephrasing Appendix I](https://arxiv.org/html/2607.28109v2)
- 章節の自然な読み順、図表の見出し・列・単位、FAQの問いと回答が同じ文脈に入ることを確認する。4モデルそれぞれのtokenizer revisionで、EOS、位置とattentionの境界、最大長、padding／loss対象、実token数を検査する。来歴と監査のメタデータはshardの列で保持し、`text`は読める教材として出力する。 [Beyond Rephrasing §4](https://arxiv.org/html/2607.28109v2) · [#2750 §5.3.5](https://github.com/Motoki0705/tennis-lab/issues/2750) · [版固定 #3151](https://github.com/Motoki0705/tennis-lab/issues/3151)

## 比較と終了判断

- **今回の比較**　自然文のみと出典付き教材を含む暫定混合を同じsplitから作り、各tokenizerで同一の本文token予算を設定する。自然文側の採択基準と競技・言語・重要カテゴリの割当を固定し、原資料グループ数の差と再出現回数も記録する。固定した監査対象で根拠一致、知識密度、coverage・条件保持、冗長性、教材の構成、生成と監査の費用を比較する。 [FinePhrase §3・4.3](https://arxiv.org/html/2604.13977v2) · [DoReMi §3](https://arxiv.org/html/2305.10429v4) · [レビュー #3149](https://github.com/Motoki0705/tennis-lab/issues/3149)
- **終了条件案**　親が初版監査前に必須セル、監査の標本数、改善と見なす最小差、最大ラウンド／費用を登録する。最低1回のreview→fix→re-reviewを行い、全件の来歴・権利・split・schema検査と4 tokenizerの検査を通し、独立監査で重要欠陥の残件がなく、必須セルのcoverageと条件保持を満たした版を採用候補とする。停滞は固定指標の改善があらかじめ定めた最小差以内で続き、追加で埋まる必須セルもない場合。暫定案は連続2ラウンドで、件数の少ないセルの不確かさは件数とともに扱う。予算上限到達時に必須条件が残る場合は未達を明示する。rubricを変えた回は旧版と新版を同じ版のrubricで再採点する。 [#2750 §5.3.7](https://github.com/Motoki0705/tennis-lab/issues/2750) · [レビュー #3149](https://github.com/Motoki0705/tennis-lab/issues/3149)
- **次段階のCPT対照**　指定checkpointのrevisionを固定し、同じ初期値・学習率schedule・バッチ・seed・実入力token数で、自然文のみと教材混合を比較する。章の構成を切り分ける比較では本文・順序・token予算を固定して章境界と節境界を切り替え、長さを揃えた別順序も予算に応じて対照にする。境界記号と実loss token数の差も計測する。緩やかな更新、視覚側凍結、汎用テキスト／マルチモーダルreplayは保持の検証候補とし、混合の自然／合成比とreplay全体の割合を併記する。既存instruct checkpointに対する許容学習率・token予算は未確認。 [Beyond Rephrasing §4・Appendix E–F](https://arxiv.org/html/2607.28109v2) · [VFA §3–4](https://aclanthology.org/2026.acl-long.407.pdf) · [#2750 §6.3](https://github.com/Motoki0705/tennis-lab/issues/2750)
- **次段階の採否**　独立知識QAに加え、固定した映像あり/なしでの詳細分類、少数クラス・棄却、映像根拠の正確性、汎用動画理解・指示追従の前後差を測る。B0−A0、B1−A1、B2−A2をそれぞれ固定条件で比較し、追加計算量の影響を見たい場合は同予算の汎用テキストCPTを対照にする。合格資料・知識ID当たりの生成と監査の費用、CPTの費用を別に測る。今回の代理指標による受入から先の学習効果は未確認。 [#2750 §6.3・7](https://github.com/Motoki0705/tennis-lab/issues/2750) · [VFA Table 2–4](https://aclanthology.org/2026.acl-long.407.pdf)
