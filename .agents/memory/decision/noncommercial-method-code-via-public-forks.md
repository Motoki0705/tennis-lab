---
title: 非商用研究ライセンスの外部手法コードは、Motoki0705配下の公開forkで改変を管理する
summary: 非商用研究限定の外部手法コードは研究用途として使ってよい。改変はMotoki0705配下の公開forkにcommitし、tennis-labには接続コード・固定commit・ライセンス情報だけを置く。
applies_to: all
source: '2026-12-02 掲示板での人間の回答（#2710 の質問「4手法の非商用ライセンスと公式コードの置き場所」に選択肢Aを回答）。転記: https://github.com/Motoki0705/tennis-lab/issues/2710#issuecomment-7330748577'
created: &id001 2026-12-02
last_verified: *id001
evidence: LICENSES.md の Motoki0705 fork の行（GVHMR・nht など）と、#2710 の各run READMEの fork 表を確認する。
citations:
- path: LICENSES.md
  symbol: Motoki0705/GVHMR
---

Inria 3DGS系ラスタライザ、NVIDIA Source Code License（nvdiffrast）、Academic Public Licenseなど、非商用の研究・評価だけを許す外部手法のコードについて、人間は次を選んだ。

- 使ってよい: 非商用の研究用途として導入・改変する。
- 管理方法: 公式repoを Motoki0705 配下に公開forkし、改変はfork側の作業branchにcommitする。NHT・GVHMRのforkと同じ方式。
- tennis-labに置くもの: 自前の接続コード、forkの固定commit、LICENSES.mdへの追記だけ。手法のコード自体はtennis-labへ取り込まない。
- 選ばなかった案: forkを作らずパッチファイルをknowledgeに同梱する案、改変を公開しない案、非商用手法を使わない案。

同種の研究用途の外部手法（3DGS系の再照明・天候編集など）では、この方式を前提にしてよい。商用利用や、成果物の外部配布が絡む場合は、改めて人間に確認する。
