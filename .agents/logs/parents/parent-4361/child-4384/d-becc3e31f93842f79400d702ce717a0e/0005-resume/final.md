{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 4397,
  "head_sha": "2f7ae66401ab9b94ba4527ccd3af17fa23b2a12f",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "Focal Lossの引用文書を刊行版へ統合し、読書カードにDOIとOpenAlex IDを追加した。旧HEADではWASBからの採録でカードが120枚から121枚に増えることを再現した。修正後はWASBの引用探索、DOI、arXiv、OpenAlexの4経路すべてで paper-2017-focal-loss に追記され、カード総数は120枚だった。各経路の再実行で変更はなかった。"
        },
        {
          "status": "passed",
          "summary": "入力86項目と採録103行を再照合し、81本すべての読書状態が未確認であることを確認した。kg_validate.py と kg_repro_paths.py --strict は指摘0件、既存の引用探索テスト9件とpush前の規約テスト64件が合格した。"
        },
        {
          "status": "passed",
          "summary": "修正済みHEADのpushと、同じready PRへの対応表・検証結果の反映を確認した。試験マージの第1親に対する84ファイルの差分は記録専用PRの範囲だった。PR APIの比較元SHAの不一致とVercelの配信レート制限はPR本文に記録した。"
        }
      ]
    }
  ],
  "wait": null
}