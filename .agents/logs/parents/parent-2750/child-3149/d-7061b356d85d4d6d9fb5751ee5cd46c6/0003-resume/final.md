残り6バッチの教材生成と独立検査を、並列3件で起動しました。試行では22知識IDと92文中59文が審査を通り、合成候補はQwen3.5-4Bで3,129本文tokenでした。棚卸しと試行の累計は入力12,561,728 token（cache除外1,293,120）、出力461,065 tokenです。出力枠は338,935 token残っています。

試行ではJSTAの公認球と東京都の車いすテニス入門を、資料に帰属させた知識項目として回収しました。Tennis Canadaの対象節と東京都の入門は、自然抜粋の条件保持検査で保留です。最終shardでの出典セルと採用数は全バッチの結果から確認します。

残りバッチでは、観測条件が異なる例を優先するよう生成指示を絞りました。HEADは `355537970a5950a1b624083a6df861b4dda6a172` で、pre-commitは通過済みです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T125226Z_f8267bceb5e3_domain-corpus-curation-remaining"]}}