# #3261 親の採否を反映して仕上げる

採否は https://github.com/Motoki0705/tennis-lab/issues/3261#issuecomment-7347858814 に記録した。PR #3266 に次を反映する。

1. `axis-e-proposals.md` に、提案ごとの採否と追加条件を書き、決定コメントへリンクする。各提案の本文の書き換えは最小限にする。
2. `DESIGN.md` の規模の節を変える。広い本文の40万tokenは「親の確認なしに拡張できる上限」で、量の天井ではないことを書く。超える拡張は、歩留まり・監査費・層別の充足を実測して親が判断する。合成の20%固定を廃止したことと整合させる。
3. 次の収集子Issueで測る経路として、Wikipediaの公式ダンプ（dumps.wikimedia.org、CC BY-SA）を `axis-e-supply-inventory.md` の保留行と、proposals の次工程に書く。#3143の取得器で判定する。記事のクロールとAction APIは使わない。本報告では取得も計数もしない。
4. PR本文を `Closes #3261` にして、受入条件ごとの証拠を揃える。

pre-commit、関連pytest、push前規約テストを通し、HEADと検証結果を書いて `done` で返す。費用はこのターンの実測を書く。
