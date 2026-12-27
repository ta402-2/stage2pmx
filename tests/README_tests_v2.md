# stage2pmx v0.2 テスト一式(tests/)

**1コマンドで全部**:

```
zsh tests/run_tests_v2.sh           # 全部(100万頂点のステージ・初見ステージ3つを含む。約5〜6分)
zsh tests/run_tests_v2.sh --quick   # 重いステージと光焼き込み(--bake-lighting)を省く(約2〜3分。初見ステージ3つは入っています)
zsh tests/run_tests_v2.sh --heavy   # 複雑ステージのうち一番重いフェス会場(2,506 オブジェクト・約360万頂点)も回す(生成・変換・判定で数分。メモリは約8GB使う)
zsh tests/run_tests_v2.sh --gui     # 上に加えて、画面付きの Blender で実際のボタン操作(Esc・二重起動・プレビュー中の Esc)も試す(ウィンドウが開く)
```

終わりに「結果一覧・速度とメモリの表・総合 OK/NG」を出し、NG なら終了コード 1。
生成物(.blend / PMX / ログ / 画像)は全部、作業場所(既定は一時フォルダの下の `s2p_scratch/`。`S2P_SCRATCH` で変えられる)の
`s2p_v02/` の下。リポジトリの中にはゴミを置かない(`__pycache__` も最後に消す)。macOS・zsh 前提。`timeout` コマンドは使わない。

## 初めて回す前に(前提)

- macOS + Blender 5.2 系(`/Applications/Blender.app`)または 4.2 LTS(どちらでも全部合格します)。別の Blender を使うなら `S2P_BLENDER=<実行ファイル>`。
  **Blender の設定フォルダを汚したくないときは**、`BLENDER_USER_RESOURCES` / `BLENDER_USER_CONFIG` / `BLENDER_USER_DATAFILES` を一時フォルダに向けてから回します(テストは `--factory-startup` で動かしますが、設定フォルダの場所は環境変数で決まります)。
- **MMD Tools のソース(v4.5.14)** … stage2pmx 本体は使いませんが、テストの**答え合わせ(オラクル)**に使います(PMX の読み手の照合・v0.1 との差分テスト)。
  <https://github.com/MMD-Blender/blender_mmd_tools> を展開し、`S2P_MMD_TOOLS_PATH=<blender_mmd_tools フォルダ(中に mmd_tools/ がある)>` を付けて実行します。
  無い(フォルダだけ残って中身が消えている場合も含む)ときは、最初にそう表示して止まります。
  **どうしても用意できないときだけ** `S2P_NO_ORACLE=1 zsh tests/run_tests_v2.sh` で、MMD Tools と突き合わせる項目(S13 の MMD Tools の reader・`test_pmx_io.py` の MMD Tools を使うケース・
  `blind/eval_*.py` の MMD Tools との照合・`check_blind.py` の B05 の照合部分)と、v0.1 との差分テスト(v0.1 が MMD Tools 経由のため作れない)を「未実施(SKIP)」にして、残りを全部回せます。
  合格にはならず、終わりの一覧表にも「答え合わせ未実施」と出ます(`S2P_NO_ORACLE` を付けずに MMD Tools の照合が空振りしたときは、`check_blind.py` が FAIL にします)。
- 作業場所は再起動で消えても構いません(毎回シーンを作り直します)。`S2P_SCRATCH` / `S2P_WORK` で場所を変えられます。

```
S2P_MMD_TOOLS_PATH=~/work/blender_mmd_tools zsh tests/run_tests_v2.sh --quick
```

## 何を保証するか

| 層 | 見るもの | どこで |
|---|---|---|
| 形式 | PMX 2.0 / UTF-16LE / 追加UV 0 / 全頂点 BDEF1 / インデックスサイズ / ファイル末尾まで一致 / 面・数値・法線 | `check_pmx_v2.py` の S01〜S07 |
| 読み手の一致 | 独立パーサ(`s2p_testlib.parse_pmx_raw`)・MMD Tools の reader(答え合わせ専用)・本体の `pmx_reader.load` が同じ値を読む | S13 |
| 契約 | ボーン名/モーフ名(cp932 で 15 バイト以内・重複なし)、表示枠 Root/表情、テクスチャ(相対・`\` 区切り・実在・MMD で読める拡張子・画像として読める)、面の向き 99% 以上、輪郭線オフ | S08〜S14 |
| report.json | スキーマ、counts、materials 1対1、alpha_mode と PMX の整合、材質順(不透明→画像の透明→半透明)、パーツ/ボーン/モーフ/頂点の持ち主、excluded、manual | R01〜R05, P01〜P04, X01〜X06 |
| 中身 | **.blend を depsgraph で直接なめた正解**(`s2p_oracle.py`)と、三角形数・位置・パーツが材質ごと/パーツごとに一致。見えているオブジェクトが全部どこかのパーツに入っている | G01〜G07 |
| 意図 | 材質ごとの「画像/ベイク/単色/半透明/両面/UV/灰色代用なし/画像の中身(大きさ・平均色)」 | `expected_v2.json`(test_stage 28 ケース)/ `realistic_stage.manifest.json` |
| 負荷 | オブジェクト 2000 個・ベイク 200 回のステージで、ベイクがシーンの大きさに引きずられず(50 秒以内)、時間上限(環境変数 `S2P_BAKE_BUDGET_SEC`)を超えたときは残りを単色にして1件にまとめて報告し、単色の材質がオブジェクトごとに増えないこと。ベイクを毎回シーン全体を読み込む旧挙動に戻すと 75 秒かかって NG になる | `make_stress_stage.py` / `check_stress.py`(通常版のみ) |
| 退行 | v0.1(MMD Tools 経由)と同じ test_stage を材質ごとに比較(位置集合・UV・三角形・画像・向き・値) | `diff_vs_v01.py` |
| 独立性 | MMD Tools に一切触れない(`static_checks.py` の構文解析 + 「毒入り mmd_tools」で実行時にも検出) | `poison/`, `static_checks.py` |
| **初見ステージ(1発で全部 PMX になるか)** | 神社の境内(109個)・ライブ会場(165個)・教室(143個)を、**既定の設定のまま1回だけ**変換する。パーティクル・GN・コレクションインスタンス・別ファイルからのリンク・プロシージャル材質・カメラ/ライト/下書き/ガイド・エミッタ・影だけの旗・霧の箱などを含む。`blind/eval_*.py` が、report.json の自己申告に頼らず PMX を自分で読み直して判定(出るべき物が全部入っているか=頂点の位置を KD 木で照合・出てはいけない物が無いか・画像は元画像と画素比較・ベイクは面の UV で拾った平均色・単色は sRGB・透明はアルファ・ボーン/モーフ・MMD Tools の読み取りと一致)し、`check_blind.py` が合否にする(B01 欠けなし / B02 余計な物なし / B03 見た目 / B04 手作業 0 件 / B05 PMX として正しい / B06 発光・金属・パーツまとめをレポートが知らせる / B07 パーツが使える / B08 プレビューがシーンのカメラ視点 / B09 入れなかった物の理由)。プレビューも `check_preview.py` で判定 | `blind/make_*.py` / `blind/eval_*.py` / `check_blind.py`(`run_tests_v2.sh` の blind_shrine / blind_live / blind_room) |
| **複雑ステージ(複数シーン・数千オブジェクト・見落としやすい設定)** | 劇場(101個。複数シーンと2つのビューレイヤー・ヘアカーブ・ホールドアウト・ジオメトリノードで並べた約800席・紙吹雪・パック画像。出るべき物 62 個)・寄せ集め(112個。リンクした素材・2つのコレクションに入った物・EXR/16ビット/TGA/WebP の画像・リンク切れ・Non-Color の画像・影を落とさない空のドーム・同名のリンク元。出るべき物 75 個)・フェス会場(2,506個・Blender 評価で約149万頂点。パーティクル・GN・コレクションインスタンス・リンク・ヘアカーブ 5.3万本・屋台60軒ほか。出るべき物 2,212 個。`--heavy`)を、**既定の設定のまま1回だけ**変換する。`blind_complex/eval_*.py` が PMX を自分で読み直して判定し、`check_blind.py` が B01〜B09 に加えて固有の確認(B11 ヘアカーブがメッシュで入る・頂点が増えた理由が書いてある / B12 劇場: 紙吹雪 160/160・パーツとモーフの対応・ホールドアウト、フェス: 1パーツに潰れない・束ね用の親を割った・省略した名前を残す、寄せ集め: 2コレクション所属の物・同名のリンク元を別パーツに / B13 16ビット画像が残らない・TGA の文言・Non-Color の知らせ / B14 影を落とさない設定が材質に反映)で合否にする。Blender 4.2 では、劇場の変換が以前は毎回クラッシュしていた(ベイクの後始末)ので、その退行も見張る | `blind_complex/make_*.py` / `blind_complex/eval_*.py` / `check_blind.py`(`run_tests_v2.sh` の complex_theater / complex_kitbash / complex_festival) |
| ドラッグ＆ドロップ版 | `ドラッグ＆ドロップ版/` の中身と、同梱の `stage2pmx` が本体と1バイトも違わないこと。`PMX変換.command` を、空白・日本語・括弧を含む場所で本当に動かす(成功2・壊れた .blend・.blend1・.txt・存在しないファイルの混在 → 成功2/失敗4・終了コード1・元の .blend 不変・出力の PMX が `pmx_reader.validate` を通り report.json の数と一致・`cli.py` を直接動かした結果と PMX/画像が同一 / 入力なし・Blender の場所違い・設定行 → 終了コード2 / `EXTRA_OPTIONS` と `.app` 指定 / 端末(pty)に .blend をドラッグした入力)。`PMX変換.bat` は Mac では動かせないため、構造を点検する(CRLF・BOM 無し・**Shift_JIS(cp932)で保存**・`chcp 932` までと `chcp 65001` から後ろは ASCII・Shift_JIS の2バイト目が `|` `^` になる文字が無い・ラベル/goto/call 無し・( ) の対応・echo 本文の特殊文字・引用符・探す順番・終了コードの読み方・遅延展開が無効。UTF-8 で保存した .bat は、日本語版 Windows の cmd が日本語の行の長さを数え違えて行の途中を命令として実行することを、Windows 11 の実機で確かめている)。点検自身も、壊した .bat 19 通りを弾けるか確かめる(zsh が無い環境では `.command` の `zsh -n` を SKIP にする) | `check_launchers.py`(`run_tests_v2.sh` の launchers / chk_launcher) |
| ベイク画像の自動拡大 | 同じ計算模様を付けた 床 40m・壁 20m・箱 1m の小さなシーンを、既定と `--bake-detail 0` で変換し、ベイク画像が 4096/2048/1024 px と 1024 px×3 になること、レポートに『自動で大きくしました』の知らせが出る(0 では出ない)こと | `make_bake_detail_stage.py` / `check_bake_detail.py`(`run_tests_v2.sh` の scene_bake_detail / conv_bake_detail / chk_bake_detail) |
| 英語が既定 | 本体に利用者向けの日本語の文字列リテラルが残っていない(S07)・T() と画面の英語が全部 i18n_ja.py の辞書にある(S09)。`--lang en` で変換すると、ファイル名(conversion_report.txt など)とレポート・report.json の文章が英語になる。テスト一式は `S2P_LANG=ja` で日本語モードにして回す(判定文が日本語の文面を前提にしているため) | `static_checks.py`(S07/S09) / `check_lang_en.py`(`run_tests_v2.sh` の conv_lang_en / chk_lang_en) |
| レポート文面 | 変換レポート.txt の並び(手作業 → 確認 → 自動で直したこと)・同じ種類の行の畳み込みで件数が欠けない・チェックだけの文面が未来形 | `test_report_text.py` |
| UI 経路 | ボタン(convert / check)→ 一時コピー → 別プロセス。元の .blend のハッシュ・更新日時が不変、一時フォルダ・設定フォルダが汚れない。二重起動のガード・書き込めない出力先・失敗時に出力フォルダへ残る『変換ログ.txt』・古い report.json を成功と取り違えない・古い一時フォルダの掃除・「前回の変換/前回のチェック」の表示 | `test_ui_operator_v2.py` |
| UI 経路(画面付き) | モーダルの進み具合・Esc で子プロセスと孫プロセス(プレビューを描く Blender)まで止まる・一時フォルダが残らない・二重起動で子は1本 | `test_ui_gui.py`(`--gui` のときだけ) |
| プレビュー画像 | 3枚(変換前/変換後/比較)の大きさ・一色でない・同じ背景色・形の輪郭が重なる(IoU)・比較画像の左右が元画像と一致・カメラの計算(いろいろな点群が画面に収まりぎりぎりまで大きく写る)・シーンのカメラに写る点の割合(`camera_coverage`)・report.json の previews | `check_preview.py`(test_stage / realistic / 初見ステージ3つ)|
| プレビューの失敗 | 時間切れ・頂点が多すぎ・最初のエンジンが失敗(Workbench にやり直し)でも変換は成功のまま(警告だけ・一時フォルダが残らない)/ `--no-preview` で古い画像が消える / チェックだけでは作らない | `check_robust_cli.py` S10 |
| レビュー指摘の回帰 | 複数スロットのベイクが真っ黒にならない・材質名の重複・Windows の予約名の画像・ガラス/ボリューム/Holdout・空の土台のインスタンス・レンダー無効の仮の形・ヘア・リンク切れ・極小スケール・極端な座標・壊れた画像 | `make_review_stage.py` / `check_review_cases.py` |
| 異常系・手荒な使い方 | 書き込めない出力先・出力先がファイル・textures がファイル(利用者向けの説明文で止まる。テストは日本語モード)/ 出力先 = .blend のフォルダでも元画像を壊さない / 手直しされた PMX は退避 / 古い分割ファイルは前回が書いたものだけ消す / チェックを挟んでも記録を引き継ぐ / 途中の一時ファイルの掃除 / PMX のファイル名(絵文字・予約名・長いパス) | `check_robust_cli.py` |
| 効き目 | 本体を1箇所だけ壊して(全35通り: 面の向き・UV・軸・モーフ・隠し・パス区切り・ベイクのスロット・材質名・元画像の保護・PMX の退避・古い PMX の削除・仮の形・ガラス・極小スケール・プレビューの軸・プレビュー失敗で全体が失敗・リンク材質のベイク・エミッタ本体・カメラ非表示の物・単色の sRGB・パーツの1つへの潰れ・金属のベイク・プレビューのカメラ・強い発光の色・ヘアカーブを落とす・ヘアの太さ(5.x)・ホールドアウト・2コレクション所属・EXR の明るさ・影を落とさない設定・同名のリンク元・束ね用の親を割らない)、テスト一式が NG にできるか | `mutate_package.py` |
| 判定自身 | 壊した出力 約 75 種を「ちゃんと FAIL にできるか」(判定の判定)/ 実際の v0.2 出力を壊して差分テストが検出するか | `selftest_checker.py`, `selftest_diff.py` |

## ファイル

- `run_tests_v2.sh` … 全部を順に動かす。`summarize_tests_v2.py` が一覧表と終了コード。
- シーン生成: `make_test_stage.py`(既存・28ケース)/ `make_realistic_stage.py`(ライブ会場。約190オブジェクト・Blender頂点6.6万/三角形12.5万。
  床タイル・LED・トラス・スピーカー(コレクションインスタンス)・照明リグ(GN)・紙吹雪(パーティクル)・メタボール・アーマチュア・シェイプキー・
  隠した下書き など)/ `make_big_stage.py`(119万頂点・320オブジェクト)/ `make_edge_stage.py`(何も無い・ライトだけ・全部隠れている・面が無い・
  同名の別画像・変な名前)/ `make_stress_stage.py`(オブジェクト2000個・計算模様のベイク200回)。共通部品は `s2p_scenelib.py`。
- 初見ステージ: `blind/make_shrine.py`(和風・屋外。リンクした狛犬・パーティクルの木と低木・GN の飛び石・コレクションインスタンスの屋台・文字・カーブの鳥居)/ `blind/make_live.py`(ライブ・クラブ。
  サイリウム463本・吸音スパイク816個・紙吹雪240枚・入れ子のスピーカー・リンクしたウェッジ・ノードグループの金属)/ `blind/make_room.py`(教室。パック画像27枚・リンクした本棚・シェイプキーのカーテン・文字・ケーブル)。
  どれも `<出力フォルダ>/<名前>.blend` と `manifest.json`(制作者が知っている正解表: 出る/出ない・材質の見た目・個数)を作る。判定は `blind/eval_shrine.py` / `eval_live.py` / `eval_room.py`(Blender の中で、元 .blend を開いた状態で動く)→ `check_blind.py`。
- 複雑ステージ: `blind_complex/make_theater.py`(劇場)/ `make_kitbash.py`(寄せ集め)/ `make_festival.py`(フェス会場)が `<出力フォルダ>/<名前>.blend`・`manifest.json` などを作る(`<Blender> -b --factory-startup -P blind_complex/make_<名前>.py -- <出力フォルダ>`。4.2 / 5.2 のどちらでも動く)。判定は `blind_complex/eval_theater.py` / `eval_kitbash.py` / `eval_festival.py` → `check_blind.py`。
  `verify_*.py`(作った .blend を開き直して manifest と実物が合うかの確認)・`render_*.py`(レンダーして画像にする)・`run_festival_test.sh` は、ステージ自体の確認用で、`run_tests_v2.sh` からは呼ばれない。
- 判定: `check_pmx_v2.py`(中心)/ `expected_v2.json` / `s2p_oracle.py`(.blend の正解)/ `s2p_testlib.py`(独立パーサ・reader・比較)/
  `diff_vs_v01.py` / `check_check_only.py`(チェックだけが本変換の予告か)/ `check_rerun.py`(同じ出力先へ2回)/ `check_edge_cases.py` /
  `check_review_cases.py`(レビュー指摘の回帰)/ `check_preview.py`(プレビュー画像)/ `check_robust_cli.py`(異常系・再実行・プレビューの失敗。Blender を何十回か動かす)。
- レビュー指摘の回帰用のシーン: `make_review_stage.py`(rv_multislot / rv_names / rv_glass / rv_instances / rv_lib / rv_scale / rv_coords / rv_corrupt)。
- ドラッグ＆ドロップ版: `check_launchers.py`(`PMX変換.bat` / `PMX変換.command` と同梱コピーの点検。`--no-run` なら Blender を動かさず構造だけ)。
- 道具: `mutate_package.py`(本体を壊して効き目を確認。1つにつき quick を1回。全部で約 1 時間)/ `static_checks.py` / `selftest_checker.py` / `selftest_diff.py` /
  `test_ui_operator_v2.py` / `test_ui_gui.py`(画面付き)/ `poison/`(毒入り mmd_tools)。
- PMX 入出力: `test_pmx_io.py`(本体の writer/reader)。
- v0.1 時代のもの(`check_pmx.py`, `baseline_mmdtools.py`, `expected.json`, `run_tests.sh`, `test_ui_operator.py`, `oracle_v01/`)は
  v0.1 の記録とオラクルとして残してある(`oracle_v01/` は差分テストの答えとして使う)。

## 結果の読み方

`PASS` 期待どおり / `FAIL` 約束違い(NG・終了コード 1)/ `WARN` 設計次第で割れるもの・望ましいが必須でないもの(NG にはしない)/
`INFO` 参考 / `SKIP` 省略。WARN は一覧の下に出る。FAIL の詳細は `logs/<ステップ>.log` と `grade/<ステップ>.json`。

単体で動かす例(Blender の中):

```
blender -b --factory-startup -P tests/check_pmx_v2.py -- --scene realistic --out-dir <変換の出力> --blend <元の.blend> --grade out.json --require-a-reader
```

## ケースを足すとき

- test_stage にケースを足す: `make_test_stage.py` に作り、`expected_v2.json` の `cases` に「意図」(kind / texture / baked / alpha_mode / flat_color /
  double_sided / edge / uv_u_range / part / must_report)を書く。三角形数と位置は .blend から自動で求めるので書かない。
- realistic に足す: `make_realistic_stage.py` で `intent(材質, ...)` を呼ぶと manifest に記録される。隠したものは `hid(名前, 理由, "must"|"should")`。

## 前提・限界

- Blender 4.2.23 LTS と 5.2.2 LTS の両方で検証(全項目合格)。判定項目の数: 最後の確認(複雑ステージ3つを足し、`--heavy` でフェス会場も回した。MMD Tools のソースが無いので `S2P_NO_ORACLE=1`)= 5.2.2: 6,739 / 4.2.23: 6,737(失敗 0・警告 0)。複雑ステージを足す前の、MMD Tools の答え合わせまで含む最後の完全版 = 5.2.2: 6,767 / 4.2.23: 6,765(失敗 0・警告 0)。画面付き(`--gui` / `test_ui_gui.py`)は両方の版で 17 項目合格。MMD 本体での読み込みは未検証(PMX の構造は MMD Tools の reader と独立パーサで確認)。
  Windows(Windows 11・日本語ロケール・Blender 5.3.0)では、`run_tests_v2.sh` は zsh 前提なので回しておらず、Blender の中で動く次の4つだけを個別に回した: `make_test_stage.py`、`check_pmx_v2.py`(`PMX変換.bat` の出力。`S2P_NO_ORACLE=1` で 385 項目合格)、`check_launchers.py --no-run`(9 項目合格・zsh の構文検査は SKIP)、`test_ui_operator_v2.py`(44 項目合格・`UI.unwritable` は Windows では SKIP)。
  4.2 と 5.2 で結果が違う所(正常): 文字(テキスト)オブジェクトの PMX 頂点数(角の法線の評価が少し違う)、Voronoi(ボロノイ模様)のベイク画像の中身(Blender 自身の乱数配置が版で違う)、4.2 は画面なし(`-b`)だと `bpy.data.is_dirty` が常に True なので、`test_ui_operator_v2.py` はメモリ上の中身の指紋で「元のファイルを変更扱いにしていない」ことを確かめる。
  プレビュー(EEVEE)は、GPU の無い環境では Workbench に切り替わる(その経路は `S2P_PREVIEW_ENGINES=BOGUS,WORKBENCH` で確かめている。GPU が全く使えない環境での実機確認は未実施)。
- 本体の reader は `stage2pmx/pmx_reader.py` の `load(path)`(PmxModel を継承した結果)を呼ぶ前提(`read_pmx`/`load_pmx`/`read` でも可)。
- 速度の目安(`summarize_tests_v2.py` の `SPEED`): test_stage 20 秒 / realistic 60 秒 / big 60 秒を超えると WARN、その 6/5/10 倍で NG。
