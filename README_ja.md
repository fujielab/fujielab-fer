# fujielab-fer

[English](README.md) | 日本語

**ブラウザで試せます:** [Hugging Face Spaces のデモ](https://huggingface.co/spaces/fujie/fujielab-fer-demo) で、カメラを許可すると、自分の顔の表情・valence / arousal・
AU・視線・頭部姿勢を見られます（CPU で動かしているので、結果の更新は毎秒数回です）。

千葉工業大学 藤江研究室の顔表情認識のモジュール（総合システムに組み込むライブラリ）とライブデモです。
研究室の（非公開の）顔表情・AU のベンチマークで表情・AU とも上位だった **py-feat Detectorv2（multitask v28）** を軸に、1 回の推論で

- 表情 7 クラス（neutral・happy・sad・surprise・fear・disgust・anger）の確率
- valence・arousal（-1〜1）
- AU 20 個の有無の確率（1・2・4・5・6・7・9・10・11・12・14・15・17・20・23・24・25・26・28・43）
- 視線（pitch・yaw）・頭部姿勢（pitch・roll・yaw）
- 478 点の顔メッシュ（dlib の 68 点も）・MediaPipe の 52 ブレンドシェイプ

を出します。py-feat 本体と同じ数値を保ったまま、**速さを 1 顔 53〜75 ms → 数 ms** にしました（下の「速さ」）。
さらに py-feat を教師にして軽い backbone に**蒸留したモデル**（精度は教師と同等、CPU で 4〜5 倍速い。下の「蒸留した軽いモデル」）と、
**音声対話向けの顔の特徴とトークナイザ**（マルチモーダルの VAP など。下の「対話向けの顔の特徴」）も用意しています。

## ライセンスとモデルの公開

- **コード**: Apache License 2.0（[LICENSE](LICENSE)・[NOTICE](NOTICE)）。`src/fujielab_fer/_pyfeat_v2.py` は py-feat（MIT）を元にしている。
- **学習済みのモデルは Apache License の対象外**です。実行時に取得し、それぞれの条件に従います。いずれも**研究目的のみ（非商用）**:

| モデル | 用途 | 条件 |
|---|---|---|
| [`py-feat/face_multitask_v2`](https://huggingface.co/py-feat/face_multitask_v2)（`face_multitask_v28.safetensors`） | 既定の表情のモデル | 作者が非商用の研究用と定めている。[LICENSE](https://huggingface.co/py-feat/face_multitask_v2/blob/main/LICENSE)・[py-feat のライセンスの文書](https://github.com/cosanlab/py-feat/tree/main/LICENSES) を参照 |
| InsightFace の SCRFD（`buffalo_l/det_10g.onnx`） | 顔の検出 | InsightFace の学習済みモデルは非商用の研究用 |
| [`fujielab/fujielab-fer-*`](https://huggingface.co/collections/fujielab/facial-expression-recognition-fujielab-fer-6ad832f4c51632df10cc6be3) | 蒸留した生徒・対話向けのトークナイザ | 研究目的のみ（非商用）。教師（py-feat）・ConvNeXt-V2 の ImageNet の重み（CC BY-NC 4.0）・学習に使ったコーパスの条件を引き継ぐ（各モデルカードを参照） |

py-feat のモデルは HF のリビジョン `66c65f28` に固定している（`FUJIELAB_FER_WEIGHTS` や `weights=` でローカルのファイルも指定できる）。
SCRFD は `~/.insightface/models/buffalo_l/` に無ければ InsightFace の GitHub のリリースから取得する（md5 を確認）。

## インストール

```bash
pip install fujielab-fer               # ライブラリと OpenCV のデモ（torch・timm・onnxruntime-gpu（Linux）・opencv ほか）
pip install "fujielab-fer[web]"        # ＋ Web UI のデモ（fastapi・uvicorn）
pip install "fujielab-fer[tensorrt]"   # ＋ 顔の検出を TensorRT の fp16 で（Linux。初回はエンジンの構築に十数分）
```

Python 3.11 以上。Linux では onnxruntime の GPU 版を入れる（CPU でも動く）。このリポジトリを clone した場合は、
`uv sync --extra web` で `.venv` を作り、下のコマンドを `uv run <コマンド>` で動かす。

## 使い方

```python
from fujielab_fer import FaceExpressionRecognizer

fer = FaceExpressionRecognizer()              # GPU があれば GPU。初回は重みを取得（HF・insightface）
faces = fer(frame_bgr)                        # list[FaceResult]（OpenCV の BGR の画像）
for f in faces:
    f.emotion_label, f.emotion                # "happy", {"neutral": 0.02, "happy": 0.95, ...}
    f.valence, f.arousal
    f.au["AU12"]                              # AU の有無の確率
    f.gaze, f.head_pose                       # ラジアン（py-feat の Fex と同じ向き）
    f.mesh, f.landmarks68                     # フレームの画素の座標
    f.to_dict()                               # JSON にできる dict（他のモジュールへ送る用）

faces = fer(frame_bgr, boxes=[[x1, y1, x2, y2]])   # 自前の顔の検出の枠を使う（検出を飛ばす）
```

- `FaceExpressionRecognizer(det_size=320)`: カメラの前の大きな顔なら検出の入力を小さくして速く。
- `detect_interval=3`: 検出を 3 フレームに 1 回にし、間のフレームは前のフレームで予測したメッシュから枠を作って追跡する。
- `box_smoothing=0.5, output_smoothing=0.5`: 枠と出力の指数移動平均（ライブでの揺れを抑える。デモの既定）。
- `with_gaze=False, with_blendshapes=False`: 視線・ブレンドシェイプの頭を回さない（少し速い）。
- `compile=False`: torch.compile を使わない（起動は速いが、推論は遅い）。
- `weights="fujielab/fujielab-fer-atto-192"`: 蒸留した軽いモデルを使う（HF のリポジトリ名・ローカルの safetensors のどちらでも。
  既定は py-feat v28）。デモ・Web UI・速さの計測も `--weights` で同じ。環境変数 `FUJIELAB_FER_WEIGHTS` でも指定できる。
- 表情のモデルだけを使うときは `MultitaskEngine`（256×256 の uint8 の BGR のチップ → 全出力）。

### デモ（OpenCV のウィンドウ）

```bash
fujielab-fer-demo --source 0                        # カメラ
fujielab-fer-demo --source in.mp4 --out out.mp4 --no-window --jsonl out.jsonl
fujielab-fer-demo --det-size 320 --detect-interval 3 # さらに速く
fujielab-fer-demo --no-compile                       # 起動を速く（torch.compile なし）
```

キー: `q`/Esc 終了・`m` メッシュ・`a` AU・`s` 平滑化 の切り替え。カメラは別のスレッドで読み続け、常に最新のフレームを
処理する（処理が追いつかなくても遅延が溜まらない）。

### Web UI のデモ（ブラウザのカメラ）

```bash
fujielab-fer-web                               # http://localhost:8000
```

- 画面は英語が既定で、上のボタン（または `?lang=ja`）で日本語に切り替えられる。
- ブラウザはカメラを「安全な接続」（HTTPS か localhost）でしか使わせない。別の PC のブラウザから使うときは
  `ssh -L 8000:localhost:8000 <サーバー>` で転送して手元で `http://localhost:8000` を開くか、LAN から直接開くなら
  `fujielab-fer-web --host 0.0.0.0 --ssl`（自己署名の証明書を `~/.cache/fujielab_fer/web/` に作る。初回はブラウザの警告を許可）。
- 仕組み: ブラウザがカメラの映像を自分で表示し、JPEG（長辺 640）を WebSocket で送る → サーバーは結果の JSON（1 顔 4 KB、
  メッシュ込み）だけを返す → ブラウザが映像の上に描く。映像はカメラの fps のまま滑らかで、結果は推論の速さで更新される。
  結果が返るまで次のフレームを送らないので、遅くても遅延が溜まらない。Gradio（や FastRTC）は描いた画像を送り返す作りで、
  遅延と描画の自由度の点でこちらにした。
- ほかのプログラムからも使える: `GET /health` がサービス名・版・約束（プロトコル）の版を返す。WebSocket のやり取りは
  [docs/ws_protocol.md](docs/ws_protocol.md)（英語）。
- 画面: 枠・メッシュ・視線の重ね描き（顔をクリックして選ぶ）、表情の確率、valence・arousal の円環図（直近 3 秒の軌跡）、
  表情の推移（直近 20 秒）、AU（顔の線画の部品を確率に合わせて動かし、0.5 以上の動きに矢印と名前を添える。番号と確率は
  折りたたみの中）、頭部姿勢・視線、処理時間。検出の間隔・平滑化・鏡像の切り替え、結果の JSONL の保存（「記録」）。
- 横長の画面では 1 画面に収まるように映像の高さを抑える。字・図の大きさは画面の大きさに比例し（スクリーンに映しても同じ
  割合）、字の大きさのボタンでさらに変えられる（ブラウザが覚える）。
- 接続ごとに追跡の状態を分け（`FaceExpressionRecognizer.session()`）、モデルは 1 つを共有する。
- `--codec <トークナイザ>` を付けると、元の対話向けの特徴とトークンから復号した特徴を並べて表示する（コードブックの段の数を
  切り替え）。動画のファイルを入力にするモードもある。
- 速さ（DISFA の動画を 640×480 の JPEG で送る Python のクライアント、TensorRT 640・compile）: 往復 16.5 ms（検出 3 回に 1 回で 9.7 ms）。
  ヘッドレスの Chromium（偽のカメラ）では、ブラウザ側の JPEG の作成も含めて 23 fps・往復 35 ms。

### 速さの計測

```bash
fujielab-fer-bench                          # 表情のモデルだけ（1・2・4・8 顔）
fujielab-fer-bench --source face.jpg        # 検出を含む全体
```

## 蒸留した軽いモデル

py-feat v28（ConvNeXt-V2 tiny）を教師にして、全出力（表情・VA・AU・視線・姿勢・メッシュ・ブレンドシェイプ）を、ラベルなしで軽い
ConvNeXt-V2 の生徒に蒸留した。**どの生徒も精度は教師とほぼ同じ**で、速さの差は GPU では小さく（教師も 2 ms）、**CPU で大きい**。

| 用途 | リポジトリ | 構成 | CPU（1 顔） |
|---|---|---|---|
| GPU あり・精度優先 | [`fujielab/fujielab-fer-nano`](https://huggingface.co/fujielab/fujielab-fer-nano) | ConvNeXt-V2 nano、頭 512、入力 224（28.5M） | 24.1 ms |
| GPU なし・速度優先 | [`fujielab/fujielab-fer-atto-192`](https://huggingface.co/fujielab/fujielab-fer-atto-192) | ConvNeXt-V2 atto、頭 256、入力 192（11.2M） | 8.2 ms |

```python
fer = FaceExpressionRecognizer(weights="fujielab/fujielab-fer-atto-192")
```

```bash
fujielab-fer-demo --weights fujielab/fujielab-fer-nano
fujielab-fer-web --weights fujielab/fujielab-fer-atto-192
FUJIELAB_FER_WEIGHTS=fujielab/fujielab-fer-atto-192 python my_app.py
```

HF のモデルが条件への同意を求める場合は、モデルのページで同意し、`hf auth login` でログインしてから使う。
重みの safetensors の metadata に構成（backbone・頭の幅・入力の大きさ）が入っているので、ライブラリがそれに合わせてモデルを組む。
`@<revision>` を付けると版を固定できる（例 `fujielab/fujielab-fer-nano@6ee0a23607333396c690bc86ff75bbf8e7f7844e`、完全なコミットのハッシュ）。

### 比べた生徒（すべて 40 万 × 12 エポック）

評価は 研究室のベンチマークと同じ顔の枠・同じ定義（UA は 7 表情、AU は 5 AU（1・2・4・6・12）の平均、DISFA は 3 フレームに 1 枚）。
「一致」は学習に使っていない顔 4,000 での教師との表情の argmax の一致。速さは表情のモデルだけ・1 顔、GPU は RTX 4060 Ti（他のジョブなし、
torch.compile ＋ CUDA Graph）、CPU は i9-12900K の 4 スレッド（`tools/speed_students.py` と同じ測り方）。

| モデル | 頭 | 入力 | パラメータ | 一致 | RAF UA | AffectNet UA | CCC V / A | DISFA AU F1 / AUC | EmotioNet AU F1 / AUC | GPU B=1 | GPU 8 顔（1 顔あたり） | CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 教師（py-feat v28、tiny） | 512 | 224 | 41.7M | — | 82.48 | 60.49 | 0.585 / 0.520 | 68.9 / 96.7 | 71.1 / 96.0 | 1.93 ms | 0.72 ms | 38.0 ms |
| **nano**（HF） | 512 | 224 | 28.5M | 95.2 | **82.83** | 60.43 | 0.584 / 0.520 | 70.7 / 96.1 | 71.8 / 96.0 | 1.39 ms | 0.45 ms | 24.1 ms |
| pico | 512 | 224 | 21.7M | 94.8 | 82.16 | 60.71 | 0.581 / 0.520 | 70.5 / 96.0 | 71.2 / 95.9 | 1.06 ms | 0.33 ms | 18.6 ms |
| femto | 512 | 224 | 17.7M | 94.3 | 81.58 | 60.66 | 0.581 / 0.517 | 71.1 / 96.1 | 71.9 / 96.0 | 0.95 ms | 0.28 ms | 14.5 ms |
| atto | 512 | 224 | 16.1M | 94.3 | 81.95 | 60.34 | 0.580 / 0.516 | 71.6 / 96.0 | 71.6 / 96.0 | 0.91 ms | 0.25 ms | 12.6 ms |
| atto | 256 | 224 | 11.2M | 94.5 | 81.40 | 60.60 | 0.580 / 0.517 | 70.3 / 96.0 | 71.5 / 95.9 | 0.81 ms | 0.22 ms | 9.2 ms |
| **atto**（HF、atto-192） | 256 | 192 | 11.2M | 93.4 | 82.09 | 60.60 | 0.581 / 0.516 | 70.5 / 95.9 | 71.6 / 96.0 | 0.75 ms | 0.19 ms | 8.2 ms |
| atto | 256 | 160 | 11.2M | 93.7 | 80.04 | 60.17 | 0.577 / 0.514 | 69.1 / 96.0 | 71.9 / 96.0 | 0.71 ms | 0.17 ms | 7.1 ms |

- 公開の 2 つの選び方: nano は表情・VA が最も教師に近く、メッシュ（0.46 px）・視線（2.68°）の差も最小。atto-192 は精度を保ったまま最も速い。
  入力 160 は 192 より 1 ms ほど速いだけで RAF の UA が 2 ポイント下がるので採らなかった。pico・femto・atto（頭 512）は精度も速さも
  2 つの間に入るだけ。
- 「頭」は AU・メッシュなどの頭の幅（py-feat の `afg_channels`）。512 は教師の頭の重みから始め、256 は新しく学習する。CPU では
  AU の頭（AFG）が atto の時間の 1/4 を占めていたので、256 にして 20% 速くした。
- CPU での全体（検出込み、DISFA の動画、検出の入力 320）: 教師 45 ms → atto（頭 512）24 ms、検出を 3 フレームに 1 回にすると 33 → 11 ms（89 fps）。
- atto（頭 512）の他の集合の UA（本モデル / 教師）: JAFFE 55.7 / 57.0・CK+ 87.8 / 87.3・AIST 58.2 / 58.0・FER2013 57.9 / 57.5・
  **ExpW 50.8 / 57.8**。ExpW だけ下がるのは、教師が ExpW だけ他のモデルより 8 ポイント高い（ExpW は py-feat の学習データに入っている）ことと合う。

### 蒸留のやり方

- **データ**: ラベルは使わない。コーパスの画像・動画から SCRFD で顔を検出し、py-feat と同じ切り出しの 256×256 の JPEG で貯める
  （66.8 万顔、8.6 GB）: AffectNet train 28.7 万・Hazumi 18.7 万・CMU-MOSEI 7.8 万・MELD 7.2 万・CREMA-D 2.2 万・RAF-DB train 1.1 万・
  RAVDESS 1.0 万。長い動画はキーフレームだけを復号（全フレームの復号の数十倍速い）。**評価に使う集合（AffectNet val・RAF-DB test・DISFA・
  EmotioNet・CK+・JAFFE・AIST・FER2013・ExpW）は使っていない**。
- **学習**: オンラインの蒸留（教師と生徒が同じ拡張の入力を見る。教師は fp16）。拡張はアフィン・左右反転・色・白黒・ぼかし・低解像度。
  損失は表情 KL・AU の BCE・視線の 180 ビンの KL・VA/メッシュ/姿勢/ブレンドシェイプの L1（教師の出力の標準偏差で割る）。
  生徒の backbone は ImageNet の事前学習、頭は形が同じなら教師の重みから。AdamW（lr 1e-3、cosine、warmup 1,500）、バッチ 128、
  40 万 × 12 エポック、重みの EMA、torch.compile。RTX 2080 Ti 1 枚で 2.5〜3.5 時間（atto 約 520 枚/秒、nano 約 385 枚/秒）。
  JPEG の復号（nvJPEG）と拡張は GPU で行う。
- 伸び方: どの生徒も 1 エポック目で AU はほぼ教師に並び、表情の UA は 6 エポックほどで追いつく。

### 手順（`distill/`）

```bash
# 1. 顔のチップを貯める（7 プロセス、約 1.5 時間。止めても続きから）
python distill/extract_faces.py --out <data>/fer_distill --workers 7 --pidfile <logs>/extract.pid

# 2. 評価用の集合（研究室のベンチマークの環境で。ベンチマークと同じ顔の枠）
<benchmark>/benchmark/facial_expression/.venv/bin/python distill/make_benchpack.py --out <...>/benchpack.pkl

# 3. 学習（1 本を GPU 1 枚で。止める: kill -- -$(cat <runs>/<名前>/pid)）
C="--epochs 12 --epoch-size 400000 --bs 128 --lr 1e-3 --warmup 1500 --compile"
bash distill/run.sh nano_t512 0 --backbone convnextv2_nano.fcmae_ft_in22k_in1k $C
bash distill/run_queue.sh 1 atto_s256_i192 "--backbone convnextv2_atto.fcmae_ft_in1k --afg-channels 256 --input-size 192 $C" \
                            atto_s256_i160 "--backbone convnextv2_atto.fcmae_ft_in1k --afg-channels 256 --input-size 160 $C"

# 4. 結果の表（エポックごと、または --last で最後だけ）
python distill/summarize.py <runs>/nano_t512 <runs>/atto_s256_i192 --last

# 5. ライブラリ経由で確かめる・速さを測る（重みはそのまま --weights に渡せる）
python tools/validate_benchmark.py --corpora raf,affectnet --weights <run>/student_ep12.safetensors
python tools/speed_students.py --device cpu --threads 4
```

`distill/`・`facefeat/`・`tools/` のスクリプトは研究室の計算機向けに書いたもので、コーパスの場所などが入っている。使うときは環境に
合わせて直す。`distill/profile_step.py` は学習の 1 ステップの内訳（読み込み・復号と拡張・教師・生徒）を測る。

学習で気をつけること:

- RTX 2080 Ti（Turing）は bf16 が遅いので fp16。fp16 では、頭のメッシュの射影がまれにあふれて NaN になったので、メッシュの融合を fp32 で
  計算し、生徒の `proj` の出力の大きさを教師に合わせてから始める。教師の出力が有限でない顔は損失から外す（ログの `teacher_nonfinite`）。
- 頭の幅を教師と変える（256 など）と教師から重みを写せない。AU の頭の `SCHead.s` は py-feat と同じ乱数で初期化する（0 にすると勾配が 0 で
  AU が全く学習されない。一度これで 12 エポックを無駄にした）。
- 顔の切り出しを並列で回すときは、同じ番号の worker が 2 つ動かないように（同じファイルに追記して索引が壊れる。今は排他のロックで防ぐ）。
  `pkill -f` で止めると、spawn した子（`multiprocessing.spawn`）が残るので、`--pidfile` のプロセスのグループごと止める。

## 対話向けの顔の特徴

音声対話のモデル（マルチモーダルの VAP など）に入れるための、顔の**パラ言語的な情報**（表情・頭の動き・視線）の
時系列の特徴とトークナイザ。個人性（顔の形・その人の普段の表情）はできるだけ入れない。

| 出力 | レート | 中身 |
|---|---|---|
| (1) 正規化した特徴 `z` | 25 Hz | 表情の対数確率 7・VA 2・AU の logit 20・ブレンドシェイプの logit 52・頭の回転 3・視線 2 の **86 次元**を、大量の対話の動画（下）の平均・標準偏差で正規化（`features.py`、係数は `assets/paraling_stats_{t,n}.json`） |
| 基準を引いた特徴 | 25 Hz | (1) から因果的な指数移動平均（τ 秒）を引いたもの（`RunningBaseline`）。「その人の普段の顔」を消す。**個人性を消すのに一番効くのはこれ** |
| (4b) トークン `codes` | 12.5 Hz | Mimi 型の因果的な codec（RVQ 8 段 × 256、1 段 8 bit → 8 段で 800 bps）。入力は基準（τ = 60 秒）を引いた特徴。遅れは 1 フレーム |
| (4b) 潜在 `latent` | 12.5 Hz | 量子化した 128 次元（使った段の和）。連続値で入れたいとき |

```python
from fujielab_fer import FaceExpressionRecognizer
from fujielab_fer.dialogue import FaceTokenizer, extract_video

fer = FaceExpressionRecognizer(weights="fujielab/fujielab-fer-nano")
tr = extract_video("talk.mp4", fer, model="n")         # 25 Hz: tr.z [T,86]・tr.valid [T]・tr.t [T]（一番大きい顔）
tok = FaceTokenizer.load("fujielab/fujielab-fer-facecodec-n")
enc = tok.encode(tr.z, tr.valid)                       # enc.codes [T/2, 8]・enc.latent [T/2, 128]・enc.z（基準を引いた入力）
rec = tok.decode(enc.codes[:, :4])                     # 段を減らして復号もできる → [T, 86]（enc.z と同じ空間）
```

```bash
fujielab-fer-dialogue talk.mp4 -o talk.npz --model n --codec fujielab/fujielab-fer-facecodec-n
fujielab-fer-dialogue pair.mp4 -o right.npz --crop 0.5,0,1,1    # 2 人が左右に並ぶ動画の右の人
```

- 実時間（カメラ）: `stream.FaceFeatureStream`（ばらつく fps の 1 枚ごとの結果 → 25 Hz の格子、基準の引き算）と
  `tok.stream()`（2 フレームごとにトークンと復号）。オフラインの `encode` と同じトークンになる（確認済み）。
- 土台のモデル（t = py-feat v28、n = nano）は、表情のモデルとトークナイザで合わせる（正規化の係数が違う）。
- 画素が正方形でない動画（Seamless Interaction の V01 など）は、`extract_video` が ffprobe で縦横比を読んで直す。

### モデル

| 名前 | 中身 |
|---|---|
| [`fujielab/fujielab-fer-facecodec-n`](https://huggingface.co/fujielab/fujielab-fer-facecodec-n) | nano を土台、τ = 60 秒、話者の敵なし |

`FaceTokenizer.load` は、書き出した dir（`model.safetensors`。学習に使った正規化の係数も入っていて、同梱のものと違えば警告）・
`facefeat/train_seq.py` の run の dir・HF のリポジトリ（`<owner>/<name>[@rev]`）を読む。

### 評価（学習に使っていない話者）

データ: MHHS（研究室で収録した対話コーパス）・NoXi・Hazumi・Seamless Interaction（Tabidachi・CEJC はターンテイキングの評価に
使うので入れない）。話者単位で分け、学習 2,760 本（205.7 時間）・検証 233 本・評価 313 本。

- **情報**: 特徴から (1)（基準を引かない元の値）を線形に復元（検証で当てはめ、評価で測る）した相関（86 次元の平均）。
  codec は自身の復号器で戻したものと入力（基準を引いた値）の相関も。
- **個人性**: 2 秒の窓の平均と標準偏差から話者を当てる（ロジスティック回帰、話者ごとに最後のセッションで評価）。
  MHHS 12 人（偶然 8.3 %、人数が少なくばらつく）・Seamless 97 人（偶然 1.0 %）。

| 特徴 | 次元 | 線形の復元 r | 自身の復号 r | 話者 MHHS % | 話者 Seamless % |
|---|---|---|---|---|---|
| (1) そのまま（n） | 86 | 0.942 | – | 90.8 | 88.6 |
| (1) 基準を引く τ = 20 秒 | 86 | 0.638 | – | 11.8 | 12.4 |
| (1) 基準を引く τ = 60 秒 | 86 | 0.658 | – | 16.4 | 13.8 |
| backbone の最後の段（c5、768 次元、t） | 768 | 0.842 | – | 99.8 | 96.1 |
| (3) TDNN（τ = 60、敵 0.5） | 128 | 0.692 | – | 48.4 | 16.5 |
| **(4b) codec（τ = 60、敵なし）** | 128 | 0.569 | **0.899** | 42.2 | 12.7 |
| (4b) codec（τ = 60、敵 3 つを入れ替え） | 128 | 0.565 | 0.873 | 43.3 | 14.3 |
| (4b) codec（τ = 60、敵 0.5、終盤に崩れた） | 128 | 0.540 | 0.752 | 35.5 | 10.0 |
| (4b) codec（τ = 60、confusion 2.0） | 128 | 0.477 | 0.776 | 31.1 | 8.7 |
| (4b) codec（τ = 20、敵 0.5） | 128 | 0.548 | 0.869 | 29.1 | 7.5 |
| (4b) codec（τ = 60、敵なし）2 段（200 bps） | 128 | 0.520 | 0.839 | 41.1 | 12.8 |
| (4a) HuBERT 型（t、基準なし、2 回目、因果的） | 256 | 0.797 | – | 82.4 | 79.1 |
| (4a) HuBERT 型（n、τ = 60、1 回目、因果的） | 256 | 0.658 | – | 70.4 | 36.6 |

（c5・HuBERT 型の行は、データの画素の縦横比を直す前の値。他は直した後。HuBERT 型は時間の文脈から個人性を拾い直し、基準を引いた入力でも漏れが大きい。）

分かったこと:

- 個人性のほとんどは「その人の普段の顔」（ブレンドシェイプ・AU の静的な偏り）にあり、**因果的な基準の引き算**で大きく減る
  （Seamless 88.6 → 13.8 %）。τ を短くするほど減るが、表情の「状態」の情報も減る（τ = 10〜300 秒で試し、20〜60 秒が釣り合う）。
- backbone の特徴（(2)、c5・gX・目）は個人性が強く（96〜100 %）、そのままでは入力に向かない。
- **話者の敵（勾配の反転）は、学習の話者では偶然まで下がるが、学習に使っていない話者にはほとんど効かない**
  （基準を引いた後では、敵の有無で漏れが変わらない）。さらに勾配の反転は敵の損失を上限なく大きくでき、
  終盤に崩れることがあった（敵の交差エントロピーが偶然の 7.3 → 11.3、復号の相関 0.84 → 0.75）。敵を一様分布に近づける
  confusion の損失（`--adv-mode confusion`、下限あり）は安定するが、復号が大きく下がる。それで既定は敵なしにした。
- 教師（t）と nano（n）の差は小さい（τ = 60 の codec の自身の復号で t 0.84・n 0.87〜0.90、漏れは同じ程度）。軽い nano を既定にした。

### 学習の手順（`facefeat/`）

```bash
# 1. 動画 → 25 Hz の特徴（教師と nano の両方、頭への入力のベクトルも）。マシン・GPU ごとに 1 つ（一覧を取り合う）
python facefeat/extract.py manifest --sources mhhs,noxi,hazumi,seamless --seamless-max-sec 360 --out <data>/seqfeat
bash facefeat/run_extract.sh <GPU> <何本目か>
# 2. 正規化の係数（コーパスごとの重みをそろえる）→ assets/、学習用のキャッシュ（基準を引く版も）
python facefeat/stats.py
python facefeat/seqdata.py build --model n --baseline 60
# 3. 学習と評価
bash facefeat/run_train.sh <GPU> codec_n_rb60 facefeat/train_seq.py --arch codec --model n --data paraling_n_rb60 --adv 0
python facefeat/eval_round.py --feats paraling_n_rb60,enc:<runs>/codec_n_rb60 --out <data>/eval/round2.jsonl
python facefeat/summarize_eval.py <data>/eval/round2.jsonl
```

気をつけること:

- **画素が正方形でない動画**: Seamless Interaction の V01 は 2160×2160 の画素を縦横比 9:16 で表示する。縦横比を無視すると顔が
  横に 1.78 倍伸びた画像がモデルに入る（抽出・デモの変換とも直してある）。
- **PyTorch の `TransformerEncoderLayer` の推論の fast path** は、頭ごとの 3 次元の float のマスク（ALiBi）を正しく扱わない
  （評価のときだけ結果が変わる）。`seqmodels.CausalTransformer` で切っている。
- **cuDNN の TF32**: 学習した codec は畳み込みの TF32 の丸めの差を大きくし、区切り方でトークンが変わる。
  推論（`FaceTokenizer`・`CodecStream`・評価）では切っている。
- Pascal・Maxwell の GPU（1080 Ti・TITAN X）は torch 2.8 cu126 の別の環境で、fp32 で学習する。

## 速さ

計測: RTX 4060 Ti。**GPU は他のジョブと共有**（使用率 99〜100%、load average 15〜20）で、空いた GPU ならもっと速い。
ベンチマークの「53 ms/顔」も同じ混んだ GPU での値で、同じ条件で py-feat を測り直すと 1 顔 75 ms（中央値）だった。

### 表情のモデル（1 顔あたり、`tools/tune_engine.py`・`tools/speed_engine.py`）

| 設定 | 壁時計 B=1 | GPU のカーネル時間 B=1 | 8 顔まとめて（1 顔あたり） |
|---|---|---|---|
| py-feat 本体（ベンチと同じ呼び方: 720p のフレームを GPU へ → 切り出し → 推論） | 75 ms | — | — |
| 自前の定義（同期の除去・AFG の融合・切り出しは cv2・出力の転送 1 回） | 14.2 ms | 7.4 ms | 7.0 ms |
| ＋ CUDA Graph ＋ channels_last | 13.3 ms | 6.4 ms | 6.5 ms |
| ＋ **torch.compile**（既定） | **6.5 ms** | **2.0 ms** | **2.7 ms** |
| （参考）CUDA Graph ＋ channels_last、視線・ブレンドシェイプなし | 6.8 ms | 3.8 ms | 3.0 ms |

効いたもの:

1. **B=1 の推論は GPU の計算（数 ms）より CPU からの起動が重い**。1 回の推論は約 700 個のカーネルからなり、共有の混んだ CPU・GPU では
   起動と同期の待ちが大半を占める。py-feat はさらに 1 回ごとに 2 回、GPU との同期をしていた（目の ROI の添字に Python の list を
   使っているため）→ 添字を buffer にして同期を除き、前処理からモデル・出力のまとめまでを **CUDA Graph** に載せた。
2. **torch.compile**（inductor）: ConvNeXt の LayerNorm・GELU などの細かい演算を融合し、GPU のカーネル時間を 6.4 → 2.0 ms に。
   py-feat のコメントには「compile で AU が 0.16 ずれる」とあるが、v28 では起きない（下の一致の表。初回に 1〜1.5 分、
   2 回目からは inductor のキャッシュで 20 秒ほど）。
3. **切り出しは CPU の cv2.warpAffine で 256×256 だけ**（0.05〜0.15 ms/顔）。py-feat はフレーム全体を GPU へ送って float にし、
   grid_sample で切り出していた。
4. 出力（AU・表情・VA・姿勢・視線・ブレンドシェイプ・メッシュ）を 1 本のテンソルにまとめ、CPU への転送を 11 回 → 1 回に。

### 全体（検出＋切り出し＋表情、DISFA の動画 1024×768・1 顔、`fujielab-fer-bench --source`）

| 構成 | 検出 | 表情 | 合計 |
|---|---|---|---|
| 検出の入力 640（ベンチマークと同じ）、onnxruntime の CUDA | 22.4 ms | 6.1 ms | 29.1 ms（34 fps） |
| 検出の入力 320 | 5.9 ms | 4.9 ms | 11.6 ms（86 fps） |
| 検出の入力 320、3 フレームに 1 回（間はメッシュで追跡） | 平均 2 ms | 6.7 ms | 8.8 ms（113 fps） |
| 検出の入力 640、**TensorRT fp16** | 8.4 ms | 6.2 ms | 15.0 ms（67 fps） |
| 検出の入力 640、TensorRT fp16、3 フレームに 1 回 | 平均 3 ms | 6.6 ms | 7.9 ms（126 fps） |

表情のモデルを速くした結果、**顔の検出（SCRFD、fp32 で 10 GFLOPs）が一番重い部分**になった。検出を軽くする手は:

- **検出の入力を小さく**（`det_size=320`）: カメラの前の対話相手のように顔が大きいときは十分。小さい顔は見落とす。
- **検出を間引いて追跡**（`detect_interval=N`）: 検出しないフレームは、前のフレームで表情のモデルが予測した 478 点のメッシュから
  枠を作る（MediaPipe と同じ考え方）。メッシュの外接矩形 → SCRFD の枠の変換は RAF-DB の 400 顔で推定し（`tools/fit_mesh_to_box.py`）、
  SCRFD の枠との IoU は中央値 0.92、その枠で推論し直したときの表情の確率の差は中央値 0.02。新しく現れた顔は次の検出まで出ない。
- **TensorRT**（`tensorrt` の extra で入れると `det_backend="auto"` が使う、fp16）: SCRFD 単体で 640 は 20.4 → 6.5 ms、
  320 は 6.9 → 5.3 ms（fp16 の枠の差は最大 0.03 画素）。ただし**初回のエンジンの構築が長い**（混んだ GPU で 640 が約 16 分、
  320 が約 20 分）。できたエンジンは `~/.cache/fujielab_fer/trt/det<size>/` に保存され、2 回目からは数秒で読める
  （onnxruntime はエンジンのファイル名に入力の大きさを入れず、別の大きさで作ると上書きするので、大きさごとにディレクトリを分けた）。
  320 では CUDA EP との差が小さいので、TensorRT が効くのは主に 640。

まだ試していない高速化:

- 表情のモデルの TensorRT 化（ONNX に出す。roi_align も ONNX の RoiAlign に対応）。compile で GPU の時間は 2 ms まで減っているので、
  効果は主に B=1 の CPU 側の手間。
- 検出と表情の推論を別の CUDA ストリーム・スレッドで重ねる（フレーム t の表情と t+1 の検出）。

## py-feat 本体との一致

`tools/validate_benchmark.py`: 研究室のベンチマークの集合を、**ベンチマークと同じ顔の枠**で、このライブラリ（cv2 の切り出し＋
torch.compile ＋ CUDA Graph）で推論し直し、ベンチマークが控えた py-feat 本体の予測と比べた。

| 集合 | 顔の数 | 表情の argmax の一致 | 確率の差（平均） | VA の差 | AU の差 | UA（7 表情）: 本ライブラリ / ベンチ | CCC V・A: 本ライブラリ / ベンチ |
|---|---|---|---|---|---|---|---|
| RAF-DB test | 3,068 | 99.67% | 0.0008 | 0.0016 | 0.0019 | 82.46 / 82.48 | — |
| AffectNet val | 3,999 | 99.60% | 0.0010 | 0.0017 | 0.0017 | 60.46 / 60.49 | 0.584・0.520 / 0.584・0.520 |

差は bf16 の丸めの揺れ（py-feat 自身の bf16 と fp32 の差と同じ大きさ。`tools/tune_engine.py`・`tools/compare_pyfeat.py`）。
AU の確率は最大で 0.09 ほど動く顔があるが、これは AU のグラフ（kNN）の辺が丸めで入れ替わるためで、py-feat の fp32 と bf16 の間でも同じ。
自前の SCRFD はベンチマーク（insightface）の枠と一致（RAF-DB の 100 枚で差の中央値 0 画素、`tools/check_detector.py`）。

## 構成

```
src/fujielab_fer/
├── _pyfeat_v2.py   py-feat の multitask モデルの、v28 で通る経路だけを取り出した定義（重みのキーは同じ）
├── engine.py       チップ → 全出力の推論器（CUDA Graph・torch.compile・channels_last・出力の転送 1 回）
├── crop.py         py-feat の切り出し（枠 ×1.2 → 長辺の正方形 → 256、反射で埋める）を cv2.warpAffine で
├── detector.py     SCRFD（insightface の buffalo_l の det_10g）を onnxruntime で（TensorRT の fp16 も）
├── recognizer.py   上位の API（検出 → 切り出し → 推論 → フレームの座標、追跡・平滑化）
├── features.py     対話向けの (1) の 86 次元・正規化（assets/paraling_stats_{t,n}.json）・因果的な基準の引き算
├── stream.py       実時間の 25 Hz の格子への合わせ込みと、トークナイザの逐次の実行
├── seqmodels.py    時系列のモデル（因果的な TDNN・Mimi 型の codec・HuBERT 型・話者の敵）
├── dialogue.py     動画 → 25 Hz の特徴 → トークン（extract_video・FaceTokenizer・fujielab-fer-dialogue）
├── demo.py         ライブデモ（OpenCV のウィンドウ）
├── web/            Web UI のデモ（server.py: FastAPI ＋ WebSocket、static/: index.html・app.js・style.css）
└── bench.py        速さの計測
tests/test_equivalence.py   py-feat 本体との一致（切り出し・推論器・CUDA Graph）
tools/                      py-feat との比較・設定ごとの速さ・検出器の照合・追跡の係数の推定・生徒の候補の速さ
facefeat/                   対話向けの顔の特徴の抽出・学習・評価
distill/                    蒸留（顔の切り出し・学習・評価・学習のキュー・ログの表）
```

## 注意

- 研究室のベンチマークの注意もそのまま当てはまる: py-feat v28 の学習データには DISFA・EmotioNet・ExpW が入っている
  （py-feat の[データセットの一覧](https://github.com/cosanlab/py-feat/blob/main/LICENSES/DATASETS.md)）ので、これらの集合での値は
  教師にとって（間接的に生徒にとっても）学習に使っていないデータでの値ではない。VA はモデルカードの値より低い（AffectNet の val の CCC 0.58 / 0.52）。
- AU20 は実質は機能しない（py-feat のモデルカードの F1 0.057）。
- 速さの数値は共有の GPU（他のジョブと同時）での値。空いた GPU ではさらに速い。

## 謝辞

このライブラリは [py-feat](https://github.com/cosanlab/py-feat) と [InsightFace](https://github.com/deepinsight/insightface) の
モデルと研究に依っています。研究で使う場合は py-feat も引用してください。
