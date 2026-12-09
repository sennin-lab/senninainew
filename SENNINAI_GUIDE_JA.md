# senninai ガイド（構成・実行方法）

日本語の日常会話と簡単な質問に答える小型チャットモデルを、**ゼロから学習**する経路と、
**事前学習済みモデルを微調整**する経路の2つで作るためのプロジェクトです。
CPU、Google Colab（GPU / TPU）、ブラウザ（ONNX）で動きます。

---

## 1. 配布物

| ファイル | 中身 |
|---|---|
| `senninai-ja.zip` | コードと学習データ（`data/ja_chat.jsonl`）を1つにまとめたもの |

展開すると次の配置になります。学習済みモデル・ONNXなどの生成物は含みません。

```
senninai-ja/
├── senninai/            … 本体（モデル・学習・推論）
├── tools/               … 微調整、ONNX書き出し、公開データ取り込み、Colab生成
├── web/                 … ブラウザ版（index.html / app.js / chat-core.js）
├── tests/               … テスト（Python と Node.js）
├── data/
│   ├── ja_chat.jsonl    … 学習データ（同梱サンプル39件）
│   ├── ja_tokenizer.json … 同梱データから作ったトークナイザ
│   └── README_DATA.md   … データの説明
├── train_chat_ja.ipynb  … Colab 用ノートブック
├── README.md
└── SENNINAI_GUIDE_JA.md … このファイル
```

## 2. ファイルの役割

| ファイル | 役割 |
|---|---|
| `senninai/chat_model.py` | モデル本体 ChatLM（RoPE・RMSNorm・SwiGLU・KVキャッシュ）。プリセット `small`（約29M）/ `base`（約91M） |
| `senninai/chat_format.py` | 会話の整形。損失は assistant の発話のみで計算 |
| `senninai/device.py` | 実行デバイスの自動選択（TPU → CUDA → MPS → CPU） |
| `senninai/prepare_chat.py` | 学習データからトークナイザ（BPE, 語彙8000）を作成 |
| `senninai/train_chat.py` | 学習。動的パディング、混合精度、Drive への保存と再開 |
| `senninai/chat_ja.py` | 推論（CLIでの対話）。`--quant` で CPU の int8 量子化 |
| `tools/finetune_pretrained.py` | 事前学習済みモデルの微調整（LoRA 対応） |
| `tools/export_chat_onnx.py` | ONNX への書き出し（int8 量子化、ブラウザ用の付属ファイル作成） |
| `tools/import_public_ja.py` | 公開の日本語データセットを学習形式（messages）に変換 |
| `tools/make_colab_ja.py` | Colab ノートブックの生成 |
| `web/chat-core.js` | ブラウザ／Node 共通のトークナイザ・チャット形式・サンプリング |

---

## 3. 環境

- Python 3.10 以上（3.12 で確認）
- 必須: `torch`, `tokenizers`, `tqdm`, `numpy`
- 微調整: `transformers`, `peft`, `accelerate`
- ONNX / ブラウザ書き出し: `onnx`, `onnxruntime`
- テスト（JS）: Node.js 18 以上、`onnxruntime-node`（任意）

```bash
pip install torch tokenizers tqdm numpy
pip install onnx onnxruntime            # ONNX 書き出しをする場合
pip install transformers peft accelerate  # 微調整をする場合
```

---

## 4. 学習データの形式

`data/ja_chat.jsonl` は**1行1データ**の JSONL です。次のどれでも使えます。

```json
{"messages": [{"role": "user", "content": "日本の首都はどこですか？"}, {"role": "assistant", "content": "日本の首都は東京です。"}]}
{"input": "日本の首都はどこですか？", "output": "日本の首都は東京です。"}
{"text": "事前学習用の文章。長文は自動で分割されます。"}
```

- `messages` / `input`+`output`: 会話データ。学習対象は assistant の発話だけです。
- `text`: 事前学習用の生テキスト。全文を学習します（経路Aのみ。経路Bの微調整では無視されます）。
- 同梱のデータは動作確認用の39件です。実用には数万件以上が必要です。

---

## 5. 実行方法

### 5-1. ローカル（CPU）でゼロから学習する

```bash
# (1) トークナイザを作る（データが変わったら必ずやり直す）
python -m senninai.prepare_chat --data data/ja_chat.jsonl --tokenizer data/ja_tokenizer.json

# (2) 学習（CPU は遅いので、まずは動作確認用に少ないステップで）
python -m senninai.train_chat --data data/ja_chat.jsonl --tokenizer data/ja_tokenizer.json \
    --out checkpoints/ja_chat --preset small --steps 2000 --threads 4

# (3) 会話する（CPU 向け int8 量子化つき）
python -m senninai.chat_ja --ckpt checkpoints/ja_chat/best_model.pt \
    --tokenizer data/ja_tokenizer.json --quant --threads 4
```

会話中は `/reset` で履歴を消し、`/quit` で終了します。

### 5-2. 学習の主なオプション（`train_chat`）

| オプション | 既定 | 意味 |
|---|---|---|
| `--preset` | small | `small`（約29M）/ `base`（約91M） |
| `--steps` | 5000 | 学習ステップ数 |
| `--batch_size` | 32 | バッチサイズ（メモリ不足なら下げる） |
| `--lr` / `--min_lr` | 3e-4 / 3e-5 | 学習率（コサイン減衰） |
| `--max_len` | 256 | 最大トークン長 |
| `--out` | checkpoints/ja_chat | 保存先（Drive のパスも可） |
| `--eval_every` / `--save_every` | 250 / 500 | 評価・保存の間隔 |
| `--compile` | off | GPU で torch.compile を使う |
| `--threads` | 自動 | CPU のスレッド数 |
| `--device` | auto | `auto` / `cuda` / `cpu` / `xla`（TPU） |
| `--no_resume` | off | 途中の `last.pt` から再開しない |

保存されるファイル: `best_model.pt`（評価損失が最良）, `last.pt`（再開用）, `config.json`。
途中で止まっても、同じコマンドを実行すれば `last.pt` から再開します。

### 5-3. 会話の推論（`chat_ja`）

```bash
python -m senninai.chat_ja --ckpt checkpoints/ja_chat/best_model.pt --tokenizer data/ja_tokenizer.json
```

| オプション | 意味 |
|---|---|
| `--device` | `auto` / `cuda` / `cpu` |
| `--threads N` | CPU のスレッド数 |
| `--quant` | CPU で int8 動的量子化（約2.8倍速、実測） |

### 5-4. Google Colab（GPU / TPU）

1. `train_chat_ja.ipynb` を Colab で開く
2. ランタイムを **GPU（T4）** か **TPU** にする
3. `senninai-ja.zip` をアップロードする（展開先は `/content/senninai-ja`）
4. 上から順にセルを実行する（Drive に接続し、学習結果を `MyDrive/senninai_ja` に保存）

- TPU は `--device auto` で自動選択されます（Colab の TPU ランタイムには `torch_xla` が入っています）。
- セッションが切れたら、学習のセルをもう一度実行すると `last.pt` から再開します。
- GPU では `--compile` が使われます。初回のコンパイルに数分かかります。

### 5-5. 事前学習済みモデルの微調整（より高い性能を狙う場合）

ゼロから学習するより、既存の日本語（多言語）モデルを微調整するほうが少ないデータで高い性能が出やすいです。

```bash
python tools/finetune_pretrained.py --model <Hugging FaceのモデルID> \
    --data data/ja_chat.jsonl --out checkpoints/ft --lora --epochs 2 --merge
```

| オプション | 既定 | 意味 |
|---|---|---|
| `--lora` | off | LoRA で微調整（メモリが少なくて済む） |
| `--lora_r` | 16 | LoRA のランク |
| `--lora_targets` | q/k/v/o/gate/up/down_proj | LoRA を付ける層（モデルに合わせて変更） |
| `--epochs` / `--batch_size` / `--grad_accum` | 2 / 4 / 4 | 学習量 |
| `--lr` | 2e-4 | 学習率 |
| `--merge` | off | LoRA を統合して単体のモデルとして保存 |

モデルのライセンスに従って使ってください。

### 5-6. ブラウザで動かす（ONNX）

```bash
# (1) ONNX に書き出す（web/ に model.onnx, config.json, tokenizer.json ができる）
python tools/export_chat_onnx.py --ckpt checkpoints/ja_chat/best_model.pt --out web/model.onnx

# (2) ローカルサーバで開く（file:// では読み込めません）
python -m http.server -d web 8000     # → http://localhost:8000
```

- モデルは int8 量子化されます（small で約34MB）。ブラウザでは small 構成を推奨します。
- 推論はブラウザ内だけで行われ、データは送信されません。
- 画面は ONNX Runtime Web 1.20.1 を CDN から読み込みます。

書き出しオプション: `--no_quant`（量子化しない）, `--tokenizer`（既定 `data/ja_tokenizer.json`）

---

## 5b. 公開データセットで学習する

公開の日本語データを使うと、同梱のサンプル（39件）より大幅に多様なデータで学習できます。

### 推奨データ: izumi-lab/llm-japanese-dataset-vanilla

| 項目 | 内容 |
|---|---|
| 列 | `instruction` / `input` / `output` |
| 規模 | 約250万件 |
| ライセンス | CC-BY-SA 4.0（出典表示と、同じ条件での共有が必要） |

### 取り込み（変換）

```bash
pip install datasets
# Hugging Face からストリーミングで必要な件数だけ取る（全件のダウンロードは不要）
python tools/import_public_ja.py --max_samples 100000 --out data/ja_public.jsonl

# ダウンロード済みの JSONL を使う場合
python tools/import_public_ja.py --local data-cc-by-sa.jsonl --max_samples 100000
```

| オプション | 既定 | 意味 |
|---|---|---|
| `--max_samples` | 100000 | 採用する件数の上限 |
| `--max_out` | 800 | 応答の最大文字数（長文は除外） |
| `--max_user` | 600 | 指示・入力の最大文字数 |
| `--shuffle_buffer` | 10000 | ストリーミング時の混ぜ具合 |

変換時に次を除外します: 指示が空のもの、応答が極端に短い・長いもの、同じ文字の繰り返しだけのもの、重複。
同時に `data/SOURCES_ja_public.md`（出典・ライセンス・件数）が作られます。

### 学習する

```bash
python -m senninai.prepare_chat --data data/ja_public.jsonl --tokenizer data/ja_tokenizer.json
python -m senninai.train_chat --data data/ja_public.jsonl --tokenizer data/ja_tokenizer.json \
    --out checkpoints/ja_public --preset small --steps 20000
```

最初は `--max_samples 20000` 程度で試し、性能を見てから増やしてください。

### ライセンスの注意

- 出典（`izumi-lab/llm-japanese-dataset-vanilla`）を表示してください。
- 変換したデータも CC-BY-SA 4.0 の条件で共有する必要があります。
- 学習したモデルを公開・商用利用する場合は、ライセンス条件を必ず確認してください（本書は法的助言ではありません）。

### 注意: 実行環境について

このプロジェクトの作業環境からはHugging Faceへ接続できなかったため、**取り込みの実データでの動作は未確認**です。
変換ロジックは同じ列構成の疑似データで検証しています。初回は小さい件数（例: 1000件）で試してください。

---

## 6. テスト

```bash
# Python（torch なしでも一部は動く）
python tests/test_chat_format.py

# JavaScript: トークナイザが Python と同じ ID になるか
node tests/js/tokenizer_test.js

# JavaScript: ONNX 推論まで通し（onnxruntime-node が必要）
NODE_PATH=<onnxruntime-node を入れた node_modules> node tests/js/e2e_test.js
```

**注意**: JS のテストは、先に `prepare_chat`（トークナイザ作成）と `export_chat_onnx`（`web/`）を実行している必要があります。
また `tests/js/fixtures.json` と `e2e_expected.json` は**同梱のサンプルデータ**から作ったものです。データを変えたら、テストの期待値も作り直してください。

---

## 7. よくあるトラブル

| 症状 | 対処 |
|---|---|
| `語彙数 ... がモデルの ... を超えています` | トークナイザを作り直す（`prepare_chat`）。語彙は8000以下にする |
| 旧版（GuppyLM 構成）のチェックポイントが読めない | 旧版とは互換性がないため、`train_chat` で学習し直す |
| `CUDA out of memory` | `--batch_size` を下げる。`--preset small` にする |
| 学習が遅い（CPU） | `--threads` を増やす。CPU では `--steps` を減らして動作確認だけにする |
| ブラウザで読み込めない | `file://` で開かず、`python -m http.server -d web 8000` を使う |
| ブラウザで `model.onnx` が見つからない | `export_chat_onnx` を実行して `web/` に出力する |
| 返答が意味をなさない | データ量が少ない（同梱データは39件）。データを増やして学習し直す |
| Colab で TPU が認識されない | ランタイムを TPU に変更してから、セルを上から実行し直す |

---

## 8. 制限事項

- 同梱データだけでは、学習データにない質問に答えられません。
- ブラウザ版は KV キャッシュがなく、生成のたびに全文を計算します。文が長いと遅くなります。
- 本記録の速度は CPU 1 コアでの測定です（int8: 約1.7ms/トークン、fp32: 約4.7ms/トークン）。GPU・TPU・ブラウザの速度は未測定です。
