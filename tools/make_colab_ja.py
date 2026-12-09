"""Colab 用ノートブック（train_chat_ja.ipynb）を生成する。

  python tools/make_colab_ja.py
"""
import json


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    md("# 日本語チャットLLM の学習（Colab）\n"
       "- ランタイム: **GPU（T4）** または **TPU** のどちらでも動きます（自動選択）\n"
       "- 学習の途中経過はチェックポイントとして **Google Drive** に保存され、切断しても再開できます\n"
       "- 旧版（senninai 構成）のチェックポイントとは互換性がありません。新しく学習し直してください\n"
       "- 学習データは data/ja_chat.jsonl（サンプル39件）。本番は自分のデータに差し替えてください"),
    code("!nvidia-smi -L || echo 'GPU なし（TPU ランタイムの場合は問題ありません）'\n"
         "!pip install -q tokenizers tqdm numpy"),
    code("from google.colab import files\n"
         "files.upload()  # senninai-ja.zip を選択\n"
         "!unzip -q -o senninai-ja.zip -d /content\n"
                  "%cd /content/senninai-ja"),
    code("from google.colab import drive\n"
         "drive.mount('/content/drive')\n"
         "SAVE_DIR = '/content/drive/MyDrive/senninai_ja'"),
    md("## 1a. 公開データを使う（推奨）\n"
       "`izumi-lab/llm-japanese-dataset-vanilla`（CC-BY-SA 4.0、約250万件）から必要な件数だけ取り込みます。\n"
       "取り込んだ出典は `data/SOURCES_ja_public.md` に記録されます。使う場合は下の `DATA` を変更してください。"),
    code("!pip install -q datasets\n"
         "!python tools/import_public_ja.py --max_samples 100000 --out data/ja_public.jsonl"),
    code("DATA = 'data/ja_public.jsonl'  # 公開データ。サンプルで試す場合は 'data/ja_chat.jsonl'"),
    md("## 1. データとトークナイザ\n"
       "`data/ja_chat.jsonl` に学習データを置きます（1行1会話の JSONL）。\n"
       "形式は `{\"messages\": [{\"role\": \"user\", \"content\": \"...\"}, {\"role\": \"assistant\", \"content\": \"...\"}]}` "
       "または `{\"input\": \"...\", \"output\": \"...\"}` です。"),
    code("!python -m senninai.prepare_chat --data {DATA} --tokenizer data/ja_tokenizer.json --vocab_size 8000"),
    md("## 2. 学習\n"
       "- `--steps` を増やすほど学習が進みます（データ量に応じて調整）\n"
       "- TPU は `--device auto` で自動的に使われます。手動指定は `--device xla`、GPU は `--device cuda`\n"
       "- 途中で切断されても、もう一度このセルを実行すると `last.pt` から再開します"),
    md("### 学習の規模の選び方\n"
       "- `--preset small`（約29M）: 動作確認・小さめのデータ向け\n"
       "- `--preset base`（約91M）: データが増えたら。T4 なら数時間が目安\n"
       "- GPU では `--compile` で高速化（初回のコンパイルに数分かかります）"),
    code("!python -m senninai.train_chat --data {DATA} --tokenizer data/ja_tokenizer.json "
         "--out {SAVE_DIR}/ja_chat --preset small --steps 5000 --batch_size 32 "
         "--eval_every 250 --save_every 500 --compile"),
    md("## 2b. 事前学習済みモデルの微調整（より高性能にしたい場合）\n"
       "ゼロから学習するより、既存の日本語モデルを微調整するほうが少ないデータで高い性能が出ます。\n"
       "`--model` に Hugging Face のモデルIDを指定してください（Colab の GPU で実行）。"),
    code("!pip install -q transformers peft accelerate\n"
         "!python tools/finetune_pretrained.py --model YOUR_MODEL_ID --data {DATA} "
         "--out {SAVE_DIR}/ft --lora --epochs 2 --merge"),
    md("## 3. 会話してみる"),
    code("from senninai.chat_ja import ChatBot\n"
         "\n"
         "bot = ChatBot(f'{SAVE_DIR}/ja_chat/best_model.pt', 'data/ja_tokenizer.json', device='auto')\n"
         "for q in ['こんにちは', '日本の首都はどこですか？', '1+1は？', '最近寒いですね']:\n"
         "    print('あなた:', q)\n"
         "    print('AI:', bot.reply(q))\n"
         "    print()"),
    code("# 複数ターンの会話（履歴を保持）\n"
         "bot.reset()\n"
         "print(bot.reply('今日は疲れました'))\n"
         "print(bot.reply('どうすれば元気になりますか？'))"),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

if __name__ == "__main__":
    with open("train_chat_ja.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("train_chat_ja.ipynb を生成しました")
