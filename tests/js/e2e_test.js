// 実行: NODE_PATH=/tmp/jsrt/node_modules node tests/js/e2e_test.js
// ONNX Runtime + トークナイザ + チャット形式を通しで確認する（Python 側の結果と一致するか）
const path = require('path');
const fs = require('fs');
const ort = require('onnxruntime-node');
const C = require(path.join(__dirname, '../../web/chat-core.js'));
const root = path.join(__dirname, '../..');

(async () => {
  const tokJson = JSON.parse(fs.readFileSync(path.join(root, 'data/ja_tokenizer.json'), 'utf-8'));
  const cfg = JSON.parse(fs.readFileSync(path.join(root, 'web/config.json'), 'utf-8'));
  const tok = new C.ByteLevelBPE(tokJson);
  const session = await ort.InferenceSession.create(path.join(root, 'web/model.onnx'));
  const expected = JSON.parse(fs.readFileSync(path.join(__dirname, 'e2e_expected.json'), 'utf-8'));

  let fail = 0;
  for (const e of expected) {
    const ids = C.buildPrompt(e.msgs, tok, cfg.max_seq_len, 160);
    const input = new ort.Tensor('int64', BigInt64Array.from(ids, x => BigInt(x)), [1, ids.length]);
    const { logits } = await session.run({ input_ids: input });
    const d = Array.from(logits.data);
    d[C.PAD] = -1e9; d[C.IM_START] = -1e9;
    const am = d.indexOf(Math.max(...d));
    const ok = am === e.argmax;
    if (!ok) fail++;
    console.log(ok ? 'OK ' : 'NG ', 'argmax js=', am, 'py=', e.argmax);
  }

  // 生成の速さ（CPU、1トークンあたり）
  const bot = new C.ChatBot({ ort, session, tokenizer: tok, maxSeqLen: cfg.max_seq_len });
  const t0 = Date.now();
  const reply = await bot.reply('こんにちは', { maxNew: 30 });
  const ms = Date.now() - t0;
  console.log('返答:', JSON.stringify(reply));
  console.log(`生成時間: ${ms} ms（最大30トークン）`);
  console.log(fail === 0 ? 'E2E OK' : `E2E ${fail} FAILED`);
  process.exit(fail ? 1 : 0);
})().catch(err => { console.error(err); process.exit(1); });
