// 実行: node tests/js/tokenizer_test.js
const path = require('path');
const fs = require('fs');
const { ByteLevelBPE } = require(path.join(__dirname, '../../web/chat-core.js'));
const tokJson = JSON.parse(fs.readFileSync(path.join(__dirname, '../../data/ja_tokenizer.json'), 'utf-8'));
const fixtures = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures.json'), 'utf-8'));
const tok = new ByteLevelBPE(tokJson);
let fail = 0;
for (const f of fixtures) {
  const got = tok.encode(f.text);
  const same = JSON.stringify(got) === JSON.stringify(f.ids);
  const dec = tok.decode(f.ids) === f.decoded;
  if (!same || !dec) {
    fail++;
    console.log('NG', JSON.stringify(f.text), same ? '' : `ids: js=${got} py=${f.ids}`, dec ? '' : `decode: ${tok.decode(f.ids)}`);
  }
}
console.log(fail === 0 ? `ALL ${fixtures.length} TOKENIZER CASES MATCH PYTHON` : `${fail} FAILED`);
process.exit(fail ? 1 : 0);
