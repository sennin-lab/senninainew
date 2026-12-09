/*
 * 日本語チャットのコア（ブラウザ / Node.js 共通・DOM 非依存）。
 *  - ByteLevel BPE トークナイザ（tokenizer.json を読む。Python の tokenizers と同じ結果）
 *  - チャット形式の整形（Python の chat_format.py と同じ規則）
 *  - ONNX Runtime でのサンプリング生成（top-p / 繰り返し抑制）
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.ChatCore = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const PAD = 0, IM_START = 1, IM_END = 2;

  // GPT-2 系の「バイト → 表示用文字」対応表
  function bytesToUnicode() {
    const bs = [];
    for (let i = 33; i <= 126; i++) bs.push(i);
    for (let i = 161; i <= 172; i++) bs.push(i);
    for (let i = 174; i <= 255; i++) bs.push(i);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
    }
    const map = new Array(256);
    for (let i = 0; i < bs.length; i++) map[bs[i]] = String.fromCharCode(cs[i]);
    return map;
  }
  const B2U = bytesToUnicode();
  const U2B = new Map();
  for (let b = 0; b < 256; b++) U2B.set(B2U[b], b);

  // ByteLevel の事前分割（tokenizer.json の use_regex=true と同じ）
  const PRE_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

  class ByteLevelBPE {
    constructor(tokJson) {
      this.vocab = tokJson.model.vocab;               // token文字列 -> id
      this.idToTok = [];
      for (const t of Object.keys(this.vocab)) this.idToTok[this.vocab[t]] = t;
      this.ranks = new Map();                         // "a b" -> 優先順位
      tokJson.model.merges.forEach((m, i) => {
        this.ranks.set(Array.isArray(m) ? m.join(' ') : m, i);
      });
      this.specials = (tokJson.added_tokens || [])
        .filter(a => a.special)
        .sort((x, y) => y.content.length - x.content.length);
    }

    _bpe(parts) {
      while (parts.length > 1) {
        let best = -1, bestRank = Infinity;
        for (let i = 0; i < parts.length - 1; i++) {
          const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]);
          if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
        }
        if (best < 0) break;
        const a = parts[best], b = parts[best + 1];
        const out = [];
        let i = 0;
        while (i < parts.length) {
          if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { out.push(a + b); i += 2; }
          else { out.push(parts[i]); i++; }
        }
        parts = out;
      }
      return parts;
    }

    _encodeOrdinary(text, ids) {
      PRE_RE.lastIndex = 0;
      let m;
      const enc = new TextEncoder();
      while ((m = PRE_RE.exec(text)) !== null) {
        const bytes = enc.encode(m[0]);
        const chars = Array.from(bytes, b => B2U[b]);
        for (const piece of this._bpe(chars)) {
          const id = this.vocab[piece];
          if (id !== undefined) ids.push(id);
        }
      }
      return ids;
    }

    // 特殊トークン（<|im_start|> など）は分割せずにそのまま id にする
    encode(text) {
      const ids = [];
      let rest = text;
      while (rest.length) {
        let hit = null, at = -1;
        for (const s of this.specials) {
          const k = rest.indexOf(s.content);
          if (k >= 0 && (at < 0 || k < at)) { at = k; hit = s; }
        }
        if (!hit) { this._encodeOrdinary(rest, ids); break; }
        if (at > 0) this._encodeOrdinary(rest.slice(0, at), ids);
        ids.push(hit.id);
        rest = rest.slice(at + hit.content.length);
      }
      return ids;
    }

    decode(ids) {
      const bytes = [];
      for (const id of ids) {
        if (id === PAD || id === IM_START || id === IM_END) continue;
        const tok = this.idToTok[id];
        if (tok === undefined) continue;
        for (const ch of tok) {
          const b = U2B.get(ch);
          if (b !== undefined) bytes.push(b);
        }
      }
      return new TextDecoder('utf-8').decode(new Uint8Array(bytes));
    }
  }

  // ---- チャット形式（chat_format.py と同じ）----
  function encodeMessage(role, content, tok) {
    const head = [IM_START, ...tok.encode(role + '\n')];
    const body = [...tok.encode(content.trim()), IM_END];
    return head.concat(body);
  }

  function buildPrompt(history, tok, maxLen, maxNew) {
    const budget = maxLen - maxNew - 1;
    const start = [IM_START, ...tok.encode('assistant\n')];
    let turns = history.map(m => encodeMessage(m.role, m.content, tok));
    const total = () => turns.reduce((s, t) => s + t.length, 0) + start.length;
    while (turns.length && total() > budget) turns.shift();
    return turns.flat().concat(start);
  }

  // ---- サンプリング ----
  function sampleNext(logits, ids, o) {
    const V = logits.length;
    const lg = new Float64Array(V);
    for (let i = 0; i < V; i++) lg[i] = logits[i];
    const seen = new Set(ids.slice(-64));
    for (const t of seen) {
      lg[t] = lg[t] > 0 ? lg[t] / o.repetitionPenalty : lg[t] * o.repetitionPenalty;
    }
    const temp = Math.max(o.temperature, 1e-5);
    for (let i = 0; i < V; i++) lg[i] /= temp;
    lg[PAD] = -Infinity;
    lg[IM_START] = -Infinity;

    let mx = -Infinity;
    for (let i = 0; i < V; i++) if (lg[i] > mx) mx = lg[i];
    const p = new Float64Array(V);
    let z = 0;
    for (let i = 0; i < V; i++) { p[i] = Math.exp(lg[i] - mx); z += p[i]; }
    const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => p[b] - p[a]);

    // top-p: 累積確率が topP を超えたところで打ち切る
    const keep = [];
    let cum = 0;
    for (const i of order) {
      const pi = p[i] / z;
      if (cum >= o.topP) break;
      keep.push([i, pi]);
      cum += pi;
    }
    const total = keep.reduce((s, [, pi]) => s + pi, 0);
    let r = Math.random() * total;
    for (const [i, pi] of keep) {
      r -= pi;
      if (r <= 0) return i;
    }
    return keep[keep.length - 1][0];
  }

  class ChatBot {
    /**
     * @param {object} opts
     *  ort: onnxruntime の名前空間（ort.Tensor を使う）
     *  session: InferenceSession（入力 input_ids、出力 logits）
     *  tokenizer: ByteLevelBPE
     *  maxSeqLen: モデルの最大長
     */
    constructor({ ort, session, tokenizer, maxSeqLen }) {
      this.ort = ort;
      this.session = session;
      this.tok = tokenizer;
      this.maxSeqLen = maxSeqLen;
      this.history = [];
    }

    async generate(prompt, o = {}) {
      const opts = {
        maxNew: 160, temperature: 0.7, topP: 0.9, repetitionPenalty: 1.1,
        onToken: null, ...o,
      };
      const ids = prompt.slice();
      const maxNew = Math.min(opts.maxNew, this.maxSeqLen - ids.length);
      const out = [];
      for (let step = 0; step < maxNew; step++) {
        const input = new this.ort.Tensor(
          'int64', BigInt64Array.from(ids, x => BigInt(x)), [1, ids.length]);
        const res = await this.session.run({ input_ids: input });
        const next = sampleNext(res.logits.data, ids, opts);
        if (next === IM_END) break;
        ids.push(next);
        out.push(next);
        if (opts.onToken) opts.onToken(this.tok.decode(out));
      }
      return this.tok.decode(out).trim();
    }

    async reply(text, o = {}) {
      const maxNew = o.maxNew ?? 160;
      this.history.push({ role: 'user', content: text });
      const prompt = buildPrompt(this.history, this.tok, this.maxSeqLen, maxNew);
      const answer = await this.generate(prompt, o);
      this.history.push({ role: 'assistant', content: answer });
      return answer;
    }

    reset() { this.history = []; }
  }

  return { ByteLevelBPE, ChatBot, buildPrompt, encodeMessage, sampleNext, PAD, IM_START, IM_END };
});
