// 画面の制御。推論ロジックは chat-core.js にある。
(async function () {
  const $ = (id) => document.getElementById(id);
  const log = $('log'), input = $('input'), send = $('send'), status = $('status');

  function addMsg(role, text) {
    const div = document.createElement('div');
    div.className = 'msg ' + (role === 'user' ? 'me' : 'ai');
    div.textContent = text;
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    return div;
  }

  try {
    status.textContent = 'モデルを読み込み中…（初回のみ数秒〜）';
    const [cfg, tokJson] = await Promise.all([
      fetch('config.json').then(r => r.json()),
      fetch('tokenizer.json').then(r => r.json()),
    ]);
    // 1スレッドで十分軽く動く。複数スレッドは cross-origin 隔離が有効な場合のみ
    if (ort.env && ort.env.wasm) {
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    }
    const session = await ort.InferenceSession.create('model.onnx', {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    const bot = new ChatCore.ChatBot({
      ort, session,
      tokenizer: new ChatCore.ByteLevelBPE(tokJson),
      maxSeqLen: cfg.max_seq_len,
    });
    status.textContent = '準備完了（ブラウザ内で推論します）';
    input.disabled = false;
    send.disabled = false;
    input.focus();

    let busy = false;
    async function submit() {
      const text = input.value.trim();
      if (!text || busy) return;
      busy = true;
      send.disabled = true;
      input.value = '';
      addMsg('user', text);
      const out = addMsg('ai', '…');
      try {
        await bot.reply(text, {
          maxNew: 160,
          onToken: (partial) => { out.textContent = partial || '…'; log.scrollTop = log.scrollHeight; },
        }).then((answer) => { out.textContent = answer || '（応答が空でした）'; });
      } catch (err) {
        out.textContent = 'エラー: ' + err.message;
      }
      busy = false;
      send.disabled = false;
      input.focus();
    }

    $('form').addEventListener('submit', (e) => { e.preventDefault(); submit(); });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); }
    });
    $('reset').addEventListener('click', () => { bot.reset(); log.innerHTML = ''; });
  } catch (err) {
    status.textContent = '読み込みに失敗しました: ' + err.message;
    console.error(err);
  }
})();
