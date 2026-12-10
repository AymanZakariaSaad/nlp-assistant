const form   = document.getElementById('form');
const input  = document.getElementById('q');
const sendBtn= document.getElementById('send');
const thread = document.getElementById('thread');
const empty  = document.getElementById('empty');

const tplUser = document.getElementById('tpl-user');
const tplBot  = document.getElementById('tpl-bot');

let busy = false;

/* ---------- textarea auto-grow ---------- */
function grow(){
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 160) + 'px';
}
input.addEventListener('input', grow);
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey){ e.preventDefault(); form.requestSubmit(); }
});

/* ---------- suggestion chips ---------- */
document.querySelectorAll('.chip').forEach(c => {
  c.addEventListener('click', () => { input.value = c.dataset.q; grow(); form.requestSubmit(); });
});

/* ---------- helpers ---------- */
function scrollDown(smooth=true){
  window.scrollTo({ top: document.body.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });
}

function addUser(text){
  const node = tplUser.content.firstElementChild.cloneNode(true);
  node.querySelector('.bubble').textContent = text;
  thread.appendChild(node);
  empty.style.display = 'none';
  scrollDown();
  return node;
}

function addBot(){
  const node = tplBot.content.firstElementChild.cloneNode(true);
  const bubble = node.querySelector('.bubble');
  const textEl = bubble.querySelector('.text');
  const caret  = bubble.querySelector('.caret');
  textEl.innerHTML = '<span class="thinking"><i></i><i></i><i></i></span>';
  caret.classList.add('off');
  thread.appendChild(node);
  scrollDown();
  return { node, bubble, textEl, caret };
}

/* typewriter: reveals the answer progressively, like a streaming reply */
function typeOut(el, text, done){
  el.textContent = '';
  let i = 0;
  const step = Math.max(1, Math.round(text.length / 260)); // ~2.6s regardless of length
  const timer = setInterval(() => {
    i = Math.min(text.length, i + step);
    el.textContent = text.slice(0, i);
    if (i % (step * 3) === 0) scrollDown(false);
    if (i >= text.length){
      clearInterval(timer);
      el.textContent = text;
      done && done();
    }
  }, 14);
}

function renderSources(container, sources){
  if (!sources || !sources.length) return;
  container.innerHTML = '';
  const seen = new Set();
  sources.forEach(s => {
    const key = (s.label || '') + '|' + (s.url || '');
    if (seen.has(key)) return;
    seen.add(key);

    const a = document.createElement('a');
    a.className = 'source';
    a.href = s.url || '#';
    a.target = '_blank';
    a.rel = 'noopener';

    const b = document.createElement('b');
    b.textContent = s.label || (s.kind === 'news' ? 'خبر' : 'مصدر');
    a.appendChild(b);

    if (s.date){
      const dot = document.createElement('span'); dot.className = 'dot'; a.appendChild(dot);
      const d = document.createElement('span'); d.textContent = s.date; a.appendChild(d);
    }
    container.appendChild(a);
  });
  scrollDown(false);
}

/* ---------- send ---------- */
form.addEventListener('submit', async e => {
  e.preventDefault();
  const question = input.value.trim();
  if (!question || busy) return;

  busy = true;
  sendBtn.disabled = true;
  input.value = '';
  grow();

  addUser(question);
  const bot = addBot();

  try {
    const res = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question })
    });
    const data = await res.json();

    if (!res.ok || data.error){
      bot.textEl.textContent = data.error || 'حصلت مشكلة، جرب تاني.';
      bot.caret.classList.add('off');
      return;
    }

    bot.caret.classList.remove('off');
    typeOut(bot.textEl, data.answer || 'مفيش رد.', () => {
      bot.caret.classList.add('off');
      renderSources(bot.node.querySelector('.sources'), data.sources);
      scrollDown();
    });
  } catch (err) {
    bot.textEl.textContent = 'مش قادر أوصل للسيرفر. اتأكد إن البرنامج شغال وجرب تاني.';
    bot.caret.classList.add('off');
  } finally {
    busy = false;
    sendBtn.disabled = false;
    input.focus();
  }
});

/* keep the caret breathing only on the newest answer */
input.focus();
