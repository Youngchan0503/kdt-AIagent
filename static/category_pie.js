/**
 * category_pie.js — 업종별 지출 패널 (도넛 그래프 + 결제/금액/할인 요약 + 결제 목록)
 *
 * 단독 파일: 필요한 CSS를 스스로 넣고, 데이터는 window.MockAPI로 가져옵니다.
 *   - getDashboardStatus()        → 보유 카드 목록(카드 색상)
 *   - getCardTransactions(cardId) → 카드별 결제 내역 (전부 합쳐서 사용)
 * mock_api.js가 실제 백엔드(/api/...)를 쓰든 목업을 쓰든 그대로 동작합니다.
 *
 * 사용법: window.renderCategoryPie()           // #catPie에 그리기 (다시 부르면 최신 데이터로 갱신)
 *        window.renderCategoryPie(null, '#다른아이디')
 */
(() => {
  'use strict';

  // 상위 5개 업종 색 + 나머지(회색)
  const COLORS = ['#5468F2', '#3FB8F0', '#2FCB9B', '#FDB64B', '#FF7B8B'];
  const REST_COLOR = '#DDE1E8';
  const DEMO = { y: 2026, m: 12, d: 18 }; // 시연 기준일 (백엔드 config의 DEMO_MONTH/DEMO_DAY)

  const num = (n) => Math.round(n).toLocaleString('ko-KR');
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const pad = (n) => String(n).padStart(2, '0');
  const ymd = (dt) => `${dt.getFullYear()}-${pad(dt.getMonth() + 1)}-${pad(dt.getDate())}`;

  const CSS = `
  .cp-wrap { margin: 8px 0 28px; }
  .cp-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
  .cp-title { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
  .cp-title h3 { margin: 0; font-size: 18px; font-weight: 700; color: #191F28; }
  .cp-title p { margin: 0; font-size: 14px; color: #6B7684; }
  .cp-ctrl { display: flex; gap: 12px; align-items: center; }
  .cp-month, .cp-seg { display: flex; align-items: center; background: #fff; border: 1px solid #E5E8EB; border-radius: 999px; padding: 4px; }
  .cp-month button { border: 0; background: transparent; width: 32px; height: 32px; border-radius: 50%; cursor: pointer; color: #3182F6; font-size: 18px; line-height: 1; }
  .cp-month button:disabled { color: #C9CED6; cursor: default; }
  .cp-month b { min-width: 64px; text-align: center; font-size: 16px; color: #191F28; }
  .cp-seg button { border: 0; background: transparent; padding: 7px 16px; border-radius: 999px; cursor: pointer; font-size: 15px; font-weight: 600; color: #6B7684; }
  .cp-seg button.on { background: #3D5AFE; color: #fff; box-shadow: 0 2px 8px rgba(61,90,254,.3); }
  .cp-body { display: grid; grid-template-columns: 420px 1fr; background: #fff; border: 1px solid #E5E8EB; border-radius: 20px; padding: 24px; min-height: 420px; }
  .cp-left { display: grid; place-items: center; border-right: 1px solid #EEF0F3; padding-right: 24px; }
  .cp-donut { position: relative; width: 340px; height: 340px; }
  .cp-donut::before { content: ''; position: absolute; inset: 18px; border-radius: 50%; box-shadow: 0 10px 40px rgba(25,31,40,.08); }
  .cp-donut svg { position: relative; transform: rotate(-90deg); display: block; }
  .cp-donut path { cursor: pointer; transition: opacity .15s; }
  .cp-donut.hovering path:not(.hl) { opacity: .35; }
  .cp-center { position: absolute; inset: 0; display: grid; place-content: center; text-align: center; pointer-events: none; }
  .cp-center small { font-size: 16px; color: #4E5968; }
  .cp-center b { font-size: 30px; font-weight: 800; color: #191F28; margin: 6px 0 4px; letter-spacing: -0.5px; }
  .cp-center span { font-size: 16px; color: #4E5968; }
  .cp-right { padding-left: 32px; display: flex; flex-direction: column; min-width: 0; }
  .cp-stats { display: grid; grid-template-columns: 1fr 2fr 1.5fr; gap: 10px; margin-bottom: 18px; }
  .cp-stat { background: #F4F6F9; border-radius: 12px; padding: 12px 18px; }
  .cp-stat p { margin: 0 0 4px; font-size: 15px; color: #4E5968; }
  .cp-stat b { font-size: 26px; font-weight: 800; color: #191F28; }
  .cp-stat small { font-size: 15px; color: #6B7684; margin-left: 2px; }
  .cp-stat.green b { color: #0F9D6B; }
  .cp-list { list-style: none; margin: 0; padding: 0; border-top: 1px solid #EEF0F3; overflow-y: auto; max-height: 450px; flex: 1; }
  .cp-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 16px 4px; border-bottom: 1px solid #EEF0F3; }
  .cp-row .l { display: flex; align-items: center; gap: 8px; min-width: 0; flex-wrap: wrap; }
  .cp-row .m { font-size: 19px; font-weight: 700; color: #191F28; }
  .cp-row .c { font-size: 15px; color: #6B7684; margin-right: 8px; }
  .cp-row .sq { width: 12px; height: 12px; border-radius: 3px; flex: none; }
  .cp-row .d { font-size: 17px; color: #4E5968; }
  .cp-row .r { text-align: right; flex: none; }
  .cp-row .r b { display: block; font-size: 19px; font-weight: 700; color: #191F28; }
  .cp-row .r .disc { font-size: 17px; font-weight: 700; color: #0F9D6B; }
  .cp-row .r .none { font-size: 16px; color: #6B7684; }
  .cp-empty { color: #8B95A1; text-align: center; padding: 60px 0; }
  @media (max-width: 1100px) {
    .cp-body { grid-template-columns: 1fr; }
    .cp-left { border-right: 0; border-bottom: 1px solid #EEF0F3; padding: 0 0 24px; }
    .cp-right { padding: 24px 0 0; }
  }
  @media (max-width: 520px) {
    .cp-donut { width: 260px; height: 260px; }
    .cp-donut svg { width: 260px; height: 260px; }
    .cp-stats { grid-template-columns: 1fr; }
  }`;

  const st = { y: DEMO.y, m: DEMO.m, period: 'month', tx: [], colors: {}, target: '#catPie', loading: null };

  function injectCss() {
    if (document.getElementById('cp-css')) return;
    const s = document.createElement('style');
    s.id = 'cp-css';
    s.textContent = CSS;
    document.head.appendChild(s);
  }

  async function load() {
    const API = window.MockAPI;
    if (!API) throw new Error('window.MockAPI가 없습니다. mock_api.js 다음에 category_pie.js를 불러와 주세요.');
    const dash = await API.getDashboardStatus();
    const colors = {};
    dash.cards.forEach((c) => { colors[c.id] = c.color; colors[c.name] = c.color; });
    const lists = await Promise.all(dash.cards.map((c) => API.getCardTransactions(c.id).catch(() => ({ transactions: [] }))));
    const seen = new Set();
    const tx = [];
    lists.forEach((r) => (r.transactions || []).forEach((t) => { if (!seen.has(t.id)) { seen.add(t.id); tx.push(t); } }));
    tx.sort((a, b) => String(b.timestamp).localeCompare(String(a.timestamp)));
    st.tx = tx;
    st.colors = colors;
  }

  // 선택한 기간의 [시작일, 종료일] (YYYY-MM-DD, 양끝 포함)
  function range() {
    const { y, m, period } = st;
    const isDemoMonth = y === DEMO.y && m === DEMO.m;
    if (period === 'week') {
      const end = isDemoMonth ? new Date(y, m - 1, DEMO.d) : new Date(y, m, 0);
      const start = new Date(end); start.setDate(end.getDate() - 6);
      return { from: ymd(start), to: ymd(end), label: `${start.getMonth() + 1}/${start.getDate()} ~ ${end.getMonth() + 1}/${end.getDate()} 결제 금액 기준`, center: '최근 7일 총 지출' };
    }
    if (period === 'quarter') {
      const q = Math.ceil(m / 3);
      const sm = (q - 1) * 3 + 1;
      return { from: `${y}-${pad(sm)}-01`, to: ymd(new Date(y, sm + 2, 0)), label: `${y}년 ${q}분기(${sm}~${sm + 2}월) 결제 금액 기준`, center: `${q}분기 총 지출` };
    }
    return { from: `${y}-${pad(m)}-01`, to: ymd(new Date(y, m, 0)), label: `${m}월 한 달 결제 금액 기준`, center: isDemoMonth ? '이번 달 총 지출' : `${m}월 총 지출` };
  }

  function arcPath(cx, cy, r, a0, a1) {
    const p = (a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
    const [x0, y0] = p(a0);
    const [x1, y1] = p(a1);
    return `M ${x0} ${y0} A ${r} ${r} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${x1} ${y1}`;
  }

  function draw() {
    const el = typeof st.target === 'string' ? document.querySelector(st.target) : st.target;
    if (!el) return;
    const rg = range();
    const list = st.tx.filter((t) => { const d = String(t.timestamp).slice(0, 10); return d >= rg.from && d <= rg.to; });

    // 업종별 합계 → 상위 5개 + 나머지
    const sums = {};
    list.forEach((t) => { const k = t.category || '기타'; sums[k] = (sums[k] || 0) + (Number(t.amount) || 0); });
    const cats = Object.entries(sums).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
    const total = cats.reduce((s, [, v]) => s + v, 0);
    const discount = list.reduce((s, t) => s + (Number(t.discount) || 0), 0);
    const slices = cats.slice(0, 5).map(([k, v], i) => ({ k, v, color: COLORS[i] }));
    const restV = cats.slice(5).reduce((s, [, v]) => s + v, 0);
    if (restV > 0) slices.push({ k: `나머지 ${cats.length - 5}개 업종`, v: restV, color: REST_COLOR });

    // 도넛 (조각 사이 간격 포함)
    const SIZE = 340, W = 56, R = 155 - W / 2, C = SIZE / 2, GAP = slices.length > 1 ? 0.02 : 0;
    let a = 0;
    const paths = slices.map((s, i) => {
      const sweep = (s.v / total) * Math.PI * 2;
      const a0 = a + GAP / 2;
      const a1 = Math.max(a0 + 0.001, a + sweep - GAP / 2);
      a += sweep;
      const d = slices.length === 1
        ? `M ${C + R} ${C} A ${R} ${R} 0 1 1 ${C - R} ${C} A ${R} ${R} 0 1 1 ${C + R} ${C}`
        : arcPath(C, C, R, a0, a1);
      return `<path data-i="${i}" d="${d}" fill="none" stroke="${s.color}" stroke-width="${W}"><title>${esc(s.k)} ${num(s.v)}원 (${((s.v / total) * 100).toFixed(1)}%)</title></path>`;
    }).join('');

    el.innerHTML = `
      <div class="cp-wrap">
        <div class="cp-head">
          <div class="cp-title"><h3>업종별 지출</h3><p>${esc(rg.label)}, 금액이 큰 업종 5개와 나머지</p></div>
          <div class="cp-ctrl">
            <div class="cp-month">
              <button type="button" data-act="prev" aria-label="이전 달">‹</button>
              <b>${st.y !== DEMO.y ? `${st.y}년 ` : ''}${st.m}월</b>
              <button type="button" data-act="next" aria-label="다음 달">›</button>
            </div>
            <div class="cp-seg">
              <button type="button" data-p="week" class="${st.period === 'week' ? 'on' : ''}">7일</button>
              <button type="button" data-p="month" class="${st.period === 'month' ? 'on' : ''}">월간</button>
              <button type="button" data-p="quarter" class="${st.period === 'quarter' ? 'on' : ''}">분기</button>
            </div>
          </div>
        </div>
        <div class="cp-body">
          <div class="cp-left">
            ${total ? `
            <div class="cp-donut">
              <svg viewBox="0 0 ${SIZE} ${SIZE}" width="${SIZE}" height="${SIZE}">${paths}</svg>
              <div class="cp-center" data-default><small>${esc(rg.center)}</small><b>${num(total)}원</b><span>${cats.length}개 업종</span></div>
            </div>` : '<p class="cp-empty">이 기간의 결제 내역이 없습니다.</p>'}
          </div>
          <div class="cp-right">
            <div class="cp-stats">
              <div class="cp-stat"><p>결제</p><b>${num(list.length)}</b><small>건</small></div>
              <div class="cp-stat"><p>금액</p><b>${num(total)}</b><small>원</small></div>
              <div class="cp-stat green"><p>할인</p><b>${num(discount)}</b><small>원</small></div>
            </div>
            <ul class="cp-list">
              ${list.length ? list.map((t) => {
                const dt = String(t.timestamp).slice(5, 10).split('-').map(Number);
                const color = st.colors[t.card_id] || st.colors[t.card_name] || '#64748B';
                return `<li class="cp-row">
                  <div class="l"><span class="m">${esc(t.merchant)}</span><span class="c">${esc(t.category)}</span>
                    <span class="sq" style="background:${color}"></span><span class="d">${dt[0]}/${dt[1]} ${esc(t.card_name)}</span></div>
                  <div class="r"><b>${num(t.amount)}원</b>${t.discount > 0 ? `<span class="disc">-${num(t.discount)}원</span>` : '<span class="none">할인 없음</span>'}</div>
                </li>`;
              }).join('') : '<li class="cp-empty">결제 내역이 없습니다.</li>'}
            </ul>
          </div>
        </div>
      </div>`;

    // 이벤트: 월 이동 / 기간 선택 / 도넛 hover 시 가운데에 업종 표시
    el.querySelectorAll('[data-act]').forEach((b) => b.addEventListener('click', () => {
      const d = new Date(st.y, st.m - 1 + (b.dataset.act === 'next' ? 1 : -1), 1);
      st.y = d.getFullYear(); st.m = d.getMonth() + 1;
      draw();
    }));
    el.querySelectorAll('[data-p]').forEach((b) => b.addEventListener('click', () => { st.period = b.dataset.p; draw(); }));
    const donut = el.querySelector('.cp-donut');
    if (donut) {
      const center = donut.querySelector('.cp-center');
      const def = center.innerHTML;
      donut.querySelectorAll('path').forEach((p) => {
        p.addEventListener('mouseenter', () => {
          const s = slices[+p.dataset.i];
          donut.classList.add('hovering'); p.classList.add('hl');
          center.innerHTML = `<small>${esc(s.k)}</small><b>${num(s.v)}원</b><span>${((s.v / total) * 100).toFixed(1)}%</span>`;
        });
        p.addEventListener('mouseleave', () => { donut.classList.remove('hovering'); p.classList.remove('hl'); center.innerHTML = def; });
      });
    }
  }

  // 외부에서 부르는 함수: 데이터를 새로 받아 다시 그림 (연달아 불려도 한 번만 요청)
  async function renderCategoryPie(_list, target) {
    if (target) st.target = target;
    injectCss();
    if (st.loading) return st.loading;
    st.loading = (async () => {
      try {
        await load();
        draw();
      } catch (e) {
        const el = document.querySelector(st.target);
        if (el) el.innerHTML = `<p class="cp-empty">업종별 지출을 불러오지 못했어요. (${esc(e.message)})</p>`;
      } finally {
        st.loading = null;
      }
    })();
    return st.loading;
  }

  window.renderCategoryPie = renderCategoryPie;
})();
