// Render Markdown safely using DOM nodes only (no HTML injection).
function renderMarkdown(container, text) {
  const source = typeof text === 'string' ? text : '';
  const lines = source.replace(/\r\n?/g, '\n').split('\n');
  const fragment = document.createDocumentFragment();
  const fence = /^ {0,3}(\x60{3,}|~{3,})(.*)$/;
  const heading = /^ {0,3}(#{1,6})[ \t]+(.+)$/;
  const bullet = /^ {0,3}([-+*]|\d+[.)])[ \t]+(.+)$/;
  const quote = /^ {0,3}>[ \t]?(.*)$/;
  const divider = /^ {0,3}(?:-{3,}|\*{3,}|_{3,})[ \t]*$/;
  const tableRow = /^ {0,3}\|(.+)\|[ \t]*$/;
  const tableSep = /^ {0,3}\|[ \t:|\-]+\|[ \t]*$/;

  function appendTextWithCitations(parent, str) {
    if (!str) return;
    const citeRe = /\[S(\d+(?:\s*,\s*S?\d+)*)\]/g;
    let last = 0;
    for (const m of str.matchAll(citeRe)) {
      if (m.index > last) parent.append(str.slice(last, m.index));
      const badge = document.createElement('span');
      badge.className = 'cite';
      badge.textContent = m[0];
      parent.append(badge);
      last = m.index + m[0].length;
    }
    if (last < str.length) parent.append(str.slice(last));
  }

  function inline(parent, value) {
    const tokens = /\x60([^\x60\n]+)\x60|\*\*([^\n]+?)\*\*|__([^\n]+?)__|\*([^*\n]+)\*|\[([^\]\n]+)\]\(([^)\n]+)\)/g;
    let cursor = 0;
    for (const match of value.matchAll(tokens)) {
      appendTextWithCitations(parent, value.slice(cursor, match.index));
      const [token, code, bold, underscore, italic, link, address] = match;
      if (link) {
        appendTextWithCitations(parent, link + ' (' + address + ')');
      } else {
        const span = document.createElement(code ? 'code' : italic ? 'em' : 'strong');
        const content = code ?? bold ?? underscore ?? italic;
        if (code) span.textContent = content;
        else appendTextWithCitations(span, content);
        parent.append(span);
      }
      cursor = match.index + token.length;
    }
    appendTextWithCitations(parent, value.slice(cursor));
    return parent;
  }

  function splitCells(rowLine) {
    const raw = rowLine.trim().replace(/^\|/, '').replace(/\|$/, '');
    return raw.split('|').map(cell => cell.trim());
  }

  for (let i = 0; i < lines.length;) {
    const line = lines[i++];
    if (!line.trim()) continue;

    const fenceMatch = line.match(fence);
    if (fenceMatch) {
      const delimiter = fenceMatch[1];
      const lang = (fenceMatch[2] || '').trim();
      const closing = new RegExp('^ {0,3}' + delimiter[0] + '{' + delimiter.length + ',}[ \\t]*$');
      const body = [];
      while (i < lines.length && !closing.test(lines[i])) body.push(lines[i++]);
      if (i < lines.length) i++;

      const codeText = body.join('\n');
      const wrapper = document.createElement('div');
      wrapper.className = 'code-block';

      const header = document.createElement('div');
      header.className = 'code-header';
      const langLabel = document.createElement('span');
      langLabel.className = 'code-lang';
      langLabel.textContent = lang || 'code';
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'code-copy';
      copyBtn.textContent = 'Копировать';
      copyBtn.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(codeText);
          copyBtn.textContent = 'Скопировано';
          window.setTimeout(() => { copyBtn.textContent = 'Копировать'; }, 1600);
        } catch {
          copyBtn.textContent = 'Ошибка';
        }
      });
      header.append(langLabel, copyBtn);

      const pre = document.createElement('pre');
      const code = document.createElement('code');
      code.textContent = codeText;
      pre.append(code);
      wrapper.append(header, pre);
      fragment.append(wrapper);
    } else if (divider.test(line)) {
      fragment.append(document.createElement('hr'));
    } else if (tableRow.test(line) && i < lines.length && tableSep.test(lines[i])) {
      const headers = splitCells(line);
      i++; // skip separator row
      const wrap = document.createElement('div');
      wrap.className = 'table-wrap';
      const table = document.createElement('table');
      const thead = document.createElement('thead');
      const trHead = document.createElement('tr');
      for (const h of headers) {
        const th = document.createElement('th');
        inline(th, h);
        trHead.append(th);
      }
      thead.append(trHead);
      table.append(thead);

      const tbody = document.createElement('tbody');
      while (i < lines.length && tableRow.test(lines[i])) {
        const rowCells = splitCells(lines[i++]);
        const tr = document.createElement('tr');
        for (let c = 0; c < headers.length; c++) {
          const td = document.createElement('td');
          inline(td, rowCells[c] ?? '');
          tr.append(td);
        }
        tbody.append(tr);
      }
      table.append(tbody);
      wrap.append(table);
      fragment.append(wrap);
    } else if (heading.test(line)) {
      const [, level, title] = line.match(heading);
      fragment.append(inline(document.createElement('h' + Math.min(level.length + 2, 6)), title));
    } else if (bullet.test(line)) {
      const first = line.match(bullet);
      const ordered = /^\d/.test(first[1]);
      const list = document.createElement(ordered ? 'ol' : 'ul');
      if (ordered) list.start = parseInt(first[1], 10);
      let item = first;
      while (item) {
        list.append(inline(document.createElement('li'), item[2]));
        const next = lines[i]?.match(bullet);
        item = next && /^\d/.test(next[1]) === ordered ? next : null;
        if (item) i++;
      }
      fragment.append(list);
    } else if (quote.test(line)) {
      const excerpts = [line.match(quote)[1]];
      while (lines[i] && quote.test(lines[i])) excerpts.push(lines[i++].match(quote)[1]);
      fragment.append(inline(document.createElement('blockquote'), excerpts.join('\n')));
    } else {
      const paragraph = [line];
      while (
        i < lines.length &&
        lines[i].trim() &&
        ![fence, heading, bullet, quote, divider].some(p => p.test(lines[i])) &&
        !(tableRow.test(lines[i]) && i + 1 < lines.length && tableSep.test(lines[i + 1]))
      ) {
        paragraph.push(lines[i++]);
      }
      fragment.append(inline(document.createElement('p'), paragraph.join('\n')));
    }
  }
  container.replaceChildren(fragment);
  return container;
}
