# Xun Li let Claude modify (2026-12-29): new file, a small tool to see the code changes in the browser.
"""Shows the changes of a git project in the browser, old and new code side by side, like GitHub.

    python3 tools/show_changes.py                                  # http://127.0.0.1:8091, this Mac only
    python3 tools/show_changes.py --host 127.0.0.1 <address>       # also on another address of this Mac

It reads git again at every load of the page: reload to see the newest code. It only reads and never changes a file.
"""
import argparse
import difflib
import html
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PROJECT = Path(__file__).resolve().parents[1]
DIFF = ['--no-color', '--no-ext-diff', '-M']


def git(*args):
    command = ['git', '--no-optional-locks', '-c', 'core.quotepath=off', *args]
    return subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, errors='replace').stdout


def changed_files(version, lines_around):
    """[(kind, file name, diff text)], code files first. version: now, branch or a commit."""
    around = f'-U{lines_around}'
    if version == 'now':
        text = git('diff', *DIFF, around, 'HEAD')
    elif version == 'branch':
        text = git('diff', *DIFF, around, git('merge-base', 'main', 'HEAD').strip())
    else:
        text = git('show', '--format=', *DIFF, around, version)
    diffs = ['diff --git ' + part for part in re.split(r'^diff --git ', text, flags=re.M)[1:]]
    if version in ('now', 'branch'):                    # new files that git does not know yet
        new_files = git('ls-files', '--others', '--exclude-standard').splitlines()
        diffs += [git('diff', *DIFF, '--no-index', '/dev/null', name) for name in new_files]
    files = []
    for diff in diffs:
        head = diff.split('\n@@')[0]
        name = re.search(r'^diff --git .* b/(.*)$', head, re.M).group(1)
        kind = 'new' if 'new file mode' in head else 'deleted' if 'deleted file mode' in head else 'changed'
        files.append((kind, name, diff))
    return sorted(files, key=lambda file: (not file[1].endswith('.py'), file[1]))


def mark_words(old, new):
    """An old and a new line as html, with the changed words marked."""
    old_words, new_words = (re.findall(r'\w+|\s+|.', line) for line in (old, new))
    match = difflib.SequenceMatcher(None, old_words, new_words, autojunk=False)
    if match.ratio() < 0.4:                             # two different lines
        return html.escape(old), html.escape(new)
    left, right = '', ''
    for same, i, j, k, m in match.get_opcodes():
        a, b = html.escape(''.join(old_words[i:j])), html.escape(''.join(new_words[k:m]))
        left += a if same == 'equal' or not a else f'<mark>{a}</mark>'
        right += b if same == 'equal' or not b else f'<mark>{b}</mark>'
    return left, right


def blocks(diff):
    """The diff as blocks: ('jump', line, text), ('same', old line, new line, text) or ('edit', removed, added)."""
    out, removed, added, old, new = [], [], [], None, None
    for line in diff.split('\n') + ['end']:
        jump = re.match(r'@@ -(\d+)\S* \+(\d+)\S* @@(.*)', line)
        if old is not None and line[:1] == '-':
            removed.append((old, line[1:])); old += 1
        elif old is not None and line[:1] == '+':
            added.append((new, line[1:])); new += 1
        elif jump or line[:1] == ' ' or line == 'end':
            if removed or added:
                out.append(('edit', removed, added)); removed, added = [], []
            if jump:
                old, new = int(jump[1]), int(jump[2])
                out.append(('jump', new or old, html.escape(jump[3].strip())))
            elif old is not None and line != 'end':
                out.append(('same', old, new, html.escape(line[1:]))); old += 1; new += 1
    return out


def table(diff, side_by_side):
    number_cell = lambda number, color='': f'<td class="n {color}">{number}</td>'
    cell = lambda number, text, color='': number_cell(number, color) + f'<td class="c {color}">{text}</td>'
    rows = []
    for block in blocks(diff):
        if block[0] == 'jump':
            width = 4 if side_by_side else 3
            rows.append(f'<tr class="jump"><td colspan="{width}">line {block[1]} &nbsp; {block[2]}</td></tr>')
        elif block[0] == 'same':
            _, old, new, text = block
            left = cell(old, text) if side_by_side else number_cell(old)
            rows.append(f'<tr>{left}{cell(new, text)}</tr>')
        else:
            removed = [(number, html.escape(text)) for number, text in block[1]]
            added = [(number, html.escape(text)) for number, text in block[2]]
            for i in range(min(len(removed), len(added))):
                left, right = mark_words(block[1][i][1], block[2][i][1])
                removed[i], added[i] = (removed[i][0], left), (added[i][0], right)
            if side_by_side:
                for i in range(max(len(removed), len(added))):
                    left = cell(*removed[i], 'del') if i < len(removed) else cell('', '', 'none')
                    right = cell(*added[i], 'add') if i < len(added) else cell('', '', 'none')
                    rows.append(f'<tr>{left}{right}</tr>')
            else:
                rows += [f'<tr>{number_cell(number, "del")}{cell("", text, "del")}</tr>' for number, text in removed]
                rows += [f'<tr>{number_cell("", "add")}{cell(number, text, "add")}</tr>' for number, text in added]
    name = 'two' if side_by_side else 'one'
    columns = '<col class="w"><col><col class="w"><col>' if side_by_side else '<col class="w"><col class="w"><col>'
    return f'<table class="{name}"><colgroup>{columns}</colgroup>{"".join(rows)}</table>'


STYLE = '''
:root{--bg:#fff;--text:#1f2328;--soft:#59636e;--line:#d1d9e0;--head:#f6f8fa;--jump:#ddf4ff;--link:#0969da;
 --add:#dafbe1;--add2:#aceebb;--plus:#1a7f37;--del:#ffebe9;--del2:#ffcecb;--minus:#d1242f}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--text:#e6edf3;--soft:#9198a1;--line:#3d444d;--head:#151b23;
 --jump:#121d2f;--link:#4493f8;--add:#12261e;--add2:#1f572d;--plus:#3fb950;--del:#25171c;--del2:#792e2e;--minus:#f85149}}
*{box-sizing:border-box} 
 body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 -apple-system,system-ui,sans-serif}
main{max-width:1600px;margin:auto;padding:16px} h1{font-size:20px;margin:0} p{margin:0 0 12px;color:var(--soft)}
a{color:var(--link);text-decoration:none} .bar{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 12px}
select,.bar a{font:inherit;min-height:44px;max-width:100%;padding:9px 14px;border:1px solid var(--line);
 border-radius:6px;color:var(--text);background:var(--head)}
.bar a.on{background:var(--link);border-color:var(--link);color:var(--bg)}
ul{list-style:none;margin:0 0 16px;padding:0;border:1px solid var(--line);border-radius:6px}
li{display:flex;flex-wrap:wrap;gap:10px;padding:8px 12px;border-top:1px solid var(--line)} li:first-child{border:0}
li a,summary{overflow-wrap:anywhere} .plus{color:var(--plus)} .minus{color:var(--minus)} .kind{color:var(--soft)}
details{margin:0 0 16px;border:1px solid var(--line);border-radius:6px;overflow:hidden}
summary{padding:10px 12px;background:var(--head);cursor:pointer;font-weight:600}
summary span{font-weight:400;margin-left:6px}
table{width:100%;border-collapse:collapse;table-layout:fixed;font:12px/1.55 ui-monospace,Menlo,monospace}
col.w{width:46px}
td{vertical-align:top;padding:0 8px} .c{white-space:pre-wrap;overflow-wrap:anywhere}
.n{padding:0 6px;text-align:right;color:var(--soft);user-select:none;-webkit-user-select:none}
.two td:nth-child(3){border-left:1px solid var(--line)} .none{background:var(--head)}
.add{background:var(--add)} .del{background:var(--del)} mark{color:inherit;border-radius:2px}
.add mark{background:var(--add2)} .del mark{background:var(--del2)}
.jump td{padding:4px 10px;background:var(--jump);color:var(--soft)}
'''

SCRIPT = '''
document.querySelector('select').onchange = event => {
  const address = new URL(location); address.hash = ''
  address.searchParams.set('v', event.target.value); location = address }
onhashchange = () => {
  const file = document.getElementById(location.hash.slice(1)); if (file) { file.open = true; file.scrollIntoView() } }
'''


def page(query):
    log = git('log', '-20', '--no-merges', '--format=%h%x09%ad  %s', '--date=format:%d %b %H:%M')
    versions = {'now': 'Not committed yet', 'branch': 'All changes since main',
                **dict(line.split('\t', 1) for line in log.splitlines())}
    version, side_by_side, whole_file = query.get('v', ['now'])[0], query.get('side') != ['0'], query.get('all') == ['1']
    if version not in versions:                         # only the versions of this list
        version = 'now'

    def link(text, on, side=side_by_side, whole=whole_file):
        address = f'?v={version}&amp;side={int(side)}&amp;all={int(whole)}'
        return f'<a class="{"on" if on else ""}" href="{address}">{text}</a>'
    menu = ''.join(f'<option value="{v}"{" selected" if v == version else ""}>{html.escape(name)}</option>'
                   for v, name in versions.items())
    files = changed_files(version, 100000 if whole_file else 4)
    listed, shown = '', ''
    for i, (kind, name, diff) in enumerate(files):
        edits = [block for block in blocks(diff) if block[0] == 'edit']
        minus, plus = sum(len(b[1]) for b in edits), sum(len(b[2]) for b in edits)
        count = (f'<span class="kind">{kind}</span> <span class="plus">+{plus}</span> '
                 f'<span class="minus">&minus;{minus}</span>')
        listed += f'<li><a href="#file{i}">{html.escape(name)}</a> {count}</li>'
        code = table(diff, side_by_side and kind == 'changed') if edits else '<p>&nbsp; No text to show.</p>'
        is_open = ' open' if name.endswith('.py') or len(files) < 4 else ''
        shown += f'<details id="file{i}"{is_open}><summary>{html.escape(name)} {count}</summary>{code}</details>'
    return f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Code changes</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{STYLE}</style></head><body><main>
<h1>Code changes</h1><p>{html.escape(PROJECT.name)}, branch {html.escape(git('branch', '--show-current').strip())}.
{len(files)} files. Reload the page to see the newest code.</p>
<div class="bar"><select aria-label="Which changes">{menu}</select>
{link('Side by side', side_by_side, side=True)}{link('One column', not side_by_side, side=False)}
{link('Whole file', whole_file, whole=not whole_file)}</div>
<ul>{listed or '<li>No changes.</li>'}</ul>{shown}
<script>{SCRIPT}</script>
</main></body></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path != '/':
            return self.send_error(404)
        body = page(parse_qs(url.query)).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Shows the code changes of this project in the browser.')
    parser.add_argument('--host', nargs='+', default=['127.0.0.1'], help='the addresses of this Mac to use')
    parser.add_argument('--port', type=int, default=8091)
    args = parser.parse_args()
    servers = [ThreadingHTTPServer((host, args.port), Handler) for host in args.host]
    print('\n'.join(f'http://{host}:{args.port}' for host in args.host), flush=True)
    try:
        for server in servers[1:]:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
