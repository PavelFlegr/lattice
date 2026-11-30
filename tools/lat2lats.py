#!/usr/bin/env python3
"""Converts a program in the old C-like .lat syntax to .lats S-expressions.

Usage: tools/lat2lats.py in.lat > out.lats

The conversion is statement for statement: `while`, `break`, `continue`, `x = e`
(-> `(set x e)`), `load*`/`store*` and every other call keep their shape, so a
converted test exercises the same code paths. Comments are carried over.
Exit status: 0 ok, 2 unsupported input (message on stderr), 3 converted with
warnings that need a manual look (e.g. a dropped `let x: f64` annotation).
"""
import re
import sys

TOK = re.compile(r'''
 (?P<ws>[ \t\r]+) | (?P<nl>\n) |
 (?P<comment>(\#|//)[^\n]*) |
 (?P<str>"(\\.|[^"\\])*") |
 (?P<chr>'(\\x[0-9A-Fa-f]{2}|\\[0-7]{1,3}|\\.|[^'\\])') |
 (?P<num>0[xX][0-9A-Fa-f_]+|0[bB][01_]+|[0-9][0-9_]*(\.[0-9]+)?([eE][-+]?[0-9]+)?[a-zA-Z0-9_]*) |
 (?P<id>@?[A-Za-z_][A-Za-z0-9_]*) |
 (?P<op>>>>|->|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^~!=(){}\[\],:.;<>@])
''', re.X)

warnings = []


class Tok:
    def __init__(self, kind, text, line):
        self.kind, self.text, self.line = kind, text, line

    def __repr__(self):
        return f'{self.kind}:{self.text}@{self.line}'


def lex(src):
    toks, comments, line, pos = [], [], 1, 0
    while pos < len(src):
        m = TOK.match(src, pos)
        if not m:
            raise SyntaxError(f'line {line}: cannot lex {src[pos:pos+20]!r}')
        k = m.lastgroup
        t = m.group(k)
        if k == 'nl':
            line += 1
        elif k == 'comment':
            comments.append((line, t[2:] if t.startswith('//') else t[1:]))
        elif k != 'ws':
            toks.append(Tok(k, t, line))
            line += t.count('\n')
        pos = m.end()
    toks.append(Tok('eof', '', line))
    return toks, comments


BIN_PREC = [
    ['||'], ['&&'], ['==', '!=', '<', '<=', '>', '>='], ['|'], ['^'], ['&'],
    ['<<', '>>', '>>>'], ['+', '-'], ['*', '/', '%'],
]


class P:
    def __init__(self, toks):
        self.t = toks
        self.i = 0

    @property
    def cur(self):
        return self.t[self.i]

    def peek(self, k=1):
        return self.t[min(self.i + k, len(self.t) - 1)]

    def adv(self):
        t = self.t[self.i]
        self.i += 1
        return t

    def at(self, text):
        return self.cur.text == text and self.cur.kind in ('op', 'id')

    def accept(self, text):
        if self.at(text):
            return self.adv()
        return None

    def expect(self, text):
        if not self.at(text):
            raise SyntaxError(f'line {self.cur.line}: expected {text!r}, got {self.cur.text!r}')
        return self.adv()

    # ---- expressions ----
    def expr(self, lvl=0):
        if lvl == len(BIN_PREC):
            return self.unary()
        lhs = self.expr(lvl + 1)
        while self.cur.kind == 'op' and self.cur.text in BIN_PREC[lvl]:
            op = self.adv().text
            rhs = self.expr(lvl + 1)
            # flatten left-assoc chains of the same non-comparison op
            if isinstance(lhs, list) and lhs[0] == op and len(lhs) >= 3 and op not in BIN_PREC[2]:
                lhs = lhs + [rhs]
            else:
                lhs = [op, lhs, rhs]
        return lhs

    def unary(self):
        if self.cur.kind == 'op' and self.cur.text in ('-', '!', '~', '&'):
            op = self.adv().text
            e = self.unary()
            if op == '-' and isinstance(e, str) and re.match(r'[0-9]', e):
                return '-' + e
            return ['addr' if op == '&' else op, e]
        return self.postfix(self.primary())

    def primary(self):
        t = self.cur
        if t.kind == 'chr' and len(t.text) > 4:   # '\x41' / '\101': .lats takes one char after '\'
            self.adv()
            b = t.text[2:-1]
            return str(int(b[1:], 16) if b[0] == 'x' else int(b, 8))
        if t.kind in ('num', 'str', 'chr'):
            self.adv()
            return t.text
        if self.accept('('):
            e = self.expr()
            self.expect(')')
            return e
        if t.kind == 'id':
            self.adv()
            if self.at('('):
                self.adv()
                args = []
                while not self.at(')'):
                    args.append(self.expr())
                    if not self.accept(','):
                        break
                self.expect(')')
                if False:
                    warnings.append(f'line {t.line}: {t.text}')
                return [t.text] + args
            return t.text
        raise SyntaxError(f'line {t.line}: unexpected {t.text!r} in expression')

    def postfix(self, e):
        while True:
            if self.accept('['):
                i = self.expr()
                if self.accept(','):  # stencil t.f[dx, dy]
                    j = self.expr()
                    self.expect(']')
                    assert e[0] == 'field'
                    e = e + [i, j]
                    continue
                self.expect(']')
                e = ['idx', e, i]
            elif self.accept('->'):
                e = ['arrow', e, self.adv().text]
            elif self.accept('.'):
                f = self.adv().text
                if isinstance(e, str) and e in self.tables:
                    e = ['field', e, f]
                else:
                    e = ['dot', e, f]
            else:
                return e

    tables = set()

    # ---- statements (AST: tuples, see translate()) ----
    def block(self):
        self.expect('{')
        out = []
        while not self.at('}'):
            if self.cur.kind == 'eof':
                raise SyntaxError('unterminated block')
            if self.accept(';'):
                continue
            out.append(self.stmt())
        self.expect('}')
        return out

    def body_or_stmt(self):
        if self.at('{'):
            return self.block()
        return [self.stmt()]

    def stmt(self):
        t = self.cur
        L = t.line
        if self.accept('let'):
            name = self.adv().text
            if self.accept(':'):
                if self.accept('['):
                    n = self.adv().text
                    self.expect(']')
                    ty = self.adv().text
                    return ('let', L, name, ('array', n, ty))
                ty = self.adv().text
                has_init = bool(self.accept('='))
                if ty in self.structs or ty[:1].isupper():
                    return ('let', L, name, ('struct', ty, self.expr() if has_init else None))
                if ty not in ('i64', 'u64', 'ptr'):
                    warnings.append(f'line {L}: let {name}: {ty} annotation dropped')
                return ('let', L, name, self.expr())
            self.expect('=')
            return ('let', L, name, self.expr())
        if self.accept('return'):
            if self.at('}') or self.cur.line != L:
                return ('return', L, None)
            return ('return', L, self.expr())
        if self.accept('if'):
            c = self.expr()
            th = self.block()
            el = None
            if self.accept('else'):
                el = self.block() if self.at('{') else [self.stmt()]
            return ('if', L, c, th, el)
        if self.accept('while'):
            c = self.expr()
            return ('while', L, c, self.block())
        if self.accept('break'):
            return ('break', L)
        if self.accept('continue'):
            return ('continue', L)
        if self.accept('switch'):
            d = self.expr()
            self.expect('{')
            arms = []
            while not self.at('}'):
                if self.accept('case'):
                    v = self.expr()
                    self.expect(':')
                    arms.append(('case', v, self.body_or_stmt()))
                elif self.accept('default'):
                    self.expect(':')
                    arms.append(('default', None, self.body_or_stmt()))
                else:
                    raise SyntaxError(f'line {self.cur.line}: bad switch arm')
            self.expect('}')
            return ('switch', L, d, arms)
        for kw in ('where', 'discard', 'require'):
            if self.accept(kw):
                return ('raw', L, [kw, self.expr()])
        if self.accept('emit'):
            n = self.adv().text
            self.expect('=')
            return ('raw', L, ['emit', n, self.expr()])
        e = self.expr()
        if self.accept('='):
            return ('assign', L, e, self.expr())
        return ('expr', L, e)

    structs = set()


NON_VAR_HEADS = {'field', 'sizeof', 'offsetof', 'fn_addr'}


class Body:
    """Emits one parsed function body as .lats, statement for statement."""

    def __init__(self, out):
        self.o = out

    def comments(self, line, ind):
        res = []
        c = self.o
        while c.ci < len(c.comments) and c.comments[c.ci][0] <= line:
            res.append(ind + ';' + c.comments[c.ci][1])
            c.ci += 1
        return res

    def expr(self, e):
        if isinstance(e, str):
            return e
        if e[0] in NON_VAR_HEADS:
            return '(' + ' '.join(e) + ')'
        if e[0] in ('arrow', 'dot'):
            return f'({e[0]} {self.expr(e[1])} {e[2]})'
        return '(' + ' '.join([e[0]] + [self.expr(x) for x in e[1:]]) + ')'

    def block(self, stmts, ind):
        out = []
        for s in stmts:
            out += self.comments(s[1], ind)
            out += self.stmt(s, ind)
        return out

    def branch(self, stmts, ind):
        """An if/else branch: one statement as is, several in a (do ...)."""
        body = self.block(stmts, ind + '    ')
        code = [b for b in body if not b.lstrip().startswith(';')]
        if len(code) == 1 and len(body) == 1:
            return body
        if not code:
            return body + [ind + '    (do)']
        return [ind + '  (do'] + body[:-1] + [body[-1] + ')']

    def stmt(self, s, ind):
        k, E = s[0], self.expr
        if k == 'let':
            name, rhs = s[2], s[3]
            if isinstance(rhs, tuple) and rhs[0] == 'array':
                return [ind + f'(let {name} (array {rhs[1]} {rhs[2]}))']
            if isinstance(rhs, tuple) and rhs[0] == 'struct':
                if rhs[2] is None:
                    return [ind + f'(let {name} (struct {rhs[1]}))']
                return [ind + f'(let {name} (struct {rhs[1]}) {E(rhs[2])})']
            return [ind + f'(let {name} {E(rhs)})']
        if k == 'assign':
            return [ind + f'(set {E(s[2])} {E(s[3])})']
        if k in ('expr', 'raw'):
            return [ind + E(s[2])]
        if k == 'return':
            return [ind + ('(return)' if s[2] is None else f'(return {E(s[2])})')]
        if k in ('break', 'continue'):
            return [ind + f'({k})']
        if k == 'if':
            out = [ind + f'(if {E(s[2])}'] + self.branch(s[3], ind)
            if s[4]:
                out += self.branch(s[4], ind)
            out[-1] += ')'
            return out
        if k == 'while':
            out = [ind + f'(while {E(s[2])}'] + self.block(s[3], ind + '    ')
            out[-1] += ')'
            return out
        if k == 'switch':
            out = [ind + f'(switch {E(s[2])}']
            for kind, v, body in s[3]:
                out.append(ind + '  ' + (f'(case {E(v)}' if kind == 'case' else '(default'))
                out += self.block(body, ind + '    ')
                out[-1] += ')'
            out[-1] += ')'
            return out
        raise ValueError(f'line {s[1]}: cannot emit {k}')


def fn_lines(o, body, ind):
    return Body(o).block(body, ind)

def is_blk(x):
    return isinstance(x, tuple) and x[0] == 'blk'


def fmt_expr(e):
    if isinstance(e, str):
        return e
    if is_blk(e):
        raise ValueError('block in expression')
    return '(' + ' '.join(fmt_expr(x) for x in e) + ')'


class Out:
    def __init__(self, comments):
        self.lines = []
        self.comments = sorted(comments)
        self.ci = 0

    def flush_comments(self, line, ind):
        while self.ci < len(self.comments) and self.comments[self.ci][0] <= line:
            self.lines.append(ind + ';' + self.comments[self.ci][1])
            self.ci += 1

    def emit(self, ind, text, line=None):
        if line is not None:
            self.flush_comments(line, ind)
        self.lines.append(ind + text)



def params(p, closer=')'):
    out = []
    while not p.at(closer):
        name = p.adv().text
        if p.accept(':'):
            words = []
            while not (p.at(',') or p.at(closer)):
                if p.at('@binding'):
                    p.adv(); p.expect('(')
                    a = p.adv().text; p.expect(','); b = p.adv().text; p.expect(')')
                    words.append(f'(binding {a} {b})')
                elif p.at('['):
                    p.adv(); n = p.adv().text; p.expect(']'); words.append(f'(array {n} {p.adv().text})')
                else:
                    words.append(p.adv().text)
            out.append('(' + name + ' ' + ' '.join(words) + ')')
        elif p.at('...') or name == '.':
            out.append('...')
        else:
            out.append(name)
        if not p.accept(','):
            break
    return out


def convert(src):
    toks, comments = lex(src)
    p = P(toks)
    o = Out(comments)
    # pre-scan for struct/table names
    for k, t in enumerate(toks[:-1]):
        if t.text == 'struct' and toks[k + 1].kind == 'id':
            P.structs.add(toks[k + 1].text)
        if t.text == 'table' and toks[k + 1].kind == 'id':
            pass
    while p.cur.kind != 'eof':
        line = p.cur.line
        o.flush_comments(line, '')
        attrs = []
        align = None
        while p.cur.kind == 'id' and p.cur.text.startswith('@'):
            a = p.adv().text
            if a == '@align':
                p.expect('('); align = p.adv().text; p.expect(')')
            else:
                attrs.append(a)
        kw = p.adv().text
        if kw == 'fn':
            name = p.adv().text
            p.expect('(')
            ps = params(p)
            p.expect(')')
            if p.accept('->'):
                p.adv()
            P.tables = set()
            body = p.block()
            head = '(fn ' + ' '.join(attrs + [name]) + ' (' + ' '.join(ps) + ')'
            o.emit('', head, line)
            o.lines += fn_lines(o, body, '    ')
            o.lines[-1] += ')'
        elif kw in ('kernel', 'pipeline'):
            name = p.adv().text
            p.expect('(')
            # collect table param names for field access
            save = p.i
            ps = params(p)
            p.expect(')')
            P.tables = set(re.findall(r'^\((\w+) (?:table|ubo|push_constant)', x)[0] for x in ps
                           if re.match(r'^\((\w+) (table|ubo|push_constant)', x))
            body = p.block()
            o.emit('', f'({kw} {name} (' + ' '.join(ps) + ')', line)
            o.lines += fn_lines(o, body, '    ')
            o.lines[-1] += ')'
        elif kw == 'extern':
            if p.accept('global'):
                name = p.adv().text
                opts = []
                while p.cur.line == line and p.cur.kind != 'eof':
                    if p.accept('link'):
                        opts.append(f'(link {p.adv().text})')
                    else:
                        opts.append(p.adv().text)
                o.emit('', '(extern-global ' + ' '.join([name] + opts) + ')', line)
            else:
                p.expect('fn')
                name = p.adv().text
                p.expect('(')
                ps = []
                while not p.at(')'):
                    if p.at('.'):
                        p.adv(); p.adv(); p.adv(); ps.append('...')
                    else:
                        nm = p.adv().text
                        if p.accept(':'):
                            ps.append(f'({nm} {p.adv().text})')
                        else:
                            ps.append(nm)
                    if not p.accept(','):
                        break
                p.expect(')')
                ret = ''
                if p.accept('->'):
                    ret = ' -> ' + p.adv().text
                link = ''
                if p.accept('link'):
                    link = f' (link {p.adv().text})'
                o.emit('', f'(extern {name} (' + ' '.join(ps) + ')' + ret + link + ')', line)
        elif kw == 'global':
            name = p.adv().text
            al = f' (align {align})' if align else ''
            if p.accept('['):
                size = fmt_expr(p.expr())
                p.expect(']')
                o.emit('', f'(global {name} {size}{al})', line)
            else:
                p.expect(':')
                o.emit('', f'(global {name} (struct {p.adv().text}){al})', line)
        elif kw == 'const':
            name = p.adv().text
            p.expect('=')
            v = p.expr()
            if isinstance(v, str) and v.startswith('-'):
                v = ['-', v[1:]]
            o.emit('', f'(const {name} {fmt_expr(v)})', line)
        elif kw == 'enum':
            name = p.adv().text
            p.expect('{')
            mem = []
            while not p.at('}'):
                n = p.adv().text
                if p.accept('='):
                    v = p.expr()
                    mem.append(f'({n} {fmt_expr(v)})')
                else:
                    mem.append(n)
                p.accept(',')
            p.expect('}')
            o.emit('', f'(enum {name} ' + ' '.join(mem) + ')', line)
        elif kw in ('struct', 'table'):
            name = p.adv().text
            p.expect('{')
            mem = []
            while not p.at('}'):
                n = p.adv().text
                p.expect(':')
                if p.accept('['):
                    c = p.adv().text; p.expect(']')
                    mem.append(f'({n} (array {c} {p.adv().text}))')
                else:
                    mem.append(f'({n} {p.adv().text})')
                p.accept(',')
            p.expect('}')
            o.emit('', f'({kw} {name} ' + ' '.join(mem) + ')', line)
        elif kw in ('rodata_u8', 'rodata_u32', 'rodata_u64'):
            name = p.adv().text
            p.expect('=')
            p.expect('[')
            vals = []
            while not p.at(']'):
                vals.append(fmt_expr(p.expr()))
                p.accept(',')
            p.expect(']')
            o.emit('', f'({kw} {name} ' + ' '.join(vals) + ')', line)
        elif kw == 'import':
            s = p.adv().text
            o.emit('', f'(import {s.replace(".lat\"", ".lats\"")})', line)
        elif kw == 'plan':
            name = p.adv().text
            p.expect('for')
            k = p.adv().text
            p.expect('{')
            opts = []
            while not p.at('}'):
                if p.accept('layout'):
                    t = p.adv().text; p.expect('='); opts.append(f'(layout {t} {p.adv().text})')
                else:
                    key = p.adv().text; p.expect('=')
                    val = p.adv().text
                    while p.at('x') or (p.cur.kind == 'num' and False):
                        val += p.adv().text
                    opts.append(f'({key} {val})')
            p.expect('}')
            o.emit('', f'(plan {name} {k} ' + ' '.join(opts) + ')', line)
        else:
            raise SyntaxError(f'line {line}: unknown top-level {kw!r}')
    o.flush_comments(10 ** 9, '')
    return '\n'.join(o.lines) + '\n'


if __name__ == '__main__':
    src = open(sys.argv[1]).read()
    try:
        out = convert(src)
    except (SyntaxError, AssertionError, IndexError, ValueError) as e:
        print(f'{sys.argv[1]}: {e}', file=sys.stderr)
        sys.exit(2)
    sys.stdout.write(out)
    for w in warnings:
        print(f'{sys.argv[1]}: needs manual port: {w}', file=sys.stderr)
    sys.exit(3 if warnings else 0)
