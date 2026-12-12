//! Pure-Rust low-level RDF / TBox parser (Turtle `.ttl`, N-Triples `.nt`,
//! N-Quads `.nq`, and JSON-LD `.jsonld`) returning an Arrow IPC quad table
//! `(subject, predicate, object, graph)`.
//!
//! Zero external RDF or JSON crate dependencies — pure hand-written byte/char
//! lexers compiled directly into `libjcube_arrow_ipc`.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use arrow_array::{RecordBatch, StringArray};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};

use crate::IpcBuffer;

const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";

fn unescape_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn encode_quads(
    subjects: Vec<String>,
    predicates: Vec<String>,
    objects: Vec<String>,
    graphs: Vec<String>,
) -> Result<Vec<u8>, String> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("subject", DataType::Utf8, false),
        Field::new("predicate", DataType::Utf8, false),
        Field::new("object", DataType::Utf8, false),
        Field::new("graph", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(subjects)),
            Arc::new(StringArray::from(predicates)),
            Arc::new(StringArray::from(objects)),
            Arc::new(StringArray::from(graphs)),
        ],
    )
    .map_err(|e| e.to_string())?;

    let mut output = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut output, &schema).map_err(|e| e.to_string())?;
        writer.write(&batch).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())?;
    }
    Ok(output)
}

// ---------------------------------------------------------------------------
// 1. N-Triples / N-Quads parser
// ---------------------------------------------------------------------------

fn next_nq_term(s: &str) -> Option<(String, &str)> {
    let s = s.trim_start();
    if s.is_empty() || s.starts_with('#') || s.starts_with('.') {
        return None;
    }
    if let Some(rest) = s.strip_prefix('<') {
        let end = rest.find('>')?;
        return Some((rest[..end].to_string(), &rest[end + 1..]));
    }
    if let Some(rest) = s.strip_prefix('"') {
        let mut escaped = false;
        let mut end_idx = None;
        for (i, ch) in rest.char_indices() {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                end_idx = Some(i);
                break;
            }
        }
        let end = end_idx?;
        let lex = unescape_str(&rest[..end]);
        let mut tail = &rest[end + 1..];
        if let Some(dt_rest) = tail.strip_prefix("^^<") {
            if let Some(dt_end) = dt_rest.find('>') {
                tail = &dt_rest[dt_end + 1..];
            }
        } else if tail.starts_with('@') {
            let cut = tail
                .find(|c: char| c.is_whitespace() || c == '.')
                .unwrap_or(tail.len());
            tail = &tail[cut..];
        }
        return Some((lex, tail));
    }
    let end = s
        .find(|c: char| c.is_whitespace() || c == '.')
        .unwrap_or(s.len());
    Some((s[..end].to_string(), &s[end..]))
}

pub fn parse_nquads_to_ipc(text: &str) -> Result<Vec<u8>, String> {
    let mut subjects = Vec::new();
    let mut predicates = Vec::new();
    let mut objects = Vec::new();
    let mut graphs = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (s, rest) = match next_nq_term(trimmed) {
            Some(v) => v,
            None => continue,
        };
        let (p, rest) = match next_nq_term(rest) {
            Some(v) => v,
            None => continue,
        };
        let (o, rest) = match next_nq_term(rest) {
            Some(v) => v,
            None => continue,
        };
        let g = match next_nq_term(rest) {
            Some((gv, _)) => gv,
            None => String::new(),
        };
        subjects.push(s);
        predicates.push(p);
        objects.push(o);
        graphs.push(g);
    }
    encode_quads(subjects, predicates, objects, graphs)
}

// ---------------------------------------------------------------------------
// 2. Pure-Rust Turtle (.ttl) parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum TtlTok {
    AtPrefix,
    PrefixKw,
    Iri(String),
    QName(String, String),
    Literal(String),
    Blank(String),
    A,
    Semi,
    Comma,
    Dot,
    LBracket,
    RBracket,
    LParen,
    RParen,
}

fn lex_turtle(src: &str) -> Vec<TtlTok> {
    let mut tokens = Vec::new();
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'#' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b {
            b';' => {
                tokens.push(TtlTok::Semi);
                i += 1;
            }
            b',' => {
                tokens.push(TtlTok::Comma);
                i += 1;
            }
            b'[' => {
                tokens.push(TtlTok::LBracket);
                i += 1;
            }
            b']' => {
                tokens.push(TtlTok::RBracket);
                i += 1;
            }
            b'(' => {
                tokens.push(TtlTok::LParen);
                i += 1;
            }
            b')' => {
                tokens.push(TtlTok::RParen);
                i += 1;
            }
            b'.' => {
                // Distinguish statement-ending dot from numeric decimal like `.5`
                if i + 1 < n && bytes[i + 1].is_ascii_digit() {
                    let start = i;
                    i += 1;
                    while i < n
                        && (bytes[i].is_ascii_digit()
                            || matches!(bytes[i], b'e' | b'E' | b'+' | b'-'))
                    {
                        i += 1;
                    }
                    tokens.push(TtlTok::Literal(src[start..i].to_string()));
                } else {
                    tokens.push(TtlTok::Dot);
                    i += 1;
                }
            }
            b'<' => {
                i += 1;
                let start = i;
                while i < n && bytes[i] != b'>' {
                    i += 1;
                }
                tokens.push(TtlTok::Iri(src[start..i].to_string()));
                if i < n {
                    i += 1;
                }
            }
            b'"' | b'\'' => {
                let q = b;
                let triple = i + 2 < n && bytes[i + 1] == q && bytes[i + 2] == q;
                i += if triple { 3 } else { 1 };
                let start = i;
                while i < n {
                    if bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if triple {
                        if i + 2 < n && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                            break;
                        }
                    } else if bytes[i] == q {
                        break;
                    }
                    i += 1;
                }
                let raw = &src[start..i.min(n)];
                tokens.push(TtlTok::Literal(unescape_str(raw)));
                i += if triple { 3 } else { 1 };
                // Skip optional ^^datatype or @lang
                if i + 1 < n && bytes[i] == b'^' && bytes[i + 1] == b'^' {
                    i += 2;
                    if i < n && bytes[i] == b'<' {
                        while i < n && bytes[i] != b'>' {
                            i += 1;
                        }
                        if i < n {
                            i += 1;
                        }
                    } else {
                        while i < n
                            && !bytes[i].is_ascii_whitespace()
                            && !matches!(bytes[i], b';' | b',' | b'.' | b']' | b')')
                        {
                            i += 1;
                        }
                    }
                } else if i < n && bytes[i] == b'@' {
                    i += 1;
                    while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-') {
                        i += 1;
                    }
                }
            }
            b'@' => {
                let start = i;
                while i < n && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                let kw = &src[start..i];
                if kw.eq_ignore_ascii_case("@prefix") {
                    tokens.push(TtlTok::AtPrefix);
                }
            }
            _ => {
                let start = i;
                while i < n
                    && !bytes[i].is_ascii_whitespace()
                    && !matches!(
                        bytes[i],
                        b';' | b',' | b'[' | b']' | b'(' | b')' | b'<' | b'"'
                    )
                {
                    if bytes[i] == b'.' {
                        // Allow dot inside numbers (e.g. 12.34) or mid-localname, not trailing dot
                        let next_is_delim = i + 1 >= n
                            || bytes[i + 1].is_ascii_whitespace()
                            || matches!(bytes[i + 1], b';' | b',' | b']' | b')' | b'#');
                        if next_is_delim {
                            break;
                        }
                    }
                    i += 1;
                }
                let word = &src[start..i];
                if word.eq_ignore_ascii_case("PREFIX") {
                    tokens.push(TtlTok::PrefixKw);
                } else if word == "a" {
                    tokens.push(TtlTok::A);
                } else if let Some(bname) = word.strip_prefix("_:") {
                    tokens.push(TtlTok::Blank(format!("_:{bname}")));
                } else if let Some(colon) = word.find(':') {
                    tokens.push(TtlTok::QName(
                        word[..colon].to_string(),
                        word[colon + 1..].to_string(),
                    ));
                } else if !word.is_empty() {
                    tokens.push(TtlTok::Literal(word.to_string()));
                }
            }
        }
    }
    tokens
}

struct TtlParser {
    toks: Vec<TtlTok>,
    pos: usize,
    prefixes: HashMap<String, String>,
    bnode_seq: usize,
    subjects: Vec<String>,
    predicates: Vec<String>,
    objects: Vec<String>,
    graphs: Vec<String>,
}

impl TtlParser {
    fn peek(&self) -> Option<&TtlTok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<TtlTok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }
    fn resolve(&self, tok: &TtlTok) -> Option<String> {
        match tok {
            TtlTok::Iri(s) => Some(s.clone()),
            TtlTok::Blank(b) => Some(b.clone()),
            TtlTok::Literal(l) => Some(l.clone()),
            TtlTok::A => Some(RDF_TYPE.to_string()),
            TtlTok::QName(p, local) => {
                if let Some(base) = self.prefixes.get(p) {
                    Some(format!("{base}{local}"))
                } else {
                    Some(format!("{p}:{local}"))
                }
            }
            _ => None,
        }
    }
    fn emit(&mut self, s: &str, p: &str, o: &str) {
        self.subjects.push(s.to_string());
        self.predicates.push(p.to_string());
        self.objects.push(o.to_string());
        self.graphs.push(String::new());
    }
    fn parse_object(&mut self) -> Option<String> {
        match self.peek()? {
            TtlTok::LBracket => {
                self.next();
                self.bnode_seq += 1;
                let bn = format!("_:b{}", self.bnode_seq);
                self.parse_predicate_object_list(&bn, Some(&TtlTok::RBracket));
                if matches!(self.peek(), Some(TtlTok::RBracket)) {
                    self.next();
                }
                Some(bn)
            }
            TtlTok::LParen => {
                self.next();
                let mut items = Vec::new();
                while let Some(t) = self.peek() {
                    if *t == TtlTok::RParen {
                        self.next();
                        break;
                    }
                    if let Some(v) = self.parse_object() {
                        items.push(v);
                    } else {
                        self.next();
                    }
                }
                Some(items.join(","))
            }
            _ => {
                let t = self.next()?;
                self.resolve(&t)
            }
        }
    }
    fn parse_predicate_object_list(&mut self, subject: &str, stop_at: Option<&TtlTok>) {
        while let Some(tok) = self.peek() {
            if *tok == TtlTok::Dot || stop_at.map(|s| s == tok).unwrap_or(false) {
                break;
            }
            if *tok == TtlTok::Semi {
                self.next();
                continue;
            }
            let p_tok = match self.next() {
                Some(t) => t,
                None => break,
            };
            let pred = match self.resolve(&p_tok) {
                Some(p) => p,
                None => continue,
            };
            loop {
                if let Some(obj) = self.parse_object() {
                    self.emit(subject, &pred, &obj);
                }
                if matches!(self.peek(), Some(TtlTok::Comma)) {
                    self.next();
                } else {
                    break;
                }
            }
            if matches!(self.peek(), Some(TtlTok::Semi)) {
                self.next();
            }
        }
    }
    fn parse_all(&mut self) {
        while let Some(tok) = self.peek().cloned() {
            match tok {
                TtlTok::AtPrefix | TtlTok::PrefixKw => {
                    self.next();
                    if let Some(TtlTok::QName(p, _)) = self.next() {
                        if let Some(TtlTok::Iri(uri)) = self.next() {
                            self.prefixes.insert(p, uri);
                        }
                    }
                    if matches!(self.peek(), Some(TtlTok::Dot)) {
                        self.next();
                    }
                }
                TtlTok::Dot => {
                    self.next();
                }
                _ => {
                    if let Some(subj) = self.parse_object() {
                        self.parse_predicate_object_list(&subj, None);
                    } else {
                        self.next();
                    }
                    if matches!(self.peek(), Some(TtlTok::Dot)) {
                        self.next();
                    }
                }
            }
        }
    }
}

pub fn parse_turtle_to_ipc(text: &str) -> Result<Vec<u8>, String> {
    let mut parser = TtlParser {
        toks: lex_turtle(text),
        pos: 0,
        prefixes: HashMap::new(),
        bnode_seq: 0,
        subjects: Vec::new(),
        predicates: Vec::new(),
        objects: Vec::new(),
        graphs: Vec::new(),
    };
    parser.parse_all();
    encode_quads(
        parser.subjects,
        parser.predicates,
        parser.objects,
        parser.graphs,
    )
}

// ---------------------------------------------------------------------------
// 3. Pure-Rust JSON-LD (.jsonld) TBox parser (minimal zero-dep JSON parser)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.ws();
        if self.i >= self.b.len() || self.b[self.i] != b'"' {
            return Err("expected JSON string".into());
        }
        self.i += 1;
        let start = self.i;
        while self.i < self.b.len() {
            if self.b[self.i] == b'\\' {
                self.i += 2;
                continue;
            }
            if self.b[self.i] == b'"' {
                let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
                self.i += 1;
                return Ok(unescape_str(s));
            }
            self.i += 1;
        }
        Err("unterminated JSON string".into())
    }
    fn parse_val(&mut self) -> Result<JVal, String> {
        self.ws();
        if self.i >= self.b.len() {
            return Err("unexpected EOF in JSON-LD".into());
        }
        match self.b[self.i] {
            b'"' => Ok(JVal::Str(self.parse_str()?)),
            b'{' => {
                self.i += 1;
                let mut pairs = Vec::new();
                loop {
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b'}' {
                        self.i += 1;
                        break;
                    }
                    let k = self.parse_str()?;
                    self.ws();
                    if self.i >= self.b.len() || self.b[self.i] != b':' {
                        return Err("expected ':' in JSON object".into());
                    }
                    self.i += 1;
                    let v = self.parse_val()?;
                    pairs.push((k, v));
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b',' {
                        self.i += 1;
                    }
                }
                Ok(JVal::Obj(pairs))
            }
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b']' {
                        self.i += 1;
                        break;
                    }
                    items.push(self.parse_val()?);
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b',' {
                        self.i += 1;
                    }
                }
                Ok(JVal::Arr(items))
            }
            b't' => {
                self.i += 4;
                Ok(JVal::Bool(true))
            }
            b'f' => {
                self.i += 5;
                Ok(JVal::Bool(false))
            }
            b'n' => {
                self.i += 4;
                Ok(JVal::Null)
            }
            _ => {
                let start = self.i;
                while self.i < self.b.len()
                    && !self.b[self.i].is_ascii_whitespace()
                    && !matches!(self.b[self.i], b',' | b'}' | b']')
                {
                    self.i += 1;
                }
                let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
                Ok(JVal::Num(s.to_string()))
            }
        }
    }
}

fn expand_term(term: &str, ctx: &HashMap<String, String>) -> String {
    if term.starts_with("http://") || term.starts_with("https://") || term.starts_with("urn:") {
        return term.to_string();
    }
    if let Some(mapped) = ctx.get(term) {
        return mapped.clone();
    }
    if let Some(colon) = term.find(':') {
        let pref = &term[..colon];
        let local = &term[colon + 1..];
        if let Some(base) = ctx.get(pref) {
            return format!("{base}{local}");
        }
    }
    term.to_string()
}

fn extract_jsonld_node(
    node: &JVal,
    ctx: &HashMap<String, String>,
    bseq: &mut usize,
    s_out: &mut Vec<String>,
    p_out: &mut Vec<String>,
    o_out: &mut Vec<String>,
    g_out: &mut Vec<String>,
) -> Option<String> {
    match node {
        JVal::Arr(items) => {
            for item in items {
                extract_jsonld_node(item, ctx, bseq, s_out, p_out, o_out, g_out);
            }
            None
        }
        JVal::Obj(pairs) => {
            let mut local_ctx = ctx.clone();
            for (k, v) in pairs {
                if k == "@context" {
                    if let JVal::Obj(cpairs) = v {
                        for (ck, cv) in cpairs {
                            if let JVal::Str(cs) = cv {
                                local_ctx.insert(ck.clone(), cs.clone());
                            }
                        }
                    }
                }
            }
            for (k, v) in pairs {
                if k == "@graph" {
                    extract_jsonld_node(v, &local_ctx, bseq, s_out, p_out, o_out, g_out);
                    return None;
                }
            }
            let subj = pairs
                .iter()
                .find(|(k, _)| k == "@id")
                .and_then(|(_, v)| match v {
                    JVal::Str(s) => Some(expand_term(s, &local_ctx)),
                    _ => None,
                })
                .unwrap_or_else(|| {
                    *bseq += 1;
                    format!("_:b{}", *bseq)
                });

            for (k, v) in pairs {
                if k == "@context" || k == "@id" {
                    continue;
                }
                let pred = if k == "@type" {
                    RDF_TYPE.to_string()
                } else {
                    expand_term(k, &local_ctx)
                };
                let vals: Vec<&JVal> = match v {
                    JVal::Arr(a) => a.iter().collect(),
                    other => vec![other],
                };
                for val in vals {
                    let obj = match val {
                        JVal::Str(s) => {
                            if k == "@type" {
                                expand_term(s, &local_ctx)
                            } else {
                                s.clone()
                            }
                        }
                        JVal::Num(n) => n.clone(),
                        JVal::Bool(b) => b.to_string(),
                        JVal::Obj(opairs) => {
                            if let Some((_, JVal::Str(id))) =
                                opairs.iter().find(|(ok, _)| ok == "@id")
                            {
                                if opairs.len() == 1 {
                                    expand_term(id, &local_ctx)
                                } else {
                                    extract_jsonld_node(
                                        val, &local_ctx, bseq, s_out, p_out, o_out, g_out,
                                    )
                                    .unwrap_or_default()
                                }
                            } else if let Some((_, JVal::Str(lv))) =
                                opairs.iter().find(|(ok, _)| ok == "@value")
                            {
                                lv.clone()
                            } else {
                                extract_jsonld_node(
                                    val, &local_ctx, bseq, s_out, p_out, o_out, g_out,
                                )
                                .unwrap_or_default()
                            }
                        }
                        _ => continue,
                    };
                    s_out.push(subj.clone());
                    p_out.push(pred.clone());
                    o_out.push(obj);
                    g_out.push(String::new());
                }
            }
            Some(subj)
        }
        _ => None,
    }
}

pub fn parse_jsonld_to_ipc(text: &str) -> Result<Vec<u8>, String> {
    let mut jp = JsonParser {
        b: text.as_bytes(),
        i: 0,
    };
    let root = jp.parse_val()?;
    let mut s = Vec::new();
    let mut p = Vec::new();
    let mut o = Vec::new();
    let mut g = Vec::new();
    let mut bseq = 0usize;
    extract_jsonld_node(
        &root,
        &HashMap::new(),
        &mut bseq,
        &mut s,
        &mut p,
        &mut o,
        &mut g,
    );
    encode_quads(s, p, o, g)
}

/// Format codes: `0 = nquads/ntriples`, `1 = turtle`, `2 = jsonld`.
/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_parse_tbox(
    utf8_ptr: *const u8,
    utf8_len: usize,
    format_code: u32,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if utf8_ptr.is_null() {
            return Err("null UTF-8 pointer".to_string());
        }
        let slice = unsafe { std::slice::from_raw_parts(utf8_ptr, utf8_len) };
        let text = std::str::from_utf8(slice).map_err(|e| e.to_string())?;
        match format_code {
            0 => parse_nquads_to_ipc(text),
            1 => parse_turtle_to_ipc(text),
            2 => parse_jsonld_to_ipc(text),
            _ => Err(format!("unsupported TBox format_code: {format_code}")),
        }
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic in jcube_parse_tbox".to_string()),
    }
}

/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_parse_nquads(utf8_ptr: *const u8, utf8_len: usize) -> IpcBuffer {
    unsafe { jcube_parse_tbox(utf8_ptr, utf8_len, 0) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read_ipc_batches;

    #[test]
    fn parses_turtle_nquads_and_jsonld_tbox_in_pure_rust() {
        let ttl = r#"
@prefix atlas: <https://atlas.central.com/ontologies/commerce#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

atlas:model a atlas:NonAdditiveDimension ;
    rdfs:domain atlas:DailySalesFact ;
    rdfs:range xsd:string ;
    atlas:allowedValue "1P", "3P" .
"#;
        let ipc_ttl = parse_turtle_to_ipc(ttl).unwrap();
        let (_, b_ttl) = read_ipc_batches(&ipc_ttl).unwrap();
        assert_eq!(b_ttl[0].num_rows(), 5);

        let jld = r#"{
          "@context": { "atlas": "https://atlas.central.com/ontologies/commerce#", "rdfs": "http://www.w3.org/2000/01/rdf-schema#" },
          "@graph": [
            { "@id": "atlas:account", "@type": "atlas:CanonicalVocabulary", "atlas:allowedValue": ["Amazon Vendor", "Amazon Seller"] }
          ]
        }"#;
        let ipc_jld = parse_jsonld_to_ipc(jld).unwrap();
        let (_, b_jld) = read_ipc_batches(&ipc_jld).unwrap();
        assert_eq!(b_jld[0].num_rows(), 3);

        let nq =
            "<urn:s1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <urn:ClassA> <urn:g1> .\n";
        let ipc_nq = parse_nquads_to_ipc(nq).unwrap();
        let (_, b_nq) = read_ipc_batches(&ipc_nq).unwrap();
        assert_eq!(b_nq[0].num_rows(), 1);
    }
}
