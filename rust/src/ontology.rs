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

fn parse_hex4(chars: &mut std::str::Chars<'_>) -> Option<u16> {
    let mut val: u16 = 0;
    for _ in 0..4 {
        let d = chars.next()?.to_digit(16)? as u16;
        val = (val << 4) | d;
    }
    Some(val)
}

fn unescape_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('b') => out.push('\u{0008}'),
                Some('f') => out.push('\u{000C}'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some('u') => {
                    if let Some(code) = parse_hex4(&mut chars) {
                        if (0xD800..=0xDBFF).contains(&code) {
                            let mut look = chars.clone();
                            if look.next() == Some('\\') && look.next() == Some('u') {
                                if let Some(low) = parse_hex4(&mut look) {
                                    if (0xDC00..=0xDFFF).contains(&low) {
                                        chars = look;
                                        let cp = 0x10000
                                            + (((code as u32 - 0xD800) << 10)
                                                | (low as u32 - 0xDC00));
                                        if let Some(ch) = char::from_u32(cp) {
                                            out.push(ch);
                                            continue;
                                        }
                                    }
                                }
                            }
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                            continue;
                        }
                    }
                    out.push('\u{FFFD}');
                }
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
// 3. Pure-Rust W3C JSON-LD 1.1 Processor & Recommended Context (zero-dep)
// ---------------------------------------------------------------------------

const RDF_FIRST: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#first";
const RDF_REST: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#rest";
const RDF_NIL: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#nil";
const MAX_JSON_DEPTH: usize = 128;

/// Embedded W3C JSON-LD Recommended Context / RDFa Initial Context (`w3c/json-ld-rc`).
const W3C_RC_PREFIXES: &[(&str, &str)] = &[
    ("as", "https://www.w3.org/ns/activitystreams#"),
    ("csvw", "http://www.w3.org/ns/csvw#"),
    ("dc", "http://purl.org/dc/terms/"),
    ("dcat", "http://www.w3.org/ns/dcat#"),
    ("dcterms", "http://purl.org/dc/terms/"),
    ("dqv", "http://www.w3.org/ns/dqv#"),
    ("duv", "http://www.w3.org/ns/duv#"),
    ("foaf", "http://xmlns.com/foaf/0.1/"),
    ("grddl", "http://www.w3.org/2003/g/data-view#"),
    ("ldp", "http://www.w3.org/ns/ldp#"),
    ("ma", "http://www.w3.org/ns/ma-ont#"),
    ("oa", "http://www.w3.org/ns/oa#"),
    ("odrl", "http://www.w3.org/ns/odrl/2/"),
    ("org", "http://www.w3.org/ns/org#"),
    ("owl", "http://www.w3.org/2002/07/owl#"),
    ("prov", "http://www.w3.org/ns/prov#"),
    ("qb", "http://purl.org/linked-data/cube#"),
    ("rdf", "http://www.w3.org/1999/02/22-rdf-syntax-ns#"),
    ("rdfs", "http://www.w3.org/2000/01/rdf-schema#"),
    ("rif", "http://www.w3.org/2007/rif#"),
    ("rr", "http://www.w3.org/ns/r2rml#"),
    ("schema", "http://schema.org/"),
    ("sd", "http://www.w3.org/ns/sparql-service-description#"),
    ("sh", "http://www.w3.org/ns/shacl#"),
    ("skos", "http://www.w3.org/2004/02/skos/core#"),
    ("skosxl", "http://www.w3.org/2008/05/skos-xl#"),
    ("sosa", "http://www.w3.org/ns/sosa/"),
    ("ssn", "http://www.w3.org/ns/ssn/"),
    ("time", "http://www.w3.org/2006/time#"),
    ("v", "http://rdf.data-vocabulary.org/#"),
    ("vcard", "http://www.w3.org/2006/vcard/ns#"),
    ("void", "http://rdfs.org/ns/void#"),
    ("wdr", "http://www.w3.org/2007/05/powder#"),
    ("wdrs", "http://www.w3.org/2007/05/powder-s#"),
    ("xhv", "http://www.w3.org/1999/xhtml/vocab#"),
    ("xml", "http://www.w3.org/XML/1998/namespace"),
    ("xsd", "http://www.w3.org/2001/XMLSchema#"),
];

const JCUBE_MEASURE_NS: &str = "https://jcube.dev/ns/measure#";

#[derive(Debug, Clone, PartialEq)]
enum JVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

// A JSON literal is opaque data. Its keys never introduce context dependencies.
fn json_literal(value: &JVal) -> String {
    fn quote(s: &str) -> String {
        let mut out = String::from("\"");
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }
    fn compact(v: &JVal) -> String {
        match v {
            JVal::Null => "null".into(),
            JVal::Bool(b) => b.to_string(),
            JVal::Str(s) => quote(s),
            JVal::Num(n) if n.contains(['.', 'e', 'E']) => {
                let Ok(f) = n.parse::<f64>() else {
                    return n.clone();
                };
                let text = format!("{f:?}");
                if let Some((mantissa, exponent)) = text.split_once('e') {
                    if let Ok(e) = exponent.parse::<i32>() {
                        return format!("{mantissa}e{e:+03}");
                    }
                }
                text
            }
            JVal::Num(n) => n.clone(),
            JVal::Arr(items) => format!(
                "[{}]",
                items.iter().map(compact).collect::<Vec<_>>().join(",")
            ),
            JVal::Obj(entries) => {
                let mut sorted = entries.iter().collect::<Vec<_>>();
                sorted.sort_by_key(|(key, _)| key);
                let fields = sorted
                    .into_iter()
                    .map(|(k, v)| format!("{}:{}", quote(k), compact(v)))
                    .collect::<Vec<_>>();
                format!("{{{}}}", fields.join(","))
            }
        }
    }
    encode_rdf_literal(
        &compact(value),
        None,
        Some("http://www.w3.org/1999/02/22-rdf-syntax-ns#JSON"),
    )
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
                if self.i + 1 >= self.b.len() {
                    return Err("unterminated escape sequence in JSON string".into());
                }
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
    fn parse_val(&mut self, depth: usize) -> Result<JVal, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON-LD nesting exceeds maximum depth (128)".into());
        }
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
                    if self.i >= self.b.len() {
                        return Err("unterminated JSON object".into());
                    }
                    if self.b[self.i] == b'}' {
                        self.i += 1;
                        break;
                    }
                    let k = self.parse_str()?;
                    self.ws();
                    if self.i >= self.b.len() || self.b[self.i] != b':' {
                        return Err("expected ':' in JSON object".into());
                    }
                    self.i += 1;
                    let v = self.parse_val(depth + 1)?;
                    pairs.push((k, v));
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b',' {
                        self.i += 1;
                    } else if self.i < self.b.len() && self.b[self.i] == b'}' {
                        self.i += 1;
                        break;
                    } else {
                        return Err("expected ',' or '}' in JSON object".into());
                    }
                }
                Ok(JVal::Obj(pairs))
            }
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    if self.i >= self.b.len() {
                        return Err("unterminated JSON array".into());
                    }
                    if self.b[self.i] == b']' {
                        self.i += 1;
                        break;
                    }
                    items.push(self.parse_val(depth + 1)?);
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b',' {
                        self.i += 1;
                    } else if self.i < self.b.len() && self.b[self.i] == b']' {
                        self.i += 1;
                        break;
                    } else {
                        return Err("expected ',' or ']' in JSON array".into());
                    }
                }
                Ok(JVal::Arr(items))
            }
            b't' => {
                if self.b[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Ok(JVal::Bool(true))
                } else {
                    Err("invalid JSON literal starting with 't'".into())
                }
            }
            b'f' => {
                if self.b[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Ok(JVal::Bool(false))
                } else {
                    Err("invalid JSON literal starting with 'f'".into())
                }
            }
            b'n' => {
                if self.b[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Ok(JVal::Null)
                } else {
                    Err("invalid JSON literal starting with 'n'".into())
                }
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
                if s.is_empty() {
                    return Err("unexpected token in JSON-LD".into());
                }
                Ok(JVal::Num(s.to_string()))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct TermDef {
    iri: Option<String>,
    prefix: bool,
    type_mapping: Option<String>,
    containers: Vec<String>,
    reverse: bool,
    protected: bool,
    nest: Option<String>,
    local_context: Option<JVal>,
    // Absent inherits the default, explicit null clears it.
    language: Option<Option<String>>,
    index: Option<String>,
    direction: Option<Option<String>>,
}

#[derive(Debug, Clone, Default)]
struct ActiveContext {
    base: Option<String>,
    vocab: Option<String>,
    terms: HashMap<String, TermDef>,
    language: Option<String>,
    previous: Option<Arc<ActiveContext>>,
}

fn is_keyword(s: &str) -> bool {
    matches!(
        s,
        "@base"
            | "@container"
            | "@context"
            | "@direction"
            | "@graph"
            | "@id"
            | "@import"
            | "@included"
            | "@index"
            | "@json"
            | "@language"
            | "@list"
            | "@nest"
            | "@none"
            | "@prefix"
            | "@propagate"
            | "@protected"
            | "@reverse"
            | "@set"
            | "@type"
            | "@value"
            | "@version"
            | "@vocab"
    )
}

fn reserved_keyword(s: &str) -> bool {
    s.strip_prefix('@')
        .is_some_and(|name| !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphabetic()))
        && !is_keyword(s)
}

fn is_absolute_iri(s: &str) -> bool {
    let Some((scheme, _)) = s.split_once(':') else {
        return false;
    };
    let mut chars = scheme.bytes();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && chars.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        && !s.contains(char::is_whitespace)
}

fn check_mapping(iri: Option<&str>, term: &str, reverse: bool) -> Result<(), String> {
    match iri {
        Some("@context") if !reverse => Err(format!("invalid keyword alias: {term}")),
        Some(v) if is_absolute_iri(v) || v.starts_with("_:") || (!reverse && is_keyword(v)) => {
            Ok(())
        }
        _ => Err(format!("invalid IRI mapping: {term}")),
    }
}

fn resolve_alias_keyword<'a>(key: &'a str, ctx: &'a ActiveContext) -> &'a str {
    if is_keyword(key) {
        return key;
    }
    ctx.terms
        .get(key)
        .and_then(|def| def.iri.as_deref())
        .filter(|iri| is_keyword(iri))
        .unwrap_or(key)
}

fn escape_rdf_literal(lexical: &str) -> String {
    let mut out = String::with_capacity(lexical.len());
    for ch in lexical.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn encode_rdf_literal(lexical: &str, language: Option<&str>, datatype: Option<&str>) -> String {
    let mut encoded = format!("\"{}\"", escape_rdf_literal(lexical));
    if let Some(lang) = language {
        if !lang.is_empty() {
            encoded.push('@');
            encoded.push_str(lang);
            return encoded;
        }
    }
    if let Some(dtype) = datatype {
        if !dtype.is_empty() && dtype != "http://www.w3.org/2001/XMLSchema#string" {
            encoded.push_str("^^<");
            encoded.push_str(dtype);
            encoded.push('>');
        }
    }
    encoded
}

fn compact_iri_parts(value: &str) -> Option<(&str, &str)> {
    let (prefix, suffix) = value.split_once(':')?;
    if prefix.is_empty() || prefix == "_" || suffix.starts_with("//") {
        return None;
    }
    Some((prefix, suffix))
}

// Merge relative paths before removing dot segments. Queries and fragments
// are opaque, and a network-path reference replaces the entire authority.
fn resolve_relative_iri(base: &str, rel: &str) -> String {
    if rel.is_empty() {
        return base.to_string();
    }
    if base.is_empty() || is_absolute_iri(rel) || rel.starts_with("_:") {
        return rel.to_string();
    }
    let base = base.split('#').next().unwrap_or(base);
    if rel.starts_with('#') {
        return format!("{base}{rel}");
    }
    let base = base.split('?').next().unwrap_or(base);
    if rel.starts_with('?') {
        return format!("{base}{rel}");
    }
    let (path, tail) = rel.split_at(rel.find(['?', '#']).unwrap_or(rel.len()));
    let merged = if path.starts_with("//") {
        let scheme = base.split_once(':').map_or("", |(s, _)| &base[..=s.len()]);
        format!("{scheme}{path}")
    } else {
        let origin_end = authority_end(base);
        let root = &base[..origin_end];
        let old = &base[origin_end..];
        if path.starts_with('/') {
            format!("{root}{path}")
        } else if let Some((dir, _)) = old.rsplit_once('/') {
            format!("{root}{dir}/{path}")
        } else if !root.is_empty() {
            format!("{root}/{path}")
        } else {
            path.to_string()
        }
    };
    let (origin, path) = merged.split_at(authority_end(&merged));
    let mut segments = Vec::new();
    for part in path.strip_prefix('/').unwrap_or(path).split('/') {
        match part {
            "." => (),
            ".." => {
                segments.pop();
            }
            other => segments.push(other),
        }
    }
    if path.ends_with("/.") || path.ends_with("/..") {
        segments.push("");
    }
    let slash = if path.starts_with('/') { "/" } else { "" };
    format!("{origin}{slash}{}{tail}", segments.join("/"))
}

fn authority_end(iri: &str) -> usize {
    let start = if iri.starts_with("//") {
        2
    } else if let Some(i) = iri.find("://") {
        i + 3
    } else {
        return 0;
    };
    iri[start..].find('/').map_or(iri.len(), |i| start + i)
}

fn expand_iri_ctx(
    term: &str,
    ctx: &ActiveContext,
    vocab: bool,
    doc_relative: bool,
) -> Option<String> {
    if term.is_empty() {
        return if doc_relative { ctx.base.clone() } else { None };
    }
    if is_keyword(term) {
        return Some(term.to_string());
    }
    if reserved_keyword(term) {
        return None;
    }
    if term.starts_with("_:") {
        return Some(term.to_string());
    }
    if vocab {
        if let Some(def) = ctx.terms.get(term) {
            return def.iri.clone();
        }
    }
    if let Some(colon) = term.find(':') {
        let prefix = &term[..colon];
        let suffix = &term[colon + 1..];
        if prefix == "_" || suffix.starts_with("//") {
            return Some(term.to_string());
        }
        if let Some(def) = ctx.terms.get(prefix) {
            if def.prefix {
                if let Some(iri) = &def.iri {
                    return Some(format!("{iri}{suffix}"));
                }
            }
        }
        if is_absolute_iri(term) {
            return Some(term.to_string());
        }
    }
    if vocab {
        if let Some(v) = &ctx.vocab {
            return Some(format!("{v}{term}"));
        }
    }
    if doc_relative {
        if let Some(b) = &ctx.base {
            return Some(resolve_relative_iri(b, term));
        }
    }
    Some(term.to_string())
}

fn is_w3c_rc_url(url: &str) -> bool {
    matches!(
        url,
        "https://www.w3.org/2013/json-ld-context/rdfa11"
            | "http://www.w3.org/2013/json-ld-context/rdfa11"
            | "https://www.w3.org/ns/json-ld-rc"
            | "https://www.w3.org/ns/json-ld#"
            | "https://w3c.github.io/json-ld-rc/context.jsonld"
            | "https://www.w3.org/2011/rdfa-context/rdfa-1.1"
    )
}

fn apply_w3c_recommended_context(ctx: &mut ActiveContext, protected: bool) -> Result<(), String> {
    for (prefix, iri) in W3C_RC_PREFIXES {
        let def = TermDef {
            iri: Some((*iri).to_string()),
            prefix: true,
            type_mapping: None,
            containers: Vec::new(),
            reverse: false,
            protected,
            nest: None,
            local_context: None,
            language: None,
            index: None,
            direction: None,
        };
        insert_term(ctx, prefix, def, false)?;
    }
    Ok(())
}

fn apply_jcube_measure_context(ctx: &mut ActiveContext) -> Result<(), String> {
    apply_w3c_recommended_context(ctx, false)?;
    insert_term(
        ctx,
        "jcube",
        TermDef {
            iri: Some(JCUBE_MEASURE_NS.to_string()),
            prefix: true,
            type_mapping: None,
            containers: Vec::new(),
            reverse: false,
            protected: true,
            nest: None,
            local_context: None,
            language: None,
            index: None,
            direction: None,
        },
        false,
    )?;
    let id_terms = [
        ("source", "source"),
        ("target", "target"),
        ("space", "space"),
        ("has_field", "has_field"),
        ("in_space", "in_space"),
        ("has_value_kind", "has_value_kind"),
        ("means", "means"),
        ("constrains", "constrains"),
        ("related_to", "related_to"),
        ("from_table", "from_table"),
        ("to_table", "to_table"),
        ("maps_from", "maps_from"),
        ("maps_to", "maps_to"),
    ];
    for (term, local) in id_terms {
        insert_term(
            ctx,
            term,
            TermDef {
                iri: Some(format!("{JCUBE_MEASURE_NS}{local}")),
                prefix: false,
                type_mapping: Some("@id".to_string()),
                containers: Vec::new(),
                reverse: false,
                protected: true,
                nest: None,
                local_context: None,
                language: None,
                index: None,
                direction: None,
            },
            false,
        )?;
    }
    let vocab_terms = [
        "Space",
        "Atom",
        "Measure",
        "Morphism",
        "OntologyGraph",
        "OntologyNode",
        "OntologyEdge",
        "SchemaBlock",
        "kind",
        "label",
        "payload_json",
        "space_id",
        "version",
        "dimension",
        "geometry",
        "metric",
        "value_kind",
        "atom_weight",
        "provenance",
    ];
    for term in vocab_terms {
        insert_term(
            ctx,
            term,
            TermDef {
                iri: Some(format!("{JCUBE_MEASURE_NS}{term}")),
                prefix: false,
                type_mapping: None,
                containers: Vec::new(),
                reverse: false,
                protected: true,
                nest: None,
                local_context: None,
                language: None,
                index: None,
                direction: None,
            },
            false,
        )?;
    }
    Ok(())
}

fn insert_term(
    ctx: &mut ActiveContext,
    key: &str,
    mut def: TermDef,
    override_protected: bool,
) -> Result<(), String> {
    if let Some(prev) = ctx.terms.get(key) {
        if prev.protected && !override_protected {
            let mut comparable = def.clone();
            comparable.protected = prev.protected;
            if comparable != *prev {
                return Err(format!("protected term redefinition: {key}"));
            }
            def.protected = true;
        }
    }
    ctx.terms.insert(key.to_string(), def);
    Ok(())
}

fn ensure_iri_terms(
    ctx: &mut ActiveContext,
    local: &HashMap<&str, &JVal>,
    value: &str,
    block_protected: bool,
    override_protected: bool,
    defined: &mut HashMap<String, bool>,
) -> Result<(), String> {
    // An exact local term takes precedence over its compact IRI prefix.
    if value.is_empty() || is_keyword(value) || value.starts_with("_:") {
        return Ok(());
    }
    let dep = if local.contains_key(value) {
        Some(value)
    } else {
        compact_iri_parts(value).map(|(prefix, _)| prefix)
    };
    if let Some(dep) = dep {
        create_term_definition(
            ctx,
            local,
            dep,
            block_protected,
            override_protected,
            defined,
        )?;
    }
    Ok(())
}

fn create_term_definition(
    ctx: &mut ActiveContext,
    local: &HashMap<&str, &JVal>,
    term: &str,
    block_protected: bool,
    override_protected: bool,
    defined: &mut HashMap<String, bool>,
) -> Result<(), String> {
    if is_keyword(term) || reserved_keyword(term) {
        return Ok(());
    }
    match defined.get(term) {
        Some(true) => return Ok(()),
        Some(false) => return Err(format!("cyclic IRI mapping: {term}")),
        None => {}
    }
    let Some(&val) = local.get(term) else {
        return Ok(());
    };
    if term.is_empty() {
        return Err("invalid term definition".into());
    }
    let ignored = match val {
        JVal::Str(s) => reserved_keyword(s),
        JVal::Obj(entries) => entries.iter().any(|(k, v)| {
            matches!(k.as_str(), "@id" | "@reverse")
                && matches!(v, JVal::Str(s) if reserved_keyword(s))
        }),
        _ => false,
    };
    if ignored {
        if !override_protected && ctx.terms.get(term).is_some_and(|d| d.protected) {
            return Err(format!("protected term redefinition: {term}"));
        }
        ctx.terms.remove(term);
        defined.insert(term.to_string(), true);
        return Ok(());
    }
    defined.insert(term.to_string(), false);
    // String shorthand equal to the term has the same implicit IRI as {}.
    let val = match val {
        JVal::Str(s) if s == term => &JVal::Obj(Vec::new()),
        _ => val,
    };
    match val {
        JVal::Null => {
            let def = TermDef {
                iri: None,
                prefix: false,
                type_mapping: None,
                containers: Vec::new(),
                reverse: false,
                protected: block_protected,
                nest: None,
                local_context: None,
                language: None,
                index: None,
                direction: None,
            };
            insert_term(ctx, term, def, override_protected)?;
        }
        JVal::Str(s) => {
            ensure_iri_terms(ctx, local, s, block_protected, override_protected, defined)?;
            let expanded = expand_iri_ctx(s, ctx, true, false);
            check_mapping(expanded.as_deref(), term, false)?;
            let prefix = !term.contains(':')
                && !term.contains('/')
                && expanded.as_deref().is_some_and(|v| {
                    v.starts_with("_:") || v.ends_with([':', '/', '?', '#', '[', ']', '@'])
                });
            let def = TermDef {
                iri: expanded,
                prefix,
                type_mapping: None,
                containers: Vec::new(),
                reverse: false,
                protected: block_protected,
                nest: None,
                local_context: None,
                language: None,
                index: None,
                direction: None,
            };
            insert_term(ctx, term, def, override_protected)?;
        }
        JVal::Obj(tpairs) => {
            let mut term_protected = block_protected;
            let mut reverse = false;
            let mut iri: Option<String> = None;
            let mut type_mapping: Option<String> = None;
            let mut containers: Vec<String> = Vec::new();
            let mut prefix_flag: Option<bool> = None;
            let mut nest: Option<String> = None;
            let mut scoped_ctx: Option<JVal> = None;
            let mut saw_id = false;
            let mut language = None;
            let mut index = None;
            let mut direction = None;

            // Resolve datatype dependencies before @id, independently of member order.
            if let Some((_, tv)) = tpairs.iter().find(|(k, _)| k == "@type") {
                let JVal::Str(t) = tv else {
                    return Err(format!("invalid type mapping: {term}"));
                };
                ensure_iri_terms(ctx, local, t, block_protected, override_protected, defined)?;
                type_mapping = expand_iri_ctx(t, ctx, true, false);
                if !type_mapping.as_deref().is_some_and(|v| {
                    matches!(v, "@id" | "@vocab" | "@json" | "@none") || is_absolute_iri(v)
                }) {
                    return Err(format!("invalid type mapping: {term}"));
                }
            }
            if tpairs.iter().any(|(k, _)| k == "@reverse")
                && tpairs.iter().any(|(k, v)| {
                    matches!(k.as_str(), "@id" | "@nest")
                        || (k == "@container"
                            && !matches!(v, JVal::Null)
                            && !matches!(v,JVal::Str(c) if c=="@index" || c=="@set"))
                })
            {
                return Err(format!("invalid reverse property: {term}"));
            }

            for (tk, tv) in tpairs {
                match tk.as_str() {
                    "@protected" => {
                        if let JVal::Bool(b) = tv {
                            term_protected = *b;
                        }
                    }
                    "@reverse" => {
                        if let JVal::Str(s) = tv {
                            reverse = true;
                            ensure_iri_terms(
                                ctx,
                                local,
                                s,
                                block_protected,
                                override_protected,
                                defined,
                            )?;
                            iri = expand_iri_ctx(s, ctx, true, false);
                        } else {
                            return Err(format!("invalid IRI mapping: {term}"));
                        }
                    }
                    "@id" if matches!(tv, JVal::Str(s) if s == term) => {}
                    "@id" => {
                        saw_id = true;
                        match tv {
                            JVal::Null => iri = None,
                            JVal::Str(s) => {
                                ensure_iri_terms(
                                    ctx,
                                    local,
                                    s,
                                    block_protected,
                                    override_protected,
                                    defined,
                                )?;
                                iri = expand_iri_ctx(s, ctx, true, false);
                            }
                            _ => return Err(format!("invalid IRI mapping: {term}")),
                        }
                    }
                    "@container" => match tv {
                        JVal::Str(s) => containers.push(s.clone()),
                        JVal::Arr(arr) => {
                            for item in arr {
                                if let JVal::Str(s) = item {
                                    containers.push(s.clone());
                                }
                            }
                        }
                        _ => {}
                    },
                    "@prefix" => {
                        if let JVal::Bool(b) = tv {
                            prefix_flag = Some(*b);
                        } else {
                            return Err(format!("invalid @prefix value: {term}"));
                        }
                    }
                    "@nest" => {
                        let JVal::Str(s) = tv else {
                            return Err("invalid @nest value".into());
                        };
                        if is_keyword(s) && s != "@nest" {
                            return Err("invalid @nest value".into());
                        }
                        nest = Some(s.clone());
                    }
                    "@index" => {
                        if let JVal::Str(s) = tv {
                            index = Some(s.clone());
                        }
                    }
                    "@direction" => {
                        direction = Some(match tv {
                            JVal::Null => None,
                            JVal::Str(s) if matches!(s.as_str(), "rtl" | "ltr") => Some(s.clone()),
                            _ => return Err("invalid base direction".into()),
                        });
                    }
                    "@language" => {
                        language = Some(match tv {
                            JVal::Null => None,
                            JVal::Str(s) => Some(s.to_lowercase()),
                            _ => return Err(format!("invalid language mapping: {term}")),
                        })
                    }
                    "@context" => {
                        scoped_ctx = Some(tv.clone());
                    }
                    _ => {}
                }
            }
            if reverse
                || (saw_id
                    && !tpairs
                        .iter()
                        .any(|(k, v)| k == "@id" && matches!(v, JVal::Null)))
            {
                check_mapping(iri.as_deref(), term, reverse)?;
            }
            if containers.iter().any(|c| {
                !matches!(
                    c.as_str(),
                    "@list" | "@set" | "@graph" | "@id" | "@language" | "@type" | "@index"
                )
            }) || (containers.len() > 1 && containers.iter().any(|c| c == "@list"))
            {
                return Err(format!("invalid container mapping: {term}"));
            }
            if containers.iter().any(|c| c == "@type") {
                match type_mapping.as_deref() {
                    None => type_mapping = Some("@id".to_string()),
                    Some("@id" | "@vocab") => (),
                    _ => return Err(format!("invalid type mapping: {term}")),
                }
            }
            // JSON-LD 1.1 §4.2.2 steps 14–18. Only the prefix can be a dependency.
            if !reverse && !saw_id {
                if let Some((prefix, suffix)) = compact_iri_parts(term) {
                    create_term_definition(
                        ctx,
                        local,
                        prefix,
                        block_protected,
                        override_protected,
                        defined,
                    )?;
                    iri = Some(match ctx.terms.get(prefix).and_then(|d| d.iri.as_deref()) {
                        Some(base) => format!("{base}{suffix}"),
                        None => term.to_string(),
                    });
                } else if term.find(':').is_some_and(|i| i > 0) {
                    iri = Some(term.to_string());
                } else if let Some(vocab) = &ctx.vocab {
                    iri = Some(format!("{vocab}{term}"));
                } else {
                    return Err(format!("invalid IRI mapping: {term}"));
                }
            }
            if prefix_flag.is_some()
                && (term.contains([':', '/'])
                    || (prefix_flag == Some(true) && iri.as_deref().is_some_and(is_keyword)))
            {
                return Err(format!("invalid term definition: {term}"));
            }
            let def = TermDef {
                iri,
                prefix: prefix_flag.unwrap_or(false),
                type_mapping,
                containers,
                reverse,
                protected: term_protected,
                nest,
                local_context: scoped_ctx,
                index,
                direction,
                language,
            };
            insert_term(ctx, term, def, override_protected)?;
        }
        _ => return Err(format!("invalid term definition: {term}")),
    }
    defined.insert(term.to_string(), true);

    // §4.2.2 step 14.2.4. Check the spelling independently of the new mapping.
    let explicit = match val {
        JVal::Str(_) => true,
        JVal::Obj(fields) => fields
            .iter()
            .any(|(k, v)| k == "@id" && matches!(v, JVal::Str(s) if s != term)),
        _ => false,
    };
    if explicit && term.contains('/') && !term.find(':').is_some_and(|i| i > 0) {
        let expected = ctx.vocab.as_ref().map(|v| format!("{v}{term}"));
        if expected.is_none() || ctx.terms[term].iri != expected {
            return Err(format!("invalid IRI mapping: {term}"));
        }
    }
    if explicit
        && term
            .split_once(':')
            .is_some_and(|(p, s)| !p.is_empty() && !s.is_empty())
    {
        let mut expected = term.to_string();
        if let Some((prefix, suffix)) = compact_iri_parts(term) {
            create_term_definition(
                ctx,
                local,
                prefix,
                block_protected,
                override_protected,
                defined,
            )?;
            if let Some(base) = ctx
                .terms
                .get(prefix)
                .filter(|d| d.prefix)
                .and_then(|d| d.iri.as_deref())
            {
                expected = format!("{base}{suffix}");
            }
        }
        if ctx.terms[term].iri.as_deref() != Some(expected.as_str()) {
            return Err(format!("invalid IRI mapping: {term}"));
        }
    }

    Ok(())
}

fn process_context(
    base_ctx: &ActiveContext,
    local: &JVal,
    override_protected: bool,
) -> Result<ActiveContext, String> {
    process_context_inner(base_ctx, local, override_protected, true, true)
}

fn process_context_inner(
    base_ctx: &ActiveContext,
    local: &JVal,
    override_protected: bool,
    validate_scoped: bool,
    propagate: bool,
) -> Result<ActiveContext, String> {
    let propagate = match local {
        JVal::Obj(pairs) => pairs
            .iter()
            .find_map(|(k, v)| match v {
                JVal::Bool(b) if k == "@propagate" => Some(*b),
                _ => None,
            })
            .unwrap_or(propagate),
        _ => propagate,
    };
    let mut ctx = base_ctx.clone();
    if !propagate && ctx.previous.is_none() {
        ctx.previous = Some(Arc::new(base_ctx.clone()));
    }
    let entries: Vec<&JVal> = match local {
        JVal::Arr(arr) => arr.iter().collect(),
        other => vec![other],
    };
    for entry in entries {
        match entry {
            JVal::Null => {
                if !override_protected && ctx.terms.values().any(|t| t.protected) {
                    return Err("invalid context nullification: protected terms exist".into());
                }
                ctx = ActiveContext::default();
                if !propagate {
                    ctx.previous = Some(Arc::new(base_ctx.clone()));
                }
            }
            JVal::Str(url) => {
                if is_w3c_rc_url(url) {
                    apply_w3c_recommended_context(&mut ctx, false)?;
                } else if url == "https://jcube.dev/contexts/measure-v1.jsonld" {
                    apply_jcube_measure_context(&mut ctx)?;
                } else {
                    return Err(format!(
                        "loading remote context failed: offline kernel cannot fetch {url}"
                    ));
                }
            }
            JVal::Obj(pairs) => {
                let block_protected = pairs
                    .iter()
                    .any(|(k, v)| k == "@protected" && matches!(v, JVal::Bool(true)));
                // @vocab is resolved using the new base even if @base follows it.
                if let Some((_, base)) = pairs.iter().find(|(k, _)| k == "@base") {
                    ctx.base = match base {
                        JVal::Null => None,
                        JVal::Str(s) => Some(
                            ctx.base
                                .as_ref()
                                .map_or_else(|| s.clone(), |b| resolve_relative_iri(b, s)),
                        ),
                        _ => return Err("invalid base IRI".into()),
                    };
                }
                for (k, v) in pairs {
                    match k.as_str() {
                        "@import" => match v {
                            JVal::Str(url) => {
                                return Err(format!(
                                "loading remote context failed: offline kernel cannot import {url}"
                            ))
                            }
                            _ => return Err("invalid @import value".into()),
                        },
                        "@direction"
                            if !matches!(v, JVal::Null)
                                && !matches!(v,JVal::Str(s) if matches!(s.as_str(),"ltr"|"rtl")) =>
                        {
                            return Err("invalid base direction".into())
                        }
                        "@propagate" if !matches!(v, JVal::Bool(_)) => {
                            return Err("invalid @propagate value".into())
                        }
                        "@vocab" => match v {
                            JVal::Null => ctx.vocab = None,
                            JVal::Str(s) => {
                                ctx.vocab = expand_iri_ctx(s, &ctx, true, true);
                            }
                            _ => return Err("invalid vocab mapping".into()),
                        },
                        "@language" => {
                            ctx.language = match v {
                                JVal::Str(s) => Some(s.to_lowercase()),
                                JVal::Null => None,
                                _ => return Err("invalid default language".into()),
                            }
                        }
                        "@version" => match v {
                            JVal::Num(n) if n == "1.1" => {}
                            _ => return Err("invalid @version value".into()),
                        },
                        _ => {}
                    }
                }
                // Index once for recursive lookups, retaining the first match and source order.
                let mut local = HashMap::with_capacity(pairs.len());
                for (key, value) in pairs {
                    local.entry(key.as_str()).or_insert(value);
                }
                let mut defined: HashMap<String, bool> = HashMap::new();
                for (k, _) in pairs {
                    if k == "@type" {
                        let JVal::Obj(fields) = local["@type"] else {
                            return Err("keyword redefinition: @type".into());
                        };
                        let mut protected = block_protected;
                        let mut containers = Vec::new();
                        if fields.is_empty() {
                            return Err("keyword redefinition: @type".into());
                        }
                        for (key, value) in fields {
                            match (key.as_str(), value) {
                                ("@container", JVal::Str(v)) if v == "@set" => {
                                    containers.push(v.clone())
                                }
                                ("@protected", JVal::Bool(v)) => protected = *v,
                                _ => return Err("keyword redefinition: @type".into()),
                            }
                        }
                        let def = TermDef {
                            iri: Some(k.clone()),
                            prefix: false,
                            type_mapping: None,
                            containers,
                            reverse: false,
                            protected,
                            nest: None,
                            local_context: None,
                            language: None,
                            index: None,
                            direction: None,
                        };
                        insert_term(&mut ctx, k, def, override_protected)?;
                    } else if is_keyword(k) {
                        if !matches!(
                            k.as_str(),
                            "@base"
                                | "@direction"
                                | "@import"
                                | "@language"
                                | "@propagate"
                                | "@protected"
                                | "@version"
                                | "@vocab"
                        ) {
                            return Err(format!("keyword redefinition: {k}"));
                        }
                    } else {
                        create_term_definition(
                            &mut ctx,
                            &local,
                            k,
                            block_protected,
                            override_protected,
                            &mut defined,
                        )?;
                    }
                }
                // Validate references only once the local term table is complete.
                for (key, value) in pairs {
                    let (JVal::Obj(fields), Some(def)) = (value, ctx.terms.get(key)) else {
                        continue;
                    };
                    for (field, raw) in fields {
                        if field == "@index" {
                            let valid = matches!(raw,JVal::Str(index) if expand_iri_ctx(index,&ctx,true,false).as_deref().is_some_and(is_absolute_iri));
                            if !valid || !def.containers.iter().any(|c| c == "@index") {
                                return Err(format!("invalid term definition: {key}"));
                            }
                        }
                        if validate_scoped && field == "@context" {
                            process_context_inner(&ctx, raw, true, false, true)
                                .map_err(|_| format!("invalid scoped context: {key}"))?;
                        }
                    }
                }
            }
            _ => return Err("invalid local context".into()),
        }
    }
    Ok(ctx)
}

mod expansion;

pub fn parse_jsonld_to_ipc(text: &str) -> Result<Vec<u8>, String> {
    let mut jp = JsonParser {
        b: text.as_bytes(),
        i: 0,
    };
    let root = jp.parse_val(0)?;
    expansion::to_ipc(&root)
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

    #[test]
    fn jsonld_11_recommended_context_vocab_base_reverse_list_and_named_graph() {
        let jld = r#"{
          "@context": [
            "https://www.w3.org/2013/json-ld-context/rdfa11",
            {
              "@version": 1.1,
              "@base": "https://example.org/data/",
              "@vocab": "https://example.org/vocab#",
              "parentOf": { "@reverse": "childOf", "@type": "@id" },
              "items": { "@id": "https://example.org/vocab#items", "@container": "@list" },
              "labelMap": { "@id": "rdfs:label", "@container": "@language" }
            }
          ],
          "@id": "graphs/g1",
          "@graph": [
            {
              "@id": "nodes/alice",
              "@type": "foaf:Person",
              "name": "Alice \u0041\uD83D\uDE00",
              "parentOf": "nodes/bob",
              "items": ["x", "y"],
              "labelMap": { "en": "Alice", "pt": "Alicia" },
              "@nest": { "role": "analyst" },
              "@included": [{ "@id": "nodes/carol", "@type": "foaf:Person" }]
            }
          ]
        }"#;
        let ipc = parse_jsonld_to_ipc(jld).unwrap();
        let (_, batches) = read_ipc_batches(&ipc).unwrap();
        let b = &batches[0];
        let s = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        let p = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        let o = b.column(2).as_any().downcast_ref::<StringArray>().unwrap();
        let g = b.column(3).as_any().downcast_ref::<StringArray>().unwrap();

        let quads: Vec<(&str, &str, &str, &str)> = (0..b.num_rows())
            .map(|i| (s.value(i), p.value(i), o.value(i), g.value(i)))
            .collect();
        let graph = "https://example.org/data/graphs/g1";
        let alice = "https://example.org/data/nodes/alice";
        let bob = "https://example.org/data/nodes/bob";
        let carol = "https://example.org/data/nodes/carol";

        assert!(quads.contains(&(alice, RDF_TYPE, "http://xmlns.com/foaf/0.1/Person", graph)));
        assert!(quads.contains(&(
            alice,
            "https://example.org/vocab#name",
            "\"Alice A\u{1F600}\"",
            graph
        )));
        assert!(quads.contains(&(bob, "https://example.org/vocab#childOf", alice, graph)));
        assert!(quads.contains(&(
            alice,
            "https://example.org/vocab#role",
            "\"analyst\"",
            graph
        )));
        assert!(quads.contains(&(carol, RDF_TYPE, "http://xmlns.com/foaf/0.1/Person", graph)));
        assert!(quads.contains(&(
            alice,
            "http://www.w3.org/2000/01/rdf-schema#label",
            "\"Alice\"@en",
            graph
        )));
        assert!(quads
            .iter()
            .any(|(_, pr, ob, gr)| *pr == RDF_REST && *ob == RDF_NIL && *gr == graph));
    }

    #[test]
    fn jsonld_11_rejects_protected_term_redefinition_and_excessive_depth() {
        let bad_protected = r#"{
          "@context": [
            { "@protected": true, "ex": "https://example.org/a#" },
            { "ex": "https://example.org/b#" }
          ],
          "@id": "ex:x"
        }"#;
        let err = parse_jsonld_to_ipc(bad_protected).unwrap_err();
        assert!(err.contains("protected term redefinition"));

        let same_protected = r#"{
          "@context": [
            { "@protected": true, "ex": "https://example.org/a#" },
            { "ex": "https://example.org/a#" }
          ],
          "@id": "ex:x",
          "ex:p": "v"
        }"#;
        assert!(parse_jsonld_to_ipc(same_protected).is_ok());

        let too_deep = format!("{}{}", "[".repeat(140), "]".repeat(140));
        assert!(parse_jsonld_to_ipc(&too_deep).is_err());
    }

    fn jsonld_quads(text: &str) -> Vec<(String, String, String, String)> {
        let ipc = parse_jsonld_to_ipc(text).unwrap();
        let (_, batches) = read_ipc_batches(&ipc).unwrap();
        let b = &batches[0];
        let s = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        let p = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        let o = b.column(2).as_any().downcast_ref::<StringArray>().unwrap();
        let g = b.column(3).as_any().downcast_ref::<StringArray>().unwrap();
        (0..b.num_rows())
            .map(|i| {
                (
                    s.value(i).to_string(),
                    p.value(i).to_string(),
                    o.value(i).to_string(),
                    g.value(i).to_string(),
                )
            })
            .collect()
    }

    #[test]
    fn jsonld_keyword_aliases_preserve_id_and_type() {
        let quads = jsonld_quads(
            r#"{
              "@context": {"id": "@id", "type": "@type", "name": "https://example.org/name"},
              "id": "https://example.org/alice",
              "type": "https://example.org/Person",
              "name": "Alice"
            }"#,
        );
        assert!(quads.iter().any(|(s, p, o, _)| {
            s == "https://example.org/alice" && p == RDF_TYPE && o == "https://example.org/Person"
        }));
        assert!(quads.iter().any(|(s, p, o, _)| {
            s == "https://example.org/alice" && p == "https://example.org/name" && o == "\"Alice\""
        }));
    }

    #[test]
    fn jsonld_forward_prefix_references_are_order_independent() {
        let fwd = jsonld_quads(
            r#"{"@context": {"name": "ex:name", "ex": "https://example.org/"}, "@id": "https://example.org/s", "name": "Alice"}"#,
        );
        let rev = jsonld_quads(
            r#"{"@context": {"ex": "https://example.org/", "name": "ex:name"}, "@id": "https://example.org/s", "name": "Alice"}"#,
        );
        assert!(fwd
            .iter()
            .any(|(_, p, o, _)| p == "https://example.org/name" && o == "\"Alice\""));
        assert_eq!(
            fwd.iter().map(|(_, p, o, _)| (p, o)).collect::<Vec<_>>(),
            rev.iter().map(|(_, p, o, _)| (p, o)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn jsonld_graph_map_keeps_graph_identity_and_deduplicates_edges() {
        let quads = jsonld_quads(
            r#"{
          "@context":{"@vocab":"urn:v:","groups":{"@container":["@graph","@id"]}},
          "@id":"urn:s","groups":{"urn:g":[{"@id":"urn:a","p":1},{"@graph":{"@id":"urn:b","p":2}}]}
        }"#,
        );
        assert_eq!(quads.len(), 3);
        assert!(quads.iter().any(|(s, p, o, g)| s == "urn:s"
            && p == "urn:v:groups"
            && o == "urn:g"
            && g.is_empty()));
        assert_eq!(
            quads
                .iter()
                .filter(|(_, p, _, g)| p == "urn:v:p" && g == "urn:g")
                .count(),
            2
        );
    }

    #[test]
    fn jsonld_reference_resolution_preserves_query_and_fragment() {
        let base = "https://host/a/b/file?q=old#frag";
        for (relative, expected) in [
            ("../c", "https://host/a/c"),
            ("?q=../x", "https://host/a/b/file?q=../x"),
            ("#new", "https://host/a/b/file?q=old#new"),
            ("//other/a/../b", "https://other/b"),
            ("../../../../", "https://host/"),
        ] {
            assert_eq!(resolve_relative_iri(base, relative), expected);
        }
    }

    #[test]
    fn jsonld_implicit_iri_mapping() {
        let quads = jsonld_quads(
            r#"{"@context":{"@vocab":"https://example.org/","name":{"@container":"@set"}},"@id":"urn:s","name":"Alice"}"#,
        );
        assert_eq!(quads.len(), 1);
        assert_eq!(quads[0].1, "https://example.org/name");
        let err = parse_jsonld_to_ipc(r#"{"@context":{"name":{}}}"#).unwrap_err();
        assert!(err.starts_with("invalid IRI mapping"));
    }

    #[test]
    fn jsonld_cyclic_iri_mapping() {
        for terms in [
            r#""a":"b","b":{"@id":"a"}"#,
            r#""a":{"@type":"a"}"#,
            r#""a":{"@reverse":"a"}"#,
            r#""ex":"ex:name","ex:name":{}"#,
        ] {
            let doc = format!(r#"{{"@context":{{"@vocab":"https://example.org/",{terms}}}}}"#);
            let err = parse_jsonld_to_ipc(&doc).unwrap_err();
            assert!(err.starts_with("cyclic IRI mapping"), "{err}");
        }
    }

    #[test]
    fn jsonld_explicit_sets_and_literal_identity_are_preserved() {
        let sets = jsonld_quads(
            r#"{"@context": {"@vocab": "https://example.org/"}, "@id": "https://example.org/s", "tags": {"@set": ["x", "y"]}}"#,
        );
        assert!(sets
            .iter()
            .any(|(_, p, o, _)| p == "https://example.org/tags" && o == "\"x\""));
        assert!(sets
            .iter()
            .any(|(_, p, o, _)| p == "https://example.org/tags" && o == "\"y\""));

        let iri_literal = jsonld_quads(
            r#"{"@id": "https://example.org/s", "https://example.org/p": {"@value": "https://example.org/literal"}}"#,
        );
        assert!(iri_literal
            .iter()
            .any(|(_, _, o, _)| o == "\"https://example.org/literal\""));

        let lang = jsonld_quads(
            r#"{"@id": "https://example.org/s", "https://example.org/p": {"@value": "hello", "@language": "en"}}"#,
        );
        assert!(lang.iter().any(|(_, _, o, _)| o == "\"hello\"@en"));
    }
}
