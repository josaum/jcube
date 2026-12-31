//! Expand JSON-LD before issuing blank nodes. In particular an @id map or a
//! nested @nest can supply the identity of a node after its properties.
use super::{
    encode_quads, encode_rdf_literal, expand_iri_ctx, is_absolute_iri, is_keyword, json_literal,
    process_context, process_context_inner, resolve_alias_keyword, ActiveContext, JVal, TermDef,
    RDF_FIRST, RDF_NIL, RDF_REST, RDF_TYPE,
};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

type Fields = [(String, JVal)];
type Result<T> = std::result::Result<T, String>;

enum Item {
    Literal(String),
    List(Vec<Item>),
    Node(Node),
}

#[derive(Default)]
struct Node {
    id: Option<String>,
    types: Vec<String>,
    properties: Vec<(String, bool, Vec<Item>)>,
    graph: Option<Vec<Item>>,
    included: Vec<Item>,
    indexed: bool,
}

impl Node {
    fn graph_only(&self) -> bool {
        self.graph.is_some()
            && self.types.is_empty()
            && self.properties.is_empty()
            && self.included.is_empty()
    }
}

fn items(v: &JVal) -> &[JVal] {
    match v {
        JVal::Arr(a) => a,
        _ => std::slice::from_ref(v),
    }
}

fn field<'a>(fields: &'a Fields, ctx: &ActiveContext, key: &str) -> Option<&'a JVal> {
    fields
        .iter()
        .find(|(k, _)| resolve_alias_keyword(k, ctx) == key)
        .map(|(_, v)| v)
}

fn has(def: Option<&TermDef>, name: &str) -> bool {
    def.is_some_and(|d| d.containers.iter().any(|c| c == name))
}

fn scoped<'a>(ctx: &'a ActiveContext, def: Option<&TermDef>) -> Result<Cow<'a, ActiveContext>> {
    match def.and_then(|d| d.local_context.as_ref()) {
        Some(local) => Ok(Cow::Owned(process_context(ctx, local, true)?)),
        None => Ok(Cow::Borrowed(ctx)),
    }
}

fn scalar(v: &JVal, ctx: &ActiveContext, def: Option<&TermDef>) -> Result<Vec<Item>> {
    let dtype = def.and_then(|d| d.type_mapping.as_deref());
    let datatype = dtype.filter(|d| !is_keyword(d));
    let lexical = match v {
        JVal::Str(s) if matches!(dtype, Some("@id" | "@vocab")) => {
            let id = expand_iri_ctx(s, ctx, dtype == Some("@vocab"), true);
            return Ok(id
                .map(|id| {
                    Item::Node(Node {
                        id: Some(id),
                        ..Node::default()
                    })
                })
                .into_iter()
                .collect());
        }
        JVal::Str(s) | JVal::Num(s) => s.as_str(),
        JVal::Bool(true) => "true",
        JVal::Bool(false) => "false",
        JVal::Null => return Ok(vec![]),
        _ => return Err("invalid value object value".into()),
    };
    let lang = if matches!(v, JVal::Str(_)) && datatype.is_none() {
        def.and_then(|d| d.language.as_ref())
            .unwrap_or(&ctx.language)
            .as_deref()
    } else {
        None
    };
    Ok(vec![Item::Literal(encode_rdf_literal(
        lexical, lang, datatype,
    ))])
}

fn value_object(fields: &Fields, ctx: &ActiveContext) -> Result<Vec<Item>> {
    // Expand properties before discarding ignored terms or validating shape.
    // Never select the first alias occurrence before checking for collisions.
    let mut expanded = HashMap::new();
    let mut multiple_types = false;
    let mut type_shapes_valid = true;
    for (key, raw) in fields {
        if key == "@context" {
            continue;
        }
        let Some(prop) = expand_iri_ctx(key, ctx, true, false) else {
            continue;
        };
        if !is_keyword(&prop) && !prop.contains(':') {
            continue;
        }
        if prop == "@type" {
            type_shapes_valid &= items(raw).iter().all(|v| matches!(v, JVal::Str(_)));
        }
        if expanded.contains_key(&prop) && is_keyword(&prop) {
            match prop.as_str() {
                "@type" => multiple_types = true,
                "@included" => (),
                _ => return Err("colliding keywords".into()),
            }
        }
        expanded.insert(prop, raw);
    }
    let language = match expanded.get("@language") {
        Some(JVal::Str(s)) => Some(s.to_lowercase()),
        Some(_) => return Err("invalid language-tagged string".into()),
        None => None,
    };
    let direction = match expanded.get("@direction") {
        Some(JVal::Str(d)) if matches!(d.as_str(), "ltr" | "rtl") => true,
        Some(_) => return Err("invalid base direction".into()),
        None => false,
    };
    if expanded.keys().any(|key| {
        !matches!(
            key.as_str(),
            "@value" | "@index" | "@language" | "@direction" | "@type"
        )
    }) || (expanded.contains_key("@type") && (language.is_some() || direction))
    {
        return Err("invalid value object".into());
    }
    if expanded
        .get("@index")
        .is_some_and(|v| !matches!(v, JVal::Str(_)))
    {
        return Err("invalid @index value".into());
    }
    let value = expanded.get("@value").ok_or("invalid value object")?;
    if multiple_types {
        if !type_shapes_valid {
            return Err("invalid type value".into());
        }
        if matches!(value, JVal::Null) {
            return Ok(vec![]);
        }
        return Err("invalid typed value".into());
    }
    let datatype = match expanded.get("@type") {
        Some(JVal::Str(s)) => {
            let datatype = expand_iri_ctx(s, ctx, true, true);
            if !datatype
                .as_deref()
                .is_some_and(|t| t == "@json" || is_absolute_iri(t))
            {
                return Err("invalid typed value".into());
            }
            datatype
        }
        Some(_) => return Err("invalid typed value".into()),
        None => None,
    };
    if datatype.as_deref() == Some("@json") {
        return Ok(vec![Item::Literal(json_literal(value))]);
    }
    if matches!(value, JVal::Null) {
        return Ok(vec![]);
    }
    if language.is_some() && !matches!(value, JVal::Str(_)) {
        return Err("invalid language-tagged value".into());
    }
    let lexical = match value {
        JVal::Str(s) | JVal::Num(s) => s.as_str(),
        JVal::Bool(true) => "true",
        JVal::Bool(false) => "false",
        _ => return Err("invalid value object value".into()),
    };
    Ok(vec![Item::Literal(encode_rdf_literal(
        lexical,
        language.as_deref(),
        datatype.as_deref(),
    ))])
}

fn expand(ctx: &ActiveContext, property: &str, v: &JVal, from_map: bool) -> Result<Vec<Item>> {
    let def = ctx.terms.get(property);
    let free = matches!(property, "" | "@graph");
    let fields = match v {
        JVal::Null => return Ok(vec![]),
        JVal::Arr(a) => {
            let mut out = vec![];
            for child in a {
                let values = expand(ctx, property, child, from_map)?;
                if has(def, "@list") && matches!(child, JVal::Arr(_)) {
                    out.push(Item::List(values));
                } else {
                    out.extend(values);
                }
            }
            return Ok(out);
        }
        JVal::Obj(fields) => fields,
        _ if free => return Ok(vec![]),
        _ => {
            let scope = scoped(ctx, def)?;
            return scalar(v, &scope, scope.terms.get(property));
        }
    };

    // A node boundary ends a non-propagating scope. References and value
    // objects retain it. Apply the property's own context after reversion.
    let revert = !from_map
        && ctx.previous.is_some()
        && field(fields, ctx, "@value").is_none()
        && !(fields.len() == 1 && field(fields, ctx, "@id").is_some());
    let base = if revert {
        ctx.previous.as_deref().unwrap_or(ctx)
    } else {
        ctx
    };
    let mut local = scoped(base, def)?;
    if let Some((_, c)) = fields.iter().find(|(k, _)| k == "@context") {
        local = Cow::Owned(process_context(&local, c, false)?);
    }
    if property == "@reverse"
        && fields
            .iter()
            .any(|(k, _)| k != "@context" && is_keyword(resolve_alias_keyword(k, &local)))
    {
        return Err("invalid reverse property map".into());
    }
    if field(fields, &local, "@value").is_some() {
        let result = value_object(fields, &local)?;
        return Ok(if free { vec![] } else { result });
    }
    let mut scope = Cow::Borrowed(local.as_ref());
    let mut type_fields: Vec<_> = fields
        .iter()
        .filter(|(k, _)| resolve_alias_keyword(k, &local) == "@type")
        .collect();
    type_fields.sort_by_key(|(k, _)| k);
    for (_, types) in type_fields {
        let mut names: Vec<_> = items(types)
            .iter()
            .filter_map(|t| if let JVal::Str(s) = t { Some(s) } else { None })
            .collect();
        names.sort();
        for name in names {
            if let Some(c) = local.terms.get(name).and_then(|d| d.local_context.as_ref()) {
                scope = Cow::Owned(process_context_inner(&scope, c, false, true, false)?);
            }
        }
    }
    for keyword in ["@set", "@list"] {
        if let Some(raw) = field(fields, &scope, keyword) {
            if fields.iter().any(|(k, _)| {
                let name = resolve_alias_keyword(k, &scope);
                name != keyword
                    && name != "@index"
                    && name != "@context"
                    && (is_keyword(name)
                        || expand_iri_ctx(k, &scope, true, false).is_some_and(|s| s.contains(':')))
            }) {
                return Err("invalid set or list object".into());
            }
            if field(fields, &scope, "@index").is_some_and(|v| !matches!(v, JVal::Str(_))) {
                return Err("invalid @index value".into());
            }
            if keyword == "@set" {
                return expand(&scope, property, raw, false);
            }
            if free {
                return Ok(vec![]);
            }
            return Ok(vec![Item::List(expand(&scope, property, raw, false)?)]);
        }
    }
    if field(fields, &scope, "@language").is_some_and(|v| !matches!(v, JVal::Str(_))) {
        return Err("invalid language-tagged string".into());
    }
    if field(fields, &scope, "@direction")
        .is_some_and(|v| !matches!(v, JVal::Str(d) if matches!(d.as_str(), "ltr" | "rtl")))
    {
        return Err("invalid base direction".into());
    }
    if field(fields, &scope, "@language").is_some()
        && fields
            .iter()
            .all(|(k, _)| matches!(resolve_alias_keyword(k, &scope), "@context" | "@language"))
    {
        return Ok(vec![]);
    }
    let mut node = Node::default();
    collect(&mut node, fields, &scope, &local, property == "@reverse")?;
    Ok(vec![Item::Node(node)])
}

fn collect(
    node: &mut Node,
    fields: &Fields,
    ctx: &ActiveContext,
    local: &ActiveContext,
    reverse: bool,
) -> Result<()> {
    let mut nests = vec![];
    for (key, raw) in fields {
        if key == "@context" {
            continue;
        }
        let Some(prop) = expand_iri_ctx(key, ctx, true, false) else {
            continue;
        };
        if reverse && is_keyword(&prop) {
            return Err("invalid reverse property map".into());
        }
        match prop.as_str() {
            "@id" => {
                if node.id.is_some() {
                    return Err("colliding keywords".into());
                }
                let JVal::Str(id) = raw else {
                    return Err("invalid @id value".into());
                };
                node.id = expand_iri_ctx(id, ctx, false, true);
            }
            "@type" => {
                for t in items(raw) {
                    let JVal::Str(t) = t else {
                        return Err("invalid type value".into());
                    };
                    if let Some(iri) = expand_iri_ctx(t, local, true, true) {
                        node.types.push(iri);
                    }
                }
            }
            "@graph" => node.graph = Some(expand(ctx, "@graph", raw, false)?),
            "@included" => {
                let inc = expand(ctx, "@included", raw, false)?;
                if inc.iter().any(|i| !matches!(i, Item::Node(_))) {
                    return Err("invalid @included value".into());
                }
                node.included.extend(inc);
            }
            "@index" => {
                if !matches!(raw, JVal::Str(_)) {
                    return Err("invalid @index value".into());
                }
                node.indexed = true;
            }
            "@nest" => nests.push((key, raw)),
            "@reverse" => {
                if !matches!(raw, JVal::Obj(_)) {
                    return Err("invalid @reverse value".into());
                }
                for item in expand(ctx, "@reverse", raw, false)? {
                    if let Item::Node(mut reversed) = item {
                        node.properties.append(&mut reversed.properties);
                    }
                }
            }
            _ if prop.contains(':') => {
                let def = ctx.terms.get(key);
                let rev = def.is_some_and(|d| d.reverse);
                let values = property_values(ctx, key, raw, def)?;
                if (rev || reverse) && values.iter().any(|v| !matches!(v, Item::Node(_))) {
                    return Err("invalid reverse property value".into());
                }
                node.properties.push((prop, reverse ^ rev, values));
            }
            _ => (),
        }
    }
    for (key, raw) in nests {
        let scope = scoped(ctx, ctx.terms.get(key))?;
        for v in items(raw) {
            let JVal::Obj(nested) = v else {
                return Err("invalid @nest value".into());
            };
            if field(nested, &scope, "@value").is_some() {
                return Err("invalid @nest value".into());
            }
            collect(node, nested, &scope, local, false)?;
        }
    }
    Ok(())
}

fn property_values(
    ctx: &ActiveContext,
    key: &str,
    raw: &JVal,
    def: Option<&TermDef>,
) -> Result<Vec<Item>> {
    if def.and_then(|d| d.type_mapping.as_deref()) == Some("@json") {
        return Ok(vec![Item::Literal(json_literal(raw))]);
    }
    if let JVal::Obj(entries) = raw {
        if has(def, "@language") {
            let mut out = vec![];
            for (k, values) in entries {
                let language = (resolve_alias_keyword(k, ctx) != "@none").then(|| k.to_lowercase());
                for value in items(values) {
                    match value {
                        JVal::Null => (),
                        JVal::Str(s) => out.push(Item::Literal(encode_rdf_literal(
                            s,
                            language.as_deref(),
                            None,
                        ))),
                        _ => return Err("invalid language map value".into()),
                    }
                }
            }
            return Ok(out);
        }
        if let Some(def) = def {
            if ["@index", "@id", "@type"].iter().any(|c| has(Some(def), c)) {
                return expand_map(ctx, key, def, entries);
            }
        }
    }
    let values = expand(ctx, key, raw, false)?;
    if has(def, "@list") {
        // A dropped value has no edge. An explicitly empty array still denotes rdf:nil.
        match raw {
            JVal::Null => return Ok(vec![]),
            JVal::Obj(_) if matches!(values.as_slice(), [Item::List(_)]) => return Ok(values),
            JVal::Obj(fields) if values.is_empty() && field(fields, ctx, "@set").is_none() => {
                return Ok(vec![]);
            }
            _ => return Ok(vec![Item::List(values)]),
        }
    }
    if has(def, "@graph") && !has(def, "@index") && !has(def, "@id") {
        return Ok(values.into_iter().map(graph_node).collect());
    }
    Ok(values)
}

fn graph_node(item: Item) -> Item {
    Item::Node(Node {
        graph: Some(vec![item]),
        ..Node::default()
    })
}

fn expand_map(
    ctx: &ActiveContext,
    key: &str,
    def: &TermDef,
    entries: &Fields,
) -> Result<Vec<Item>> {
    let mut out = vec![];
    let by_id = has(Some(def), "@id");
    let by_type = has(Some(def), "@type");
    let base = if by_id || by_type {
        ctx.previous.as_deref().unwrap_or(ctx)
    } else {
        ctx
    };
    for (index, raw) in entries {
        let mut scope = Cow::Borrowed(base);
        if by_type {
            if let Some(c) = base.terms.get(index).and_then(|t| t.local_context.as_ref()) {
                scope = Cow::Owned(process_context_inner(base, c, false, true, false)?);
            }
        }
        let expanded = expand_iri_ctx(index, ctx, true, true);
        for mut item in expand(&scope, key, raw, true)? {
            if has(Some(def), "@graph") && !matches!(&item, Item::Node(n) if n.graph_only()) {
                item = graph_node(item);
            }
            if expanded.as_deref() != Some("@none") {
                if let Item::Node(node) = &mut item {
                    if by_id && node.id.is_none() {
                        node.id = expand_iri_ctx(index, ctx, false, true);
                    } else if by_type {
                        if let Some(t) = &expanded {
                            node.types.insert(0, t.clone());
                        }
                    } else if let Some(property) = &def.index {
                        if let Some(p) = expand_iri_ctx(property, ctx, true, false) {
                            let vals =
                                scalar(&JVal::Str(index.clone()), ctx, ctx.terms.get(property))?;
                            node.properties.insert(0, (p, false, vals));
                        }
                    } else if !by_id {
                        node.indexed = true;
                    }
                } else if def.index.is_some() {
                    return Err("invalid value object".into());
                } else if by_type {
                    return Err("invalid type mapping".into());
                }
            }
            out.push(item);
        }
    }
    Ok(out)
}

#[derive(Default)]
struct Dataset {
    seq: usize,
    labels: HashMap<String, String>,
    quads: Vec<(String, String, String, String)>,
}

impl Dataset {
    fn fresh(&mut self) -> String {
        self.seq += 1;
        format!("_:b{}", self.seq)
    }
    fn identity(&mut self, iri: String) -> String {
        if !iri.starts_with("_:") {
            return iri;
        }
        if let Some(id) = self.labels.get(&iri) {
            return id.clone();
        }
        let id = self.fresh();
        self.labels.insert(iri, id.clone());
        id
    }
    fn object(&mut self, item: Item, graph: &str) -> String {
        match item {
            Item::Node(node) => self.node(node, graph),
            Item::Literal(v) => v,
            Item::List(items) => {
                if items.is_empty() {
                    return RDF_NIL.into();
                }
                let head = self.fresh();
                let mut cur = head.clone();
                let count = items.len();
                for (pos, value) in items.into_iter().enumerate() {
                    let obj = self.object(value, graph);
                    let next = if pos + 1 == count {
                        RDF_NIL.into()
                    } else {
                        self.fresh()
                    };
                    self.quads
                        .push((cur.clone(), RDF_FIRST.into(), obj, graph.into()));
                    self.quads
                        .push((cur, RDF_REST.into(), next.clone(), graph.into()));
                    cur = next;
                }
                head
            }
        }
    }
    fn nodes(&mut self, items: Vec<Item>, graph: &str) {
        for item in items {
            if let Item::Node(n) = item {
                self.node(n, graph);
            }
        }
    }
    fn node(&mut self, node: Node, graph: &str) -> String {
        let subject = match node.id {
            Some(id) => self.identity(id),
            None => self.fresh(),
        };
        for t in node.types {
            let ty = self.identity(t);
            self.quads
                .push((subject.clone(), RDF_TYPE.into(), ty, graph.into()));
        }
        self.nodes(node.included, graph);
        if let Some(children) = node.graph {
            self.nodes(children, &subject);
        }
        for (predicate, reverse, values) in node.properties {
            for item in values {
                let obj = self.object(item, graph);
                let (s, o) = if reverse {
                    (obj, subject.clone())
                } else {
                    (subject.clone(), obj)
                };
                self.quads.push((s, predicate.clone(), o, graph.into()));
            }
        }
        subject
    }
}

pub(super) fn to_ipc(root: &JVal) -> Result<Vec<u8>> {
    let mut nodes = expand(&ActiveContext::default(), "", root, false)?;
    // Only a single top-level graph wrapper denotes the default graph.
    if let (JVal::Obj(_), [Item::Node(n)]) = (root, nodes.as_mut_slice()) {
        if n.graph_only() && n.id.is_none() && !n.indexed {
            nodes = n.graph.take().unwrap_or_default();
        }
    }
    let mut dataset = Dataset::default();
    dataset.nodes(nodes, "");
    // Deduplicate complete quads, never members of the ordered RDF list.
    let mut seen = HashSet::with_capacity(dataset.quads.len());
    let unique: Vec<bool> = dataset.quads.iter().map(|row| seen.insert(row)).collect();
    drop(seen);
    let mut subjects = Vec::new();
    let mut predicates = Vec::new();
    let mut objects = Vec::new();
    let mut graphs = Vec::new();
    for (row, keep) in dataset.quads.into_iter().zip(unique) {
        if keep {
            subjects.push(row.0);
            predicates.push(row.1);
            objects.push(row.2);
            graphs.push(row.3);
        }
    }
    encode_quads(subjects, predicates, objects, graphs)
}
