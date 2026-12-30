//! Incremental matcher for ATEM tool calls:
//!
//! ```text
//! <atem:function_calls>
//! <atem:invoke name="TOOL">
//! <atem:parameter name="P">value</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls>
//! ```
//!
//! Values are written the way the parser in `tokenizer` reads them back: text parameters verbatim,
//! everything else as JSON. The reply may end only once the call is closed, so a tool call can
//! never be cut off in the middle of a parameter.

use crate::json_fsm::JsonFsm;
use crate::json_schema::{CompiledSchema, SchemaOptions, StrRange, StrSet};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const CALLS_OPEN: &[u8] = b"<atem:function_calls>";
const CALLS_CLOSE: &[u8] = b"</atem:function_calls>";
const INVOKE_CLOSE: &[u8] = b"</atem:invoke>";
const PARAM_OPEN: &[u8] = b"<atem:parameter name=\"";
const PARAM_CLOSE: &[u8] = b"</atem:parameter>";

/// The set of JSON types a schema allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TypeSet(u8);

impl TypeSet {
    pub const NULL: Self = Self(1);
    pub const STRING: Self = Self(2);
    const BOOLEAN: Self = Self(4);
    const NUMBER: Self = Self(8);
    const ARRAY: Self = Self(16);
    const OBJECT: Self = Self(32);
    pub const ALL: Self = Self(63);
    const NONE: Self = Self(0);

    pub fn has(self, o: Self) -> bool {
        self.0 & o.0 != 0
    }
    pub fn or(self, o: Self) -> Self {
        Self(self.0 | o.0)
    }
    fn of_name(t: &str) -> Self {
        match t {
            "null" => Self::NULL,
            "string" => Self::STRING,
            "boolean" => Self::BOOLEAN,
            "integer" | "number" => Self::NUMBER,
            "array" => Self::ARRAY,
            "object" => Self::OBJECT,
            _ => Self::ALL,
        }
    }
    fn of_value(v: &Value) -> Self {
        match v {
            Value::Null => Self::NULL,
            Value::String(_) => Self::STRING,
            Value::Bool(_) => Self::BOOLEAN,
            Value::Number(_) => Self::NUMBER,
            Value::Array(_) => Self::ARRAY,
            Value::Object(_) => Self::OBJECT,
        }
    }
    fn names(self) -> Vec<&'static str> {
        [
            (Self::NULL, "null"),
            (Self::STRING, "string"),
            (Self::BOOLEAN, "boolean"),
            (Self::NUMBER, "number"),
            (Self::ARRAY, "array"),
            (Self::OBJECT, "object"),
        ]
        .into_iter()
        .filter(|(t, _)| self.has(*t))
        .map(|(_, n)| n)
        .collect()
    }
}

fn follow_refs<'a>(doc: &'a Value, mut schema: &'a Value) -> &'a Value {
    for _ in 0..32 {
        let Some(ptr) = schema.get("$ref").and_then(Value::as_str).and_then(|r| r.strip_prefix('#')) else {
            break;
        };
        match doc.pointer(ptr) {
            Some(t) => schema = t,
            None => break,
        }
    }
    schema
}

/// JSON types that `schema` (inside `doc`) can produce, or `ALL` if it doesn't say.
pub(crate) fn schema_types(doc: &Value, schema: &Value) -> TypeSet {
    fn go(doc: &Value, schema: &Value, depth: usize) -> TypeSet {
        if depth > 16 {
            return TypeSet::ALL;
        }
        let s = follow_refs(doc, schema);
        let mut out = match s.get("type") {
            Some(Value::String(t)) => TypeSet::of_name(t),
            Some(Value::Array(ts)) => ts
                .iter()
                .filter_map(Value::as_str)
                .fold(TypeSet::NONE, |acc, t| acc.or(TypeSet::of_name(t))),
            _ => TypeSet::ALL,
        };
        if let Some(c) = s.get("const") {
            out.0 &= TypeSet::of_value(c).0;
        }
        let union = |vals: &[Value], f: &dyn Fn(&Value) -> TypeSet| {
            vals.iter().fold(TypeSet::NONE, |acc, v| acc.or(f(v)))
        };
        if let Some(vals) = s.get("enum").and_then(Value::as_array) {
            out.0 &= union(vals, &TypeSet::of_value).0;
        }
        for kw in ["anyOf", "oneOf"] {
            if let Some(alts) = s.get(kw).and_then(Value::as_array) {
                out.0 &= union(alts, &|v| go(doc, v, depth + 1)).0;
            }
        }
        for part in s.get("allOf").and_then(Value::as_array).into_iter().flatten() {
            out.0 &= go(doc, part, depth + 1).0;
        }
        if out == TypeSet::NONE {
            TypeSet::ALL
        } else {
            out
        }
    }
    go(doc, schema, 0)
}

/// The complete list of values `schema` allows, as they are written in a tool call.
fn text_choices(doc: &Value, schema: &Value, depth: usize) -> Option<Vec<String>> {
    if depth > 16 {
        return None;
    }
    let s = follow_refs(doc, schema);
    let raw = |v: &Value| match v {
        Value::String(t) => t.clone(),
        other => other.to_string(),
    };
    // `type` next to the list can rule out some of its values.
    let types = s.get("type").map_or(TypeSet::ALL, |t| schema_types(doc, &serde_json::json!({ "type": t })));
    let of_type = |v: &&Value| types.0 & TypeSet::of_value(v).0 != 0;
    if let Some(c) = s.get("const") {
        return Some(vec![raw(c)]);
    }
    if let Some(vals) = s.get("enum").and_then(Value::as_array) {
        let vals: Vec<String> = vals.iter().filter(of_type).map(raw).collect();
        if !vals.is_empty() {
            return Some(vals);
        }
    }
    if s.get("type").and_then(Value::as_str) == Some("null") {
        return Some(vec!["null".to_string()]);
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(alts) = s.get(kw).and_then(Value::as_array).filter(|v| !v.is_empty()) {
            let lists: Option<Vec<_>> = alts.iter().map(|a| text_choices(doc, a, depth + 1)).collect();
            return lists.map(|l| l.concat());
        }
    }
    None
}

#[derive(Debug, Clone)]
enum ParamRule {
    /// Free text up to the closing tag.
    Text,
    /// One of a fixed list. Each entry includes the closing tag, so `low` and `low power` are both
    /// reachable, and nothing can follow a finished choice.
    Choice(Arc<StrSet>),
    Json(Arc<CompiledSchema>),
}

impl ParamRule {
    fn new(doc: &Value, schema: &Value) -> Self {
        let types = schema_types(doc, schema);
        if types.has(TypeSet::STRING) {
            return match text_choices(doc, schema, 0) {
                Some(list) if !list.iter().any(|c| c.contains("</atem:")) => {
                    Self::Choice(Arc::new(StrSet::new(list.into_iter().map(|c| {
                        let mut text = c.into_bytes();
                        text.extend_from_slice(PARAM_CLOSE);
                        text
                    }))))
                }
                _ => Self::Text,
            };
        }
        // Tool schemas in the wild use far more of JSON Schema than can be enforced. Enforce what we
        // can, and at the very least the declared types.
        let opts = SchemaOptions { closed_by_default: true, lenient: true };
        let compiled = CompiledSchema::compile_within(doc, schema, opts)
            .or_else(|_| CompiledSchema::compile(&json!({ "type": types.names() })));
        compiled.map_or(Self::Text, Self::Json)
    }
}

/// Parameter rules for one tool.
#[derive(Debug, Clone)]
pub struct ToolParamSchema {
    /// `<atem:invoke name="TOOL">`
    invoke_open: Vec<u8>,
    params: BTreeMap<Vec<u8>, ParamRule>,
    required: BTreeSet<Vec<u8>>,
    /// Rule for undeclared parameters; `None` forbids them.
    additional: Option<ParamRule>,
}

impl ToolParamSchema {
    /// Compile an OpenAI tool definition into `(name, rules)`.
    pub fn from_tool_json(tool: &Value) -> Option<(String, Arc<Self>)> {
        let f = tool.get("function").unwrap_or(tool);
        let name = f.get("name").and_then(Value::as_str)?.to_string();
        let doc = f.get("parameters").unwrap_or(&Value::Null);
        let root = follow_refs(doc, doc);

        let mut params = BTreeMap::new();
        for (k, v) in root.get("properties").and_then(Value::as_object).into_iter().flatten() {
            params.insert(k.clone().into_bytes(), ParamRule::new(doc, v));
        }
        // Undeclared parameters are refused unless the tool opts in. This matches the prompt, which
        // tells the model `additionalProperties: false` whenever the tool doesn't mention it.
        let combined = ["anyOf", "oneOf", "allOf"].iter().any(|k| root.get(*k).is_some());
        let additional = match root.get("additionalProperties") {
            Some(Value::Bool(true)) => Some(ParamRule::Text),
            Some(Value::Object(o)) => Some(ParamRule::new(doc, &Value::Object(o.clone()))),
            Some(_) => None,
            None => combined.then_some(ParamRule::Text),
        };
        let mut required = BTreeSet::new();
        for r in root.get("required").and_then(Value::as_array).into_iter().flatten() {
            if let Some(r) = r.as_str() {
                let r = r.as_bytes().to_vec();
                params.entry(r.clone()).or_insert_with(|| additional.clone().unwrap_or(ParamRule::Text));
                required.insert(r);
            }
        }
        let invoke_open = format!("<atem:invoke name=\"{name}\">").into_bytes();
        Some((name, Arc::new(Self { invoke_open, params, required, additional })))
    }

    pub fn compile_tool_map(tools: &[Value]) -> BTreeMap<String, Arc<Self>> {
        tools.iter().filter_map(Self::from_tool_json).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Start,
    InCalls,
    InInvoke,
    AfterInvoke,
    Finished,
}

#[derive(Debug, Clone)]
enum ToolState {
    /// Between tags: whitespace, or `pos` bytes into the tags of `place()` selected by `mask`.
    Tags { place: Place, mask: u8, pos: u16 },
    /// Inside `name="..."`; `closed` once the quote has been read.
    Name { name: Vec<u8>, closed: bool },
    /// `tag` counts how much of the closing tag the latest bytes match.
    Text { name: Vec<u8>, tag: u8 },
    Choice { name: Vec<u8>, set: Arc<StrSet>, range: StrRange },
    Json { name: Vec<u8>, fsm: JsonFsm, tag: u8, closing: bool },
}

/// Incremental tool-call matcher; see the module docs.
#[derive(Debug, Clone)]
pub struct ToolCallFsm {
    schema: Arc<ToolParamSchema>,
    /// Parameters already given.
    seen: Arc<BTreeSet<Vec<u8>>>,
    /// The call is wrapped in `<atem:function_calls>`.
    wrapped: bool,
    state: ToolState,
}

/// Progress through `PARAM_CLOSE` after one more byte. `<` occurs only at its start, so a mismatch
/// can restart at most one byte in.
fn track_close(tag: u8, b: u8) -> u8 {
    if PARAM_CLOSE[usize::from(tag)] == b {
        tag + 1
    } else {
        u8::from(b == b'<')
    }
}

impl ToolCallFsm {
    pub fn new(schema: Arc<ToolParamSchema>) -> Self {
        Self {
            schema,
            seen: Arc::default(),
            wrapped: false,
            state: ToolState::Tags { place: Place::Start, mask: u8::MAX, pos: 0 },
        }
    }

    /// True once the call is closed, which is the only point where the reply may end.
    pub fn can_end(&self) -> bool {
        matches!(
            self.state,
            ToolState::Tags { place: Place::AfterInvoke | Place::Finished, pos: 0, .. }
        )
    }

    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        self.clone().advance_bytes(bytes)
    }

    /// 256-bit mask of legal next bytes.
    pub fn allowed_first_byte_mask(&self) -> [u64; 4] {
        if let ToolState::Json { fsm, closing: false, tag, .. } = &self.state {
            let mut mask = fsm.allowed_first_byte_mask();
            if fsm.is_complete() {
                mask[0] |= 1 << b'<';
            }
            if usize::from(*tag) + 1 == PARAM_CLOSE.len() {
                mask[0] &= !(1 << b'>');
            }
            return mask;
        }
        let mut mask = [0u64; 4];
        for b in 0u8..=255 {
            if self.can_accept_bytes(&[b]) {
                mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
        }
        mask
    }

    /// True inside free text, where any token without `<` is legal.
    pub fn in_free_text(&self) -> bool {
        matches!(self.state, ToolState::Text { tag: 0, .. })
    }

    /// True inside a free JSON string, where any plain-text token without `<` is legal.
    pub fn in_free_json_text(&self) -> bool {
        matches!(&self.state, ToolState::Json { fsm, tag: 0, closing: false, .. } if fsm.in_free_text())
    }

    /// Consume `bytes`. After a `false`, the matcher must not be used again.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.step(b))
    }

    fn required_done(&self) -> bool {
        self.schema.required.iter().all(|r| self.seen.contains(r))
    }

    fn param_available(&self) -> bool {
        self.schema.additional.is_some() || self.schema.params.keys().any(|k| !self.seen.contains(k))
    }

    /// Tags that may come next, and the place each one leads to.
    fn tags(&self, place: Place) -> [Option<(&[u8], Place)>; 2] {
        let invoke = Some((self.schema.invoke_open.as_slice(), Place::InInvoke));
        match place {
            Place::Start => [Some((CALLS_OPEN, Place::InCalls)), invoke],
            Place::InCalls => [invoke, None],
            Place::InInvoke => [
                self.param_available().then_some((PARAM_OPEN, Place::InInvoke)),
                self.required_done().then_some((INVOKE_CLOSE, Place::AfterInvoke)),
            ],
            Place::AfterInvoke => [self.wrapped.then_some((CALLS_CLOSE, Place::Finished)), None],
            Place::Finished => [None, None],
        }
    }

    fn enter(&mut self, place: Place) {
        self.state = ToolState::Tags { place, mask: u8::MAX, pos: 0 };
    }

    fn finish_param(&mut self, name: Vec<u8>) {
        Arc::make_mut(&mut self.seen).insert(name);
        self.enter(Place::InInvoke);
    }

    /// Whether a parameter name may start with `prefix` (or be exactly it, if `whole`).
    fn name_allowed(&self, prefix: &[u8], whole: bool) -> bool {
        let declared = if whole {
            self.schema.params.contains_key(prefix) && !self.seen.contains(prefix)
        } else {
            self.schema
                .params
                .range(prefix.to_vec()..)
                .take_while(|(k, _)| k.starts_with(prefix))
                .any(|(k, _)| !self.seen.contains(k))
        };
        declared || (self.schema.additional.is_some() && !(whole && (prefix.is_empty() || self.seen.contains(prefix))))
    }

    fn step(&mut self, b: u8) -> bool {
        let state = std::mem::replace(
            &mut self.state,
            ToolState::Tags { place: Place::Finished, mask: 0, pos: 0 },
        );
        match state {
            ToolState::Tags { place, mask, pos } => {
                if pos == 0 && matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.enter(place);
                    return true;
                }
                let mut next = 0u8;
                let mut done = None;
                for (i, tag) in self.tags(place).into_iter().enumerate() {
                    let Some((text, to)) = tag.filter(|_| mask >> i & 1 != 0) else { continue };
                    if text.get(usize::from(pos)) == Some(&b) {
                        next |= 1 << i;
                        if text.len() == usize::from(pos) + 1 {
                            done = Some((to, text.len() == PARAM_OPEN.len() && text == PARAM_OPEN));
                        }
                    }
                }
                match done {
                    Some((_, true)) => self.state = ToolState::Name { name: Vec::new(), closed: false },
                    Some((to, false)) => {
                        self.wrapped |= to == Place::InCalls;
                        self.enter(to);
                    }
                    None => self.state = ToolState::Tags { place, mask: next, pos: pos + 1 },
                }
                next != 0
            }
            ToolState::Name { mut name, closed } => {
                if closed {
                    if b != b'>' {
                        return false;
                    }
                    let rule = self.schema.params.get(&name).or(self.schema.additional.as_ref());
                    self.state = match rule {
                        Some(ParamRule::Text) => ToolState::Text { name, tag: 0 },
                        Some(ParamRule::Choice(set)) => {
                            ToolState::Choice { name, set: Arc::clone(set), range: set.full() }
                        }
                        Some(ParamRule::Json(schema)) => {
                            let fsm = JsonFsm::from_schema(Arc::clone(schema));
                            ToolState::Json { name, fsm, tag: 0, closing: false }
                        }
                        None => return false,
                    };
                    return true;
                }
                let ok = if b == b'"' {
                    self.name_allowed(&name, true)
                } else {
                    name.push(b);
                    b >= 0x20 && b != b'<' && b != b'>' && self.name_allowed(&name, false)
                };
                self.state = ToolState::Name { name, closed: b == b'"' };
                ok
            }
            ToolState::Text { name, tag } => {
                let tag = track_close(tag, b);
                if usize::from(tag) == PARAM_CLOSE.len() {
                    self.finish_param(name);
                } else {
                    self.state = ToolState::Text { name, tag };
                }
                true
            }
            ToolState::Choice { name, set, range } => {
                let range = set.narrow(range, b);
                if set.exact(range).is_some() {
                    self.finish_param(name);
                } else {
                    self.state = ToolState::Choice { name, set, range };
                }
                !range.is_empty()
            }
            ToolState::Json { name, mut fsm, tag, closing } => {
                if closing || (b == b'<' && fsm.is_complete()) {
                    let at = if closing { usize::from(tag) } else { 0 };
                    if PARAM_CLOSE[at] != b {
                        return false;
                    }
                    if at + 1 == PARAM_CLOSE.len() {
                        self.finish_param(name);
                    } else {
                        self.state = ToolState::Json { name, fsm, tag: at as u8 + 1, closing: true };
                    }
                    return true;
                }
                // The parser ends the value at the first closing tag, so a JSON string must not
                // contain one. (The model can still write `<\/atem:parameter>`.)
                let tag = track_close(tag, b);
                if usize::from(tag) == PARAM_CLOSE.len() || !fsm.step(b) {
                    return false;
                }
                self.state = ToolState::Json { name, fsm, tag, closing: false };
                true
            }
        }
    }
}

/// `properties` of a tool's parameters, following a top-level `$ref`.
pub(crate) fn tool_properties(params: &Value) -> Option<&Map<String, Value>> {
    follow_refs(params, params).get("properties").and_then(Value::as_object)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fsm(params: Value) -> ToolCallFsm {
        let tool = json!({ "type": "function", "function": { "name": "t", "parameters": params } });
        ToolCallFsm::new(ToolParamSchema::from_tool_json(&tool).unwrap().1)
    }

    #[test]
    fn listed_values_of_another_type_are_left_out() {
        let one = |schema: Value, value: &str| call(json!({"type": "object", "properties": {"p": schema}}), &[("p", value)]);
        let mixed = json!({"type": "string", "enum": ["a", 1, null]});
        assert!(one(mixed.clone(), "a") && !one(mixed.clone(), "1") && !one(mixed, "null"));
        let either = json!({"type": ["string", "null"], "enum": ["a", null, 1]});
        assert!(one(either.clone(), "a") && one(either.clone(), "null") && !one(either, "1"));
        assert!(one(json!({"enum": ["a", 1]}), "1"));
        // A list without any value of its type says nothing useful.
        assert!(one(json!({"type": "string", "enum": [1]}), "anything"));
    }

    /// Whether a whole call with these raw parameters is accepted and may end.
    fn call(params: Value, given: &[(&str, &str)]) -> bool {
        let mut f = fsm(params);
        let mut text = String::from("<atem:function_calls>\n<atem:invoke name=\"t\">\n");
        for (k, v) in given {
            text += &format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n");
        }
        text += "</atem:invoke>\n</atem:function_calls>";
        f.advance_bytes(text.as_bytes()) && f.can_end()
    }

    fn one(schema: Value, value: &str) -> bool {
        call(json!({ "type": "object", "properties": { "x": schema }, "required": ["x"] }), &[("x", value)])
    }

    #[test]
    fn numbers_and_booleans_must_be_single_values() {
        assert!(one(json!({"type": "integer"}), "21"));
        assert!(one(json!({"type": "integer"}), " 21 "));
        assert!(!one(json!({"type": "integer"}), "21 5"));
        assert!(!one(json!({"type": "integer"}), "21.5"));
        assert!(!one(json!({"type": "number"}), "1 .5"));
        assert!(one(json!({"type": "number"}), "1.5"));
        assert!(!one(json!({"type": "integer", "maximum": 30}), "31"));
        assert!(one(json!({"type": "boolean"}), "true"));
        assert!(!one(json!({"type": "boolean"}), "yes"));
    }

    #[test]
    fn choices_are_exact_and_all_reachable() {
        let power = json!({"type": "string", "enum": ["low", "low power"]});
        assert!(one(power.clone(), "low"));
        assert!(one(power.clone(), "low power"));
        assert!(!one(power.clone(), " low"));
        assert!(!one(power, "low "));
        let heat = json!({"enum": ["heat", "heater"]});
        assert!(one(heat.clone(), "heater"));
        assert!(!one(heat, "heat   er"));
        // A choice may contain the character that starts the closing tag.
        assert!(one(json!({"enum": ["a", "a<b"]}), "a<b"));
        assert!(one(json!({"enum": ["a", "a<b"]}), "a"));
        // Mixed and nullable lists.
        assert!(one(json!({"enum": ["a", 1, null]}), "1"));
        assert!(one(json!({"anyOf": [{"enum": ["a"]}, {"type": "null"}]}), "null"));
        assert!(!one(json!({"anyOf": [{"enum": ["a"]}, {"type": "null"}]}), "b"));
    }

    #[test]
    fn nullable_and_referenced_types_are_enforced() {
        for s in [
            json!({"type": ["integer", "null"]}),
            json!({"anyOf": [{"type": "integer"}, {"type": "null"}]}),
        ] {
            assert!(one(s.clone(), "3"));
            assert!(one(s.clone(), "null"));
            assert!(!one(s, "three"));
        }
        let params = json!({
            "$defs": { "P": { "type": "object", "properties": { "n": { "type": "integer" } }, "required": ["n"] } },
            "type": "object",
            "properties": { "p": { "$ref": "#/$defs/P" } }
        });
        assert!(call(params.clone(), &[("p", "{\"n\": 1}")]));
        assert!(!call(params, &[("p", "{\"n\": \"1\"}")]));
        // A parameter that may be text accepts any text.
        assert!(one(json!({"type": ["string", "integer"]}), "three"));
        assert!(one(json!({}), "anything"));
    }

    #[test]
    fn structure_and_parameter_names_are_enforced() {
        let none = json!({ "type": "object", "properties": {} });
        assert!(call(none.clone(), &[]));
        assert!(!call(none.clone(), &[("x", "1")]));
        assert!(!call(json!({}), &[("x", "1")]));
        assert!(!call(Value::Null, &[("x", "1")]));
        let open = json!({ "type": "object", "properties": {}, "additionalProperties": { "type": "integer" } });
        assert!(call(open.clone(), &[("x", "1"), ("y", "2")]));
        assert!(!call(open.clone(), &[("x", "one")]));
        assert!(!call(open, &[("x", "1"), ("x", "2")]), "a parameter may be given once");

        let two = json!({
            "type": "object",
            "properties": { "a": { "type": "string" }, "b": { "type": "string" } },
            "required": ["a"]
        });
        assert!(!call(two.clone(), &[("b", "x")]), "required parameter missing");
        assert!(call(two.clone(), &[("b", "x"), ("a", "y")]));

        let mut f = fsm(two);
        assert!(f.advance_bytes(b"<atem:invoke name=\"t\"><atem:parameter name=\"a\">x</atem:parameter>"));
        assert!(!f.can_end(), "the call is still open");
        assert!(!f.can_accept_bytes(b"stray text"));
        assert!(f.can_accept_bytes(b"\n <atem:parameter name=\"b\">"));
        assert!(!f.can_accept_bytes(b"<atem:parameter name=\"a\">"));
        assert!(f.advance_bytes(b"<atem:parameter name=\"b\">half"));
        assert!(!f.can_end(), "must not end inside an optional parameter");
        assert!(f.advance_bytes(b"</atem:parameter></atem:invoke>"));
        assert!(f.can_end());
        assert!(!f.can_accept_bytes(b"text"));
        assert!(!f.can_accept_bytes(b"<atem:invoke name=\"t\">"), "one call per message");
        assert!(!fsm(json!({})).can_accept_bytes(b"<atem:invoke name=\"other\">"));
    }

    #[test]
    fn json_values_cannot_contain_the_closing_tag() {
        let obj = json!({"type": "object"});
        assert!(one(obj.clone(), r#"{"html": "a < b > c"}"#));
        assert!(!one(obj.clone(), r#"{"html": "</atem:parameter>"}"#));
        assert!(one(obj, r#"{"html": "<\/atem:parameter>"}"#));
    }

    #[test]
    fn mask_matches_single_byte_checks_everywhere() {
        let params = json!({
            "type": "object",
            "properties": {
                "s": { "type": "string" },
                "e": { "enum": ["x", "xy"] },
                "o": { "type": "object", "properties": { "k": { "type": "string" } } }
            },
            "required": ["e"]
        });
        let text = "<atem:function_calls>\n<atem:invoke name=\"t\"><atem:parameter name=\"o\">\
                    {\"k\": \"</atem:parameter\"} </atem:parameter><atem:parameter name=\"e\">xy</atem:parameter>\
                    <atem:parameter name=\"s\">a<b</atem:parameter></atem:invoke>\n</atem:function_calls>";
        let mut f = fsm(params);
        for (i, &b) in text.as_bytes().iter().enumerate() {
            let mask = f.allowed_first_byte_mask();
            for c in 0u8..=255 {
                let bit = mask[usize::from(c >> 6)] >> (c & 63) & 1 != 0;
                assert_eq!(bit, f.can_accept_bytes(&[c]), "byte {c} at {i}");
            }
            assert!(f.advance_bytes(&[b]), "rejected at {i}: {}", &text[..=i]);
        }
        assert!(f.can_end());
    }
}
