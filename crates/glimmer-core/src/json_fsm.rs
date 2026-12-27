use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Compiled JSON Schema node for hard constrained decoding (`response_format: json_schema`).
/// Enforces exact value types, object `properties` / `required` / `additionalProperties`,
/// array `items`, and `enum` string/scalar choices alongside full RFC 8259 JSON syntax!
#[derive(Debug, Clone)]
pub enum SchemaNode {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String {
        enum_values: Option<Vec<String>>,
    },
    /// Exact literal JSON token representations (e.g. mixed-type `enum`)
    EnumLiterals(Vec<String>),
    Array {
        items: Arc<SchemaNode>,
    },
    Object {
        properties: BTreeMap<String, Arc<SchemaNode>>,
        required: BTreeSet<String>,
        additional_properties: bool,
    },
    /// Disjoint or multi-type union (e.g. `type: ["string", "null"]`, `anyOf`, `oneOf`).
    Union(Vec<Arc<SchemaNode>>),
}

impl SchemaNode {
    /// Compile a JSON Schema (`serde_json::Value`) into a `SchemaNode`
    /// (supports local `#/$defs/...` / `#/definitions/...` `$ref`, `const`, `enum`,
    /// multi-type arrays like `["string", "null"]`, `anyOf`, and `oneOf`).
    pub fn from_json_schema(schema: &Value) -> Arc<Self> {
        Self::from_json_schema_with_root(schema, schema, 0)
    }

    fn resolve_local_ref<'a>(root: &'a Value, ref_str: &str) -> Option<&'a Value> {
        let ptr = ref_str.strip_prefix('#')?;
        if ptr.is_empty() {
            return Some(root);
        }
        root.pointer(ptr)
    }

    fn from_json_schema_with_root(schema: &Value, root: &Value, depth: usize) -> Arc<Self> {
        if depth > 32 {
            return Arc::new(SchemaNode::Any);
        }
        // Handle local `$ref` (e.g. "#/$defs/Address")
        if let Some(ref_str) = schema.get("$ref").and_then(|v| v.as_str()) {
            if let Some(target) = Self::resolve_local_ref(root, ref_str) {
                return Self::from_json_schema_with_root(target, root, depth + 1);
            }
        }
        // Handle `const`
        if let Some(cval) = schema.get("const") {
            if let Some(s) = cval.as_str() {
                return Arc::new(SchemaNode::String {
                    enum_values: Some(vec![s.to_string()]),
                });
            }
            return Arc::new(SchemaNode::EnumLiterals(vec![cval.to_string()]));
        }
        // Handle `enum`
        if let Some(arr) = schema.get("enum").and_then(|v| v.as_array()) {
            if !arr.is_empty() {
                if arr.iter().all(|v| v.is_string()) {
                    let vals = arr
                        .iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect();
                    return Arc::new(SchemaNode::String { enum_values: Some(vals) });
                }
                let lits = arr.iter().map(|v| v.to_string()).collect();
                return Arc::new(SchemaNode::EnumLiterals(lits));
            }
        }
        // Handle `anyOf` / `oneOf`
        for kw in ["anyOf", "oneOf"] {
            if let Some(arr) = schema.get(kw).and_then(|v| v.as_array()) {
                if !arr.is_empty() {
                    let variants: Vec<Arc<SchemaNode>> = arr
                        .iter()
                        .map(|sub| Self::from_json_schema_with_root(sub, root, depth + 1))
                        .collect();
                    if variants.len() == 1 {
                        return Arc::clone(&variants[0]);
                    }
                    return Arc::new(SchemaNode::Union(variants));
                }
            }
        }
        // Handle `type` (string or array like ["string", "null"])
        if let Some(Value::Array(arr)) = schema.get("type") {
            if arr.len() > 1 {
                let mut variants = Vec::with_capacity(arr.len());
                for item in arr {
                    if let Some(t_str) = item.as_str() {
                        let mut sub = schema.clone();
                        if let Some(m) = sub.as_object_mut() {
                            m.insert("type".to_string(), Value::String(t_str.to_string()));
                        }
                        variants.push(Self::from_json_schema_with_root(&sub, root, depth + 1));
                    }
                }
                if !variants.is_empty() {
                    if variants.len() == 1 {
                        return Arc::clone(&variants[0]);
                    }
                    return Arc::new(SchemaNode::Union(variants));
                }
            }
        }
        let ty = match schema.get("type") {
            Some(Value::String(s)) => Some(s.as_str()),
            Some(Value::Array(arr)) if arr.len() == 1 => arr[0].as_str(),
            _ => None,
        };
        match ty {
            Some("null") => Arc::new(SchemaNode::Null),
            Some("boolean") => Arc::new(SchemaNode::Boolean),
            Some("integer") => Arc::new(SchemaNode::Integer),
            Some("number") => Arc::new(SchemaNode::Number),
            Some("string") => Arc::new(SchemaNode::String { enum_values: None }),
            Some("array") => {
                let items = schema
                    .get("items")
                    .map(|it| Self::from_json_schema_with_root(it, root, depth + 1))
                    .unwrap_or_else(|| Arc::new(SchemaNode::Any));
                Arc::new(SchemaNode::Array { items })
            }
            Some("object") => {
                let mut properties = BTreeMap::new();
                if let Some(props) = schema.get("properties").and_then(|v| v.as_object()) {
                    for (k, v) in props {
                        properties.insert(
                            k.clone(),
                            Self::from_json_schema_with_root(v, root, depth + 1),
                        );
                    }
                }
                let mut required = BTreeSet::new();
                if let Some(req) = schema.get("required").and_then(|v| v.as_array()) {
                    for r in req {
                        if let Some(s) = r.as_str() {
                            required.insert(s.to_string());
                        }
                    }
                }
                let additional_properties = match schema.get("additionalProperties") {
                    Some(Value::Bool(b)) => *b,
                    _ => properties.is_empty(), // if properties listed, default strict unless explicitly allowed
                };
                Arc::new(SchemaNode::Object {
                    properties,
                    required,
                    additional_properties,
                })
            }
            _ => {
                if schema.get("properties").is_some() {
                    let mut obj = schema.clone();
                    if let Some(m) = obj.as_object_mut() {
                        m.insert("type".to_string(), Value::String("object".to_string()));
                    }
                    return Self::from_json_schema_with_root(&obj, root, depth + 1);
                }
                Arc::new(SchemaNode::Any)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum Container {
    ObjKeyOrEnd {
        schema: Arc<SchemaNode>,
        seen_keys: BTreeSet<String>,
    },
    ObjKey {
        schema: Arc<SchemaNode>,
        seen_keys: BTreeSet<String>,
    },
    ObjColon {
        schema: Arc<SchemaNode>,
        seen_keys: BTreeSet<String>,
        current_key: String,
    },
    ObjVal {
        parent_schema: Arc<SchemaNode>,
        val_schema: Arc<SchemaNode>,
        seen_keys: BTreeSet<String>,
    },
    ObjCommaOrEnd {
        schema: Arc<SchemaNode>,
        seen_keys: BTreeSet<String>,
    },
    ArrValOrEnd {
        item_schema: Arc<SchemaNode>,
    },
    ArrVal {
        item_schema: Arc<SchemaNode>,
    },
    ArrCommaOrEnd {
        item_schema: Arc<SchemaNode>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LexState {
    Ready,
    InString {
        escaped: bool,
        unicode_rem: u8,
        is_key: bool,
        buf: Vec<u8>,
        allowed_values: Option<Vec<String>>,
    },
    InNumber {
        stage: NumStage,
        integer_only: bool,
    },
    InLiteral {
        target: &'static [u8],
        pos: u8,
    },
    InEnumLiteral {
        buf: Vec<u8>,
        options: Vec<String>,
    },
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumStage {
    AfterMinus,
    LeadingZero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

/// Fast, incremental RFC 8259 JSON + JSON Schema FSM for constrained logit masking!
#[derive(Debug, Clone)]
pub struct JsonFsm {
    root_schema: Arc<SchemaNode>,
    stack: Vec<Container>,
    lex: LexState,
}

impl JsonFsm {
    pub fn new(require_object_root: bool) -> Self {
        let root_schema = if require_object_root {
            Arc::new(SchemaNode::Object {
                properties: BTreeMap::new(),
                required: BTreeSet::new(),
                additional_properties: true,
            })
        } else {
            Arc::new(SchemaNode::Any)
        };
        Self::from_schema(root_schema)
    }

    pub fn from_schema(root_schema: Arc<SchemaNode>) -> Self {
        Self {
            root_schema,
            stack: Vec::with_capacity(16),
            lex: LexState::Ready,
        }
    }

    pub fn from_json_schema_value(schema: &Value) -> Self {
        Self::from_schema(SchemaNode::from_json_schema(schema))
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        match &self.lex {
            LexState::Done => true,
            LexState::InNumber { stage, .. } if self.stack.is_empty() => matches!(
                stage,
                NumStage::LeadingZero | NumStage::IntDigits | NumStage::FracDigits | NumStage::ExpDigits
            ),
            LexState::InEnumLiteral { buf, options } if self.stack.is_empty() => {
                options.iter().any(|o| o.as_bytes() == buf.as_slice())
            }
            _ => false,
        }
    }

    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        let mut copy = self.clone();
        copy.advance_bytes(bytes)
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.step(b) {
                return false;
            }
        }
        true
    }

    #[inline]
    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    }

    fn current_value_schema(&self) -> Arc<SchemaNode> {
        match self.stack.last() {
            None => Arc::clone(&self.root_schema),
            Some(Container::ObjVal { val_schema, .. }) => Arc::clone(val_schema),
            Some(Container::ArrValOrEnd { item_schema })
            | Some(Container::ArrVal { item_schema }) => Arc::clone(item_schema),
            _ => Arc::new(SchemaNode::Any),
        }
    }

    fn obj_can_close(schema: &SchemaNode, seen: &BTreeSet<String>) -> bool {
        match schema {
            SchemaNode::Object { required, .. } => required.iter().all(|r| seen.contains(r)),
            _ => true,
        }
    }

    fn obj_allowed_next_keys(schema: &SchemaNode, seen: &BTreeSet<String>) -> Option<Vec<String>> {
        match schema {
            SchemaNode::Object {
                properties,
                additional_properties,
                ..
            } if !additional_properties && !properties.is_empty() => {
                let remaining: Vec<String> = properties
                    .keys()
                    .filter(|k| !seen.contains(*k))
                    .cloned()
                    .collect();
                Some(remaining)
            }
            _ => None,
        }
    }

    fn obj_property_schema(schema: &SchemaNode, key: &str) -> Arc<SchemaNode> {
        match schema {
            SchemaNode::Object { properties, .. } => properties
                .get(key)
                .cloned()
                .unwrap_or_else(|| Arc::new(SchemaNode::Any)),
            _ => Arc::new(SchemaNode::Any),
        }
    }

    fn finish_value(&mut self) {
        match self.stack.pop() {
            None => self.lex = LexState::Done,
            Some(Container::ObjVal { parent_schema, seen_keys, .. }) => {
                self.stack.push(Container::ObjCommaOrEnd { schema: parent_schema, seen_keys });
                self.lex = LexState::Ready;
            }
            Some(Container::ArrValOrEnd { item_schema })
            | Some(Container::ArrVal { item_schema }) => {
                self.stack.push(Container::ArrCommaOrEnd { item_schema });
                self.lex = LexState::Ready;
            }
            Some(other) => {
                self.stack.push(other);
                self.lex = LexState::Ready;
            }
        }
    }

    fn step(&mut self, b: u8) -> bool {
        if self.stack.len() > 64 {
            return false;
        }
        let lex = std::mem::replace(&mut self.lex, LexState::Ready);
        match lex {
            LexState::Done => {
                self.lex = LexState::Done;
                Self::is_ws(b)
            }
            LexState::InEnumLiteral { mut buf, options } => {
                let mut next_buf = buf.clone();
                next_buf.push(b);
                if options.iter().any(|o| o.as_bytes().starts_with(&next_buf)) {
                    buf = next_buf;
                    if options.iter().any(|o| o.as_bytes() == buf.as_slice())
                        && !options.iter().any(|o| o.len() > buf.len() && o.as_bytes().starts_with(&buf))
                    {
                        self.finish_value();
                    } else {
                        self.lex = LexState::InEnumLiteral { buf, options };
                    }
                    true
                } else if options.iter().any(|o| o.as_bytes() == buf.as_slice())
                    && (Self::is_ws(b) || b == b',' || b == b'}' || b == b']')
                {
                    self.finish_value();
                    self.step(b)
                } else {
                    false
                }
            }
            LexState::InString {
                escaped,
                unicode_rem,
                is_key,
                mut buf,
                allowed_values,
            } => {
                if unicode_rem > 0 {
                    if b.is_ascii_hexdigit() {
                        buf.push(b);
                        self.lex = LexState::InString {
                            escaped: false,
                            unicode_rem: unicode_rem - 1,
                            is_key,
                            buf,
                            allowed_values,
                        };
                        return true;
                    }
                    return false;
                }
                if escaped {
                    let ok = matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u');
                    if !ok {
                        return false;
                    }
                    buf.push(b);
                    let u_rem = if b == b'u' { 4 } else { 0 };
                    self.lex = LexState::InString {
                        escaped: false,
                        unicode_rem: u_rem,
                        is_key,
                        buf,
                        allowed_values,
                    };
                    return true;
                }
                if b < 0x20 {
                    return false;
                }
                if b == b'\\' {
                    if let Some(ref allowed) = allowed_values {
                        // Only allow escapes if an allowed string contains backslash/escape
                        let mut cand = buf.clone();
                        cand.push(b);
                        if !allowed.iter().any(|s| s.as_bytes().starts_with(&cand)) {
                            return false;
                        }
                    }
                    buf.push(b);
                    self.lex = LexState::InString {
                        escaped: true,
                        unicode_rem: 0,
                        is_key,
                        buf,
                        allowed_values,
                    };
                    return true;
                }
                if b == b'"' {
                    if let Some(ref allowed) = allowed_values {
                        let Ok(s) = std::str::from_utf8(&buf) else { return false };
                        if !allowed.iter().any(|a| a == s) {
                            return false;
                        }
                    }
                    if is_key {
                        let key_str = String::from_utf8_lossy(&buf).into_owned();
                        if let Some(top) = self.stack.pop() {
                            match top {
                                Container::ObjKeyOrEnd { schema, mut seen_keys }
                                | Container::ObjKey { schema, mut seen_keys } => {
                                    seen_keys.insert(key_str.clone());
                                    self.stack.push(Container::ObjColon {
                                        schema,
                                        seen_keys,
                                        current_key: key_str,
                                    });
                                }
                                other => self.stack.push(other),
                            }
                        }
                        self.lex = LexState::Ready;
                    } else {
                        self.finish_value();
                    }
                    return true;
                }
                // Normal character inside string
                buf.push(b);
                if let Some(ref allowed) = allowed_values {
                    if !allowed.iter().any(|a| a.as_bytes().starts_with(&buf)) {
                        return false;
                    }
                }
                self.lex = LexState::InString {
                    escaped: false,
                    unicode_rem: 0,
                    is_key,
                    buf,
                    allowed_values,
                };
                true
            }
            LexState::InLiteral { target, pos } => {
                let p = pos as usize;
                if p < target.len() && b == target[p] {
                    if p + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.lex = LexState::InLiteral { target, pos: pos + 1 };
                    }
                    true
                } else {
                    false
                }
            }
            LexState::InNumber { stage, integer_only } => match stage {
                NumStage::AfterMinus => {
                    if b == b'0' {
                        self.lex = LexState::InNumber { stage: NumStage::LeadingZero, integer_only };
                        true
                    } else if (b'1'..=b'9').contains(&b) {
                        self.lex = LexState::InNumber { stage: NumStage::IntDigits, integer_only };
                        true
                    } else {
                        false
                    }
                }
                NumStage::LeadingZero => {
                    if b == b'.' && !integer_only {
                        self.lex = LexState::InNumber { stage: NumStage::AfterDot, integer_only };
                        true
                    } else if (b == b'e' || b == b'E') && !integer_only {
                        self.lex = LexState::InNumber { stage: NumStage::AfterExp, integer_only };
                        true
                    } else if Self::is_ws(b) || b == b',' || b == b'}' || b == b']' {
                        self.finish_value();
                        self.step(b)
                    } else {
                        false
                    }
                }
                NumStage::IntDigits => {
                    if b.is_ascii_digit() {
                        self.lex = LexState::InNumber { stage: NumStage::IntDigits, integer_only };
                        true
                    } else if b == b'.' && !integer_only {
                        self.lex = LexState::InNumber { stage: NumStage::AfterDot, integer_only };
                        true
                    } else if (b == b'e' || b == b'E') && !integer_only {
                        self.lex = LexState::InNumber { stage: NumStage::AfterExp, integer_only };
                        true
                    } else if Self::is_ws(b) || b == b',' || b == b'}' || b == b']' {
                        self.finish_value();
                        self.step(b)
                    } else {
                        false
                    }
                }
                NumStage::AfterDot => {
                    if b.is_ascii_digit() {
                        self.lex = LexState::InNumber { stage: NumStage::FracDigits, integer_only };
                        true
                    } else {
                        false
                    }
                }
                NumStage::FracDigits => {
                    if b.is_ascii_digit() {
                        self.lex = LexState::InNumber { stage: NumStage::FracDigits, integer_only };
                        true
                    } else if b == b'e' || b == b'E' {
                        self.lex = LexState::InNumber { stage: NumStage::AfterExp, integer_only };
                        true
                    } else if Self::is_ws(b) || b == b',' || b == b'}' || b == b']' {
                        self.finish_value();
                        self.step(b)
                    } else {
                        false
                    }
                }
                NumStage::AfterExp => {
                    if b == b'+' || b == b'-' {
                        self.lex = LexState::InNumber { stage: NumStage::AfterExpSign, integer_only };
                        true
                    } else if b.is_ascii_digit() {
                        self.lex = LexState::InNumber { stage: NumStage::ExpDigits, integer_only };
                        true
                    } else {
                        false
                    }
                }
                NumStage::AfterExpSign => {
                    if b.is_ascii_digit() {
                        self.lex = LexState::InNumber { stage: NumStage::ExpDigits, integer_only };
                        true
                    } else {
                        false
                    }
                }
                NumStage::ExpDigits => {
                    if b.is_ascii_digit() {
                        self.lex = LexState::InNumber { stage: NumStage::ExpDigits, integer_only };
                        true
                    } else if Self::is_ws(b) || b == b',' || b == b'}' || b == b']' {
                        self.finish_value();
                        self.step(b)
                    } else {
                        false
                    }
                }
            },
            LexState::Ready => {
                if Self::is_ws(b) {
                    return true;
                }
                match self.stack.last().cloned() {
                    None => {
                        let sc = Arc::clone(&self.root_schema);
                        self.start_value(b, &sc)
                    }
                    Some(Container::ObjKeyOrEnd { schema, seen_keys }) => {
                        if b == b'}' {
                            if !Self::obj_can_close(&schema, &seen_keys) {
                                return false;
                            }
                            self.stack.pop();
                            self.finish_value();
                            true
                        } else if b == b'"' {
                            let allowed = Self::obj_allowed_next_keys(&schema, &seen_keys);
                            if allowed.as_ref().is_some_and(|v| v.is_empty()) {
                                return false;
                            }
                            self.lex = LexState::InString {
                                escaped: false,
                                unicode_rem: 0,
                                is_key: true,
                                buf: Vec::new(),
                                allowed_values: allowed,
                            };
                            true
                        } else {
                            false
                        }
                    }
                    Some(Container::ObjKey { schema, seen_keys }) => {
                        if b == b'"' {
                            let allowed = Self::obj_allowed_next_keys(&schema, &seen_keys);
                            if allowed.as_ref().is_some_and(|v| v.is_empty()) {
                                return false;
                            }
                            self.lex = LexState::InString {
                                escaped: false,
                                unicode_rem: 0,
                                is_key: true,
                                buf: Vec::new(),
                                allowed_values: allowed,
                            };
                            true
                        } else {
                            false
                        }
                    }
                    Some(Container::ObjColon {
                        schema,
                        seen_keys,
                        current_key,
                    }) => {
                        if b == b':' {
                            self.stack.pop();
                            let val_schema = Self::obj_property_schema(&schema, &current_key);
                            self.stack.push(Container::ObjVal {
                                parent_schema: schema,
                                val_schema,
                                seen_keys,
                            });
                            true
                        } else {
                            false
                        }
                    }
                    Some(Container::ObjVal { .. }) => {
                        let sc = self.current_value_schema();
                        self.start_value(b, &sc)
                    }
                    Some(Container::ObjCommaOrEnd { schema, seen_keys }) => {
                        if b == b',' {
                            let allowed = Self::obj_allowed_next_keys(&schema, &seen_keys);
                            if allowed.as_ref().is_some_and(|v| v.is_empty()) {
                                return false;
                            }
                            self.stack.pop();
                            self.stack.push(Container::ObjKey { schema, seen_keys });
                            true
                        } else if b == b'}' {
                            if !Self::obj_can_close(&schema, &seen_keys) {
                                return false;
                            }
                            self.stack.pop();
                            self.finish_value();
                            true
                        } else {
                            false
                        }
                    }
                    Some(Container::ArrValOrEnd { item_schema }) => {
                        if b == b']' {
                            self.stack.pop();
                            self.finish_value();
                            true
                        } else {
                            self.start_value(b, &item_schema)
                        }
                    }
                    Some(Container::ArrVal { item_schema }) => self.start_value(b, &item_schema),
                    Some(Container::ArrCommaOrEnd { item_schema }) => {
                        if b == b',' {
                            self.stack.pop();
                            self.stack.push(Container::ArrVal { item_schema });
                            true
                        } else if b == b']' {
                            self.stack.pop();
                            self.finish_value();
                            true
                        } else {
                            false
                        }
                    }
                }
            }
        }
    }

    fn start_value(&mut self, b: u8, schema: &Arc<SchemaNode>) -> bool {
        match schema.as_ref() {
            SchemaNode::EnumLiterals(opts) => {
                let buf = vec![b];
                if opts.iter().any(|o| o.as_bytes().starts_with(&buf)) {
                    if opts.iter().any(|o| o.as_bytes() == buf.as_slice())
                        && !opts.iter().any(|o| o.len() > 1 && o.as_bytes().starts_with(&buf))
                    {
                        self.finish_value();
                    } else {
                        self.lex = LexState::InEnumLiteral {
                            buf,
                            options: opts.clone(),
                        };
                    }
                    return true;
                }
                return false;
            }
            SchemaNode::Null => {
                if b == b'n' {
                    self.lex = LexState::InLiteral { target: b"null", pos: 1 };
                    return true;
                }
                return false;
            }
            SchemaNode::Boolean => {
                if b == b't' {
                    self.lex = LexState::InLiteral { target: b"true", pos: 1 };
                    return true;
                }
                if b == b'f' {
                    self.lex = LexState::InLiteral { target: b"false", pos: 1 };
                    return true;
                }
                return false;
            }
            SchemaNode::Integer | SchemaNode::Number => {
                let integer_only = matches!(schema.as_ref(), SchemaNode::Integer);
                return match b {
                    b'-' => {
                        self.lex = LexState::InNumber { stage: NumStage::AfterMinus, integer_only };
                        true
                    }
                    b'0' => {
                        self.lex = LexState::InNumber { stage: NumStage::LeadingZero, integer_only };
                        true
                    }
                    b'1'..=b'9' => {
                        self.lex = LexState::InNumber { stage: NumStage::IntDigits, integer_only };
                        true
                    }
                    _ => false,
                };
            }
            SchemaNode::String { enum_values } => {
                if b == b'"' {
                    self.lex = LexState::InString {
                        escaped: false,
                        unicode_rem: 0,
                        is_key: false,
                        buf: Vec::new(),
                        allowed_values: enum_values.clone(),
                    };
                    return true;
                }
                return false;
            }
            SchemaNode::Array { items } => {
                if b == b'[' {
                    self.stack.push(Container::ArrValOrEnd {
                        item_schema: Arc::clone(items),
                    });
                    return true;
                }
                return false;
            }
            SchemaNode::Object { .. } => {
                if b == b'{' {
                    self.stack.push(Container::ObjKeyOrEnd {
                        schema: Arc::clone(schema),
                        seen_keys: BTreeSet::new(),
                    });
                    return true;
                }
                return false;
            }
            SchemaNode::Union(variants) => {
                // Flatten nested unions and dispatch by leading JSON syntax byte `b`.
                // Prefer Number over Integer if both exist; merge String enum choices if multiple String variants exist.
                let mut flat: Vec<&Arc<SchemaNode>> = Vec::with_capacity(variants.len());
                fn collect<'a>(nodes: &'a [Arc<SchemaNode>], out: &mut Vec<&'a Arc<SchemaNode>>) {
                    for n in nodes {
                        match n.as_ref() {
                            SchemaNode::Union(inner) => collect(inner, out),
                            _ => out.push(n),
                        }
                    }
                }
                collect(variants, &mut flat);

                if flat.iter().any(|n| matches!(n.as_ref(), SchemaNode::Any)) {
                    return self.start_value(b, &Arc::new(SchemaNode::Any));
                }
                // Merge multiple String variants (e.g. anyOf of string enums)
                if b == b'"' {
                    let str_vars: Vec<&Option<Vec<String>>> = flat
                        .iter()
                        .filter_map(|n| match n.as_ref() {
                            SchemaNode::String { enum_values } => Some(enum_values),
                            _ => None,
                        })
                        .collect();
                    if !str_vars.is_empty() {
                        let allowed_values = if str_vars.iter().any(|e| e.is_none()) {
                            None
                        } else {
                            let mut merged = Vec::new();
                            for e in str_vars {
                                if let Some(vs) = e {
                                    merged.extend(vs.iter().cloned());
                                }
                            }
                            Some(merged)
                        };
                        self.lex = LexState::InString {
                            escaped: false,
                            unicode_rem: 0,
                            is_key: false,
                            buf: Vec::new(),
                            allowed_values,
                        };
                        return true;
                    }
                }
                // Prefer Number over Integer when both appear in union
                if matches!(b, b'-' | b'0'..=b'9') {
                    if let Some(num) = flat.iter().find(|n| matches!(n.as_ref(), SchemaNode::Number)) {
                        return self.start_value(b, num);
                    }
                }
                for v in flat {
                    if self.start_value(b, v) {
                        return true;
                    }
                }
                false
            }
            SchemaNode::Any => match b {
                b'{' => {
                    self.stack.push(Container::ObjKeyOrEnd {
                        schema: Arc::new(SchemaNode::Object {
                            properties: BTreeMap::new(),
                            required: BTreeSet::new(),
                            additional_properties: true,
                        }),
                        seen_keys: BTreeSet::new(),
                    });
                    true
                }
                b'[' => {
                    self.stack.push(Container::ArrValOrEnd {
                        item_schema: Arc::new(SchemaNode::Any),
                    });
                    true
                }
                b'"' => {
                    self.lex = LexState::InString {
                        escaped: false,
                        unicode_rem: 0,
                        is_key: false,
                        buf: Vec::new(),
                        allowed_values: None,
                    };
                    true
                }
                b'-' => {
                    self.lex = LexState::InNumber { stage: NumStage::AfterMinus, integer_only: false };
                    true
                }
                b'0' => {
                    self.lex = LexState::InNumber { stage: NumStage::LeadingZero, integer_only: false };
                    true
                }
                b'1'..=b'9' => {
                    self.lex = LexState::InNumber { stage: NumStage::IntDigits, integer_only: false };
                    true
                }
                b't' => {
                    self.lex = LexState::InLiteral { target: b"true", pos: 1 };
                    true
                }
                b'f' => {
                    self.lex = LexState::InLiteral { target: b"false", pos: 1 };
                    true
                }
                b'n' => {
                    self.lex = LexState::InLiteral { target: b"null", pos: 1 };
                    true
                }
                _ => false,
            },
        }
    }
}

// -----------------------------------------------------------------------------
// ATEM Tool-Call Argument Schema FSM (constrains <atem:parameter name="...">val</atem:parameter>)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum ToolParamConstraint {
    Any,
    Boolean,
    Integer,
    Number,
    Enum(Vec<String>),
    Json(Arc<SchemaNode>),
}

#[derive(Debug, Clone)]
pub struct ToolParamSchema {
    pub properties: BTreeMap<String, ToolParamConstraint>,
    pub required: BTreeSet<String>,
    pub additional_properties: bool,
}

impl ToolParamSchema {
    /// Compile an OpenAI tool's `parameters` JSON Schema into a `ToolParamSchema`.
    pub fn from_tool_json(tool: &Value) -> Option<(String, Arc<Self>)> {
        let f = tool.get("function").unwrap_or(tool);
        let name = f.get("name").and_then(|v| v.as_str())?.to_string();
        let params = f.get("parameters").unwrap_or(&Value::Null);
        let mut properties = BTreeMap::new();
        if let Some(props) = params.get("properties").and_then(|v| v.as_object()) {
            for (k, v) in props {
                let c = if let Some(arr) = v.get("enum").and_then(|e| e.as_array()) {
                    let opts: Vec<String> = arr
                        .iter()
                        .map(|item| match item {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        })
                        .collect();
                    if opts.is_empty() {
                        ToolParamConstraint::Any
                    } else {
                        ToolParamConstraint::Enum(opts)
                    }
                } else {
                    match v.get("type").and_then(|t| t.as_str()) {
                        Some("boolean") => ToolParamConstraint::Boolean,
                        Some("integer") => ToolParamConstraint::Integer,
                        Some("number") => ToolParamConstraint::Number,
                        Some("array") | Some("object") => {
                            ToolParamConstraint::Json(SchemaNode::from_json_schema(v))
                        }
                        _ => ToolParamConstraint::Any,
                    }
                };
                properties.insert(k.clone(), c);
            }
        }
        let mut required = BTreeSet::new();
        if let Some(req) = params.get("required").and_then(|v| v.as_array()) {
            for r in req {
                if let Some(s) = r.as_str() {
                    required.insert(s.to_string());
                }
            }
        }
        let additional_properties = match params.get("additionalProperties") {
            Some(Value::Bool(b)) => *b,
            _ => properties.is_empty(),
        };
        Some((
            name,
            Arc::new(Self {
                properties,
                required,
                additional_properties,
            }),
        ))
    }

    pub fn compile_tool_map(tools: &[Value]) -> BTreeMap<String, Arc<Self>> {
        let mut map = BTreeMap::new();
        for t in tools {
            if let Some((name, schema)) = Self::from_tool_json(t) {
                map.insert(name, schema);
            }
        }
        map
    }
}

#[derive(Debug, Clone)]
enum ToolValState {
    Any { tail: Vec<u8> },
    Enum { options: Vec<String>, buf: Vec<u8>, leading_ws: bool, closing: Vec<u8> },
    Number { integer_only: bool, stage: Option<NumStage>, leading_ws: bool, closing: Vec<u8> },
    Json { fsm: JsonFsm, closing: Vec<u8> },
}

#[derive(Debug, Clone)]
enum ToolState {
    Outside { tail: Vec<u8> },
    InParamName { buf: Vec<u8> },
    ExpectGt { name: String },
    InParamValue { name: String, val: ToolValState },
}

const PARAM_OPEN_PREFIX: &[u8] = b"<atem:parameter name=\"";
const PARAM_CLOSE_TAG: &[u8] = b"</atem:parameter>";
const INVOKE_CLOSE_TAG: &[u8] = b"</atem:invoke>";

/// Incremental byte-level ATEM tool-call argument schema validator!
/// Constrains `<atem:parameter name="...">val</atem:parameter>` keys, required fields,
/// enums, booleans, integers, numbers, and nested JSON objects/arrays.
#[derive(Debug, Clone)]
pub struct ToolCallFsm {
    schema: Arc<ToolParamSchema>,
    seen_params: BTreeSet<String>,
    state: ToolState,
}

impl ToolCallFsm {
    pub fn new(schema: Arc<ToolParamSchema>) -> Self {
        Self {
            schema,
            seen_params: BTreeSet::new(),
            state: ToolState::Outside { tail: Vec::with_capacity(32) },
        }
    }

    pub fn required_complete(&self) -> bool {
        self.schema.required.iter().all(|r| self.seen_params.contains(r))
    }

    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        let mut copy = self.clone();
        copy.advance_bytes(bytes)
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.step(b) {
                return false;
            }
        }
        true
    }

    fn allowed_param_names(&self) -> Option<Vec<&str>> {
        if !self.schema.additional_properties && !self.schema.properties.is_empty() {
            Some(
                self.schema
                    .properties
                    .keys()
                    .filter(|k| !self.seen_params.contains(*k))
                    .map(|k| k.as_str())
                    .collect(),
            )
        } else {
            None
        }
    }

    fn make_val_state(&self, name: &str) -> ToolValState {
        match self.schema.properties.get(name) {
            Some(ToolParamConstraint::Boolean) => ToolValState::Enum {
                options: vec!["true".to_string(), "false".to_string()],
                buf: Vec::new(),
                leading_ws: true,
                closing: Vec::new(),
            },
            Some(ToolParamConstraint::Enum(opts)) => ToolValState::Enum {
                options: opts.clone(),
                buf: Vec::new(),
                leading_ws: true,
                closing: Vec::new(),
            },
            Some(ToolParamConstraint::Integer) => ToolValState::Number {
                integer_only: true,
                stage: None,
                leading_ws: true,
                closing: Vec::new(),
            },
            Some(ToolParamConstraint::Number) => ToolValState::Number {
                integer_only: false,
                stage: None,
                leading_ws: true,
                closing: Vec::new(),
            },
            Some(ToolParamConstraint::Json(node)) => ToolValState::Json {
                fsm: JsonFsm::from_schema(Arc::clone(node)),
                closing: Vec::new(),
            },
            _ => ToolValState::Any { tail: Vec::with_capacity(24) },
        }
    }

    fn step_closing(closing: &mut Vec<u8>, b: u8) -> Result<bool, ()> {
        if closing.is_empty() && matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            return Ok(false);
        }
        let idx = closing.len();
        if idx < PARAM_CLOSE_TAG.len() && b == PARAM_CLOSE_TAG[idx] {
            closing.push(b);
            Ok(closing.len() == PARAM_CLOSE_TAG.len())
        } else {
            Err(())
        }
    }

    fn step(&mut self, b: u8) -> bool {
        let st = std::mem::replace(&mut self.state, ToolState::Outside { tail: Vec::new() });
        match st {
            ToolState::Outside { mut tail } => {
                tail.push(b);
                if tail.len() > 32 {
                    let drop_n = tail.len() - 32;
                    tail.drain(..drop_n);
                }
                if tail.ends_with(INVOKE_CLOSE_TAG) && !self.required_complete() {
                    return false;
                }
                if tail.ends_with(PARAM_OPEN_PREFIX) {
                    if let Some(allowed) = self.allowed_param_names() {
                        if allowed.is_empty() {
                            return false;
                        }
                    }
                    self.state = ToolState::InParamName { buf: Vec::new() };
                } else {
                    self.state = ToolState::Outside { tail };
                }
                true
            }
            ToolState::InParamName { mut buf } => {
                if b == b'"' {
                    let Ok(name) = std::str::from_utf8(&buf) else { return false };
                    if let Some(allowed) = self.allowed_param_names() {
                        if !allowed.iter().any(|k| *k == name) {
                            return false;
                        }
                    }
                    self.state = ToolState::ExpectGt { name: name.to_string() };
                    return true;
                }
                if b == b'<' || b == b'>' || b < 0x20 {
                    return false;
                }
                buf.push(b);
                if let Some(allowed) = self.allowed_param_names() {
                    if !allowed.iter().any(|k| k.as_bytes().starts_with(&buf)) {
                        return false;
                    }
                }
                self.state = ToolState::InParamName { buf };
                true
            }
            ToolState::ExpectGt { name } => {
                if b != b'>' {
                    return false;
                }
                let val = self.make_val_state(&name);
                self.state = ToolState::InParamValue { name, val };
                true
            }
            ToolState::InParamValue { name, val } => match val {
                ToolValState::Any { mut tail } => {
                    tail.push(b);
                    if tail.len() > 24 {
                        let drop_n = tail.len() - 24;
                        tail.drain(..drop_n);
                    }
                    if tail.ends_with(PARAM_CLOSE_TAG) {
                        self.seen_params.insert(name);
                        self.state = ToolState::Outside { tail: Vec::with_capacity(32) };
                    } else {
                        self.state = ToolState::InParamValue {
                            name,
                            val: ToolValState::Any { tail },
                        };
                    }
                    true
                }
                ToolValState::Enum {
                    options,
                    mut buf,
                    mut leading_ws,
                    mut closing,
                } => {
                    if !closing.is_empty() {
                        return match Self::step_closing(&mut closing, b) {
                            Ok(true) => {
                                self.seen_params.insert(name);
                                self.state = ToolState::Outside { tail: Vec::with_capacity(32) };
                                true
                            }
                            Ok(false) => {
                                self.state = ToolState::InParamValue {
                                    name,
                                    val: ToolValState::Enum { options, buf, leading_ws: false, closing },
                                };
                                true
                            }
                            Err(()) => false,
                        };
                    }
                    if leading_ws && matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                        self.state = ToolState::InParamValue {
                            name,
                            val: ToolValState::Enum { options, buf, leading_ws: true, closing },
                        };
                        return true;
                    }
                    leading_ws = false;
                    let exact = options.iter().any(|o| o.as_bytes() == buf.as_slice());
                    if exact && (b == b'<' || matches!(b, b' ' | b'\t' | b'\r' | b'\n')) {
                        return match Self::step_closing(&mut closing, b) {
                            Ok(true) => {
                                self.seen_params.insert(name);
                                self.state = ToolState::Outside { tail: Vec::with_capacity(32) };
                                true
                            }
                            Ok(false) => {
                                self.state = ToolState::InParamValue {
                                    name,
                                    val: ToolValState::Enum { options, buf, leading_ws: false, closing },
                                };
                                true
                            }
                            Err(()) => false,
                        };
                    }
                    buf.push(b);
                    if options.iter().any(|o| o.as_bytes().starts_with(&buf)) {
                        self.state = ToolState::InParamValue {
                            name,
                            val: ToolValState::Enum { options, buf, leading_ws, closing },
                        };
                        true
                    } else {
                        false
                    }
                }
                ToolValState::Number {
                    integer_only,
                    stage,
                    leading_ws,
                    mut closing,
                } => {
                    if !closing.is_empty() {
                        return match Self::step_closing(&mut closing, b) {
                            Ok(true) => {
                                self.seen_params.insert(name);
                                self.state = ToolState::Outside { tail: Vec::with_capacity(32) };
                                true
                            }
                            Ok(false) => {
                                self.state = ToolState::InParamValue {
                                    name,
                                    val: ToolValState::Number { integer_only, stage, leading_ws: false, closing },
                                };
                                true
                            }
                            Err(()) => false,
                        };
                    }
                    if leading_ws && stage.is_none() && matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                        self.state = ToolState::InParamValue {
                            name,
                            val: ToolValState::Number { integer_only, stage: None, leading_ws: true, closing },
                        };
                        return true;
                    }
                    let complete_num = matches!(
                        stage,
                        Some(NumStage::LeadingZero | NumStage::IntDigits | NumStage::FracDigits | NumStage::ExpDigits)
                    );
                    if complete_num && (b == b'<' || matches!(b, b' ' | b'\t' | b'\r' | b'\n')) {
                        return match Self::step_closing(&mut closing, b) {
                            Ok(true) => {
                                self.seen_params.insert(name);
                                self.state = ToolState::Outside { tail: Vec::with_capacity(32) };
                                true
                            }
                            Ok(false) => {
                                self.state = ToolState::InParamValue {
                                    name,
                                    val: ToolValState::Number { integer_only, stage, leading_ws: false, closing },
                                };
                                true
                            }
                            Err(()) => false,
                        };
                    }
                    let next_stage = match stage {
                        None => match b {
                            b'-' => Some(NumStage::AfterMinus),
                            b'0' => Some(NumStage::LeadingZero),
                            b'1'..=b'9' => Some(NumStage::IntDigits),
                            _ => None,
                        },
                        Some(NumStage::AfterMinus) => match b {
                            b'0' => Some(NumStage::LeadingZero),
                            b'1'..=b'9' => Some(NumStage::IntDigits),
                            _ => None,
                        },
                        Some(NumStage::LeadingZero) => match b {
                            b'.' if !integer_only => Some(NumStage::AfterDot),
                            b'e' | b'E' if !integer_only => Some(NumStage::AfterExp),
                            _ => None,
                        },
                        Some(NumStage::IntDigits) => match b {
                            b'0'..=b'9' => Some(NumStage::IntDigits),
                            b'.' if !integer_only => Some(NumStage::AfterDot),
                            b'e' | b'E' if !integer_only => Some(NumStage::AfterExp),
                            _ => None,
                        },
                        Some(NumStage::AfterDot) => match b {
                            b'0'..=b'9' => Some(NumStage::FracDigits),
                            _ => None,
                        },
                        Some(NumStage::FracDigits) => match b {
                            b'0'..=b'9' => Some(NumStage::FracDigits),
                            b'e' | b'E' => Some(NumStage::AfterExp),
                            _ => None,
                        },
                        Some(NumStage::AfterExp) => match b {
                            b'+' | b'-' => Some(NumStage::AfterExpSign),
                            b'0'..=b'9' => Some(NumStage::ExpDigits),
                            _ => None,
                        },
                        Some(NumStage::AfterExpSign) => match b {
                            b'0'..=b'9' => Some(NumStage::ExpDigits),
                            _ => None,
                        },
                        Some(NumStage::ExpDigits) => match b {
                            b'0'..=b'9' => Some(NumStage::ExpDigits),
                            _ => None,
                        },
                    };
                    if let Some(ns) = next_stage {
                        self.state = ToolState::InParamValue {
                            name,
                            val: ToolValState::Number {
                                integer_only,
                                stage: Some(ns),
                                leading_ws: false,
                                closing,
                            },
                        };
                        true
                    } else {
                        false
                    }
                }
                ToolValState::Json { mut fsm, mut closing } => {
                    if !closing.is_empty() || (fsm.is_complete() && b == b'<') {
                        return match Self::step_closing(&mut closing, b) {
                            Ok(true) => {
                                self.seen_params.insert(name);
                                self.state = ToolState::Outside { tail: Vec::with_capacity(32) };
                                true
                            }
                            Ok(false) => {
                                self.state = ToolState::InParamValue {
                                    name,
                                    val: ToolValState::Json { fsm, closing },
                                };
                                true
                            }
                            Err(()) => false,
                        };
                    }
                    if fsm.step(b) {
                        self.state = ToolState::InParamValue {
                            name,
                            val: ToolValState::Json { fsm, closing },
                        };
                        true
                    } else {
                        false
                    }
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_nested_json_token_by_token() {
        let mut fsm = JsonFsm::new(true);
        assert!(!fsm.can_accept_bytes(b"```json"));
        assert!(!fsm.can_accept_bytes(b"[1, 2]"));
        let tokens = [
            "{\"invoice\": ",
            "\"INV-2026\"",
            ", \"items\": [",
            "1, 2.5, true, false, null",
            "], \"total\": -3618.26e0",
            "}",
        ];
        for t in tokens {
            assert!(!fsm.is_complete());
            assert!(fsm.can_accept_bytes(t.as_bytes()), "rejected valid token {t:?}");
            assert!(fsm.advance_bytes(t.as_bytes()));
        }
        assert!(fsm.is_complete());
        assert!(!fsm.can_accept_bytes(b"extra"));
        assert!(fsm.can_accept_bytes(b"\n "));
    }

    #[test]
    fn rejects_trailing_commas_and_unescaped_newlines() {
        let mut fsm = JsonFsm::new(true);
        assert!(fsm.advance_bytes(b"{\"a\": 1,"));
        assert!(!fsm.can_accept_bytes(b"}"));
        assert!(fsm.advance_bytes(b" \"b\": \"hi"));
        assert!(!fsm.can_accept_bytes(b"\n\""));
        assert!(fsm.can_accept_bytes(b"\\n\"}"));
    }

    #[test]
    fn enforces_strict_json_schema_properties_required_enums_and_types() {
        let schema = json!({
            "type": "object",
            "properties": {
                "category": { "type": "string", "enum": ["invoice", "receipt", "contract"] },
                "count": { "type": "integer" },
                "paid": { "type": "boolean" },
                "tags": { "type": "array", "items": { "type": "string" } }
            },
            "required": ["category", "count", "paid"],
            "additionalProperties": false
        });
        let mut fsm = JsonFsm::from_json_schema_value(&schema);
        // Reject unknown key!
        assert!(!fsm.can_accept_bytes(b"{\"unknown\": 1}"));
        // Reject premature close before required fields!
        assert!(!fsm.can_accept_bytes(b"{}"));
        assert!(fsm.advance_bytes(b"{\"category\": "));
        // Reject invalid enum value and wrong type!
        assert!(!fsm.can_accept_bytes(b"123"));
        assert!(!fsm.can_accept_bytes(b"\"memo\""));
        assert!(fsm.advance_bytes(b"\"invoice\", \"count\": "));
        // Reject float for integer!
        assert!(!fsm.can_accept_bytes(b"3.14"));
        assert!(fsm.advance_bytes(b"42, "));
        // Still missing required "paid" -> cannot close!
        assert!(!fsm.can_accept_bytes(b"\"tags\": []}"));
        assert!(fsm.advance_bytes(b"\"paid\": true, \"tags\": [\"tax\", \"2026\"]}"));
        assert!(fsm.is_complete());
    }

    #[test]
    fn enforces_atem_tool_call_parameter_schema() {
        let tool = json!({
            "type": "function",
            "function": {
                "name": "set_thermostat",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "room": { "type": "string" },
                        "mode": { "type": "string", "enum": ["heat", "cool", "auto"] },
                        "target_temp": { "type": "integer" },
                        "eco": { "type": "boolean" }
                    },
                    "required": ["room", "mode", "target_temp"],
                    "additionalProperties": false
                }
            }
        });
        let (_, schema) = ToolParamSchema::from_tool_json(&tool).unwrap();
        let mut fsm = ToolCallFsm::new(schema);
        assert!(fsm.advance_bytes(b"<atem:function_calls>\n<atem:invoke name=\"set_thermostat\">\n"));
        // Reject closing before required params!
        assert!(!fsm.can_accept_bytes(b"</atem:invoke>"));
        // Reject unknown parameter name!
        assert!(!fsm.can_accept_bytes(b"<atem:parameter name=\"bogus\">"));
        // Accept valid free-string room
        assert!(fsm.advance_bytes(b"<atem:parameter name=\"room\">living room</atem:parameter>\n"));
        // Reject invalid enum value!
        assert!(fsm.advance_bytes(b"<atem:parameter name=\"mode\">"));
        assert!(!fsm.can_accept_bytes(b"turbo</atem:parameter>"));
        assert!(fsm.advance_bytes(b"heat</atem:parameter>\n"));
        // Reject float for integer!
        assert!(fsm.advance_bytes(b"<atem:parameter name=\"target_temp\">"));
        assert!(!fsm.can_accept_bytes(b"21.5</atem:parameter>"));
        assert!(fsm.advance_bytes(b"21</atem:parameter>\n"));
        // Reject invalid boolean!
        assert!(fsm.advance_bytes(b"<atem:parameter name=\"eco\">"));
        assert!(!fsm.can_accept_bytes(b"yes</atem:parameter>"));
        assert!(fsm.advance_bytes(b"true</atem:parameter>\n"));
        // Now all required params seen -> closing invoke is allowed!
        assert!(fsm.advance_bytes(b"</atem:invoke>\n</atem:function_calls>"));
        assert!(fsm.required_complete());
    }

    #[test]
    fn accepts_split_multibyte_utf8_checkboxes_and_emoji_in_json_and_tool_fsm() {
        let schema = json!({
            "type": "object",
            "properties": {
                "status": { "type": "string", "enum": ["✅ Done", "☐ Todo"] },
                "note": { "type": "string" }
            },
            "required": ["status", "note"],
            "additionalProperties": false
        });
        let mut fsm = JsonFsm::from_json_schema_value(&schema);
        assert!(fsm.advance_bytes(b"{\"status\": \""));
        // Split ✅ (E2 9C 85) across two tokens inside a strict enum string!
        assert!(fsm.advance_bytes(&[0xE2, 0x9C]));
        assert!(fsm.advance_bytes(b"\x85 Done\", \"note\": \""));
        // Split 🚀 (F0 9F 9A 80) across four single-byte tokens in free string!
        assert!(fsm.advance_bytes(&[0xF0]));
        assert!(fsm.advance_bytes(&[0x9F]));
        assert!(fsm.advance_bytes(&[0x9A]));
        assert!(fsm.advance_bytes(b"\x80\"}"));
        assert!(fsm.is_complete());

        let tool = json!({
            "type": "function",
            "function": {
                "name": "update_task",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "state": { "type": "string", "enum": ["☑ Checked", "☐ Open"] },
                        "label": { "type": "string" }
                    },
                    "required": ["state", "label"],
                    "additionalProperties": false
                }
            }
        });
        let (_, tschema) = ToolParamSchema::from_tool_json(&tool).unwrap();
        let mut tfsm = ToolCallFsm::new(tschema);
        assert!(tfsm.advance_bytes(b"<atem:invoke name=\"update_task\"><atem:parameter name=\"state\">"));
        assert!(tfsm.advance_bytes(&[0xE2, 0x98]));
        assert!(tfsm.advance_bytes(b"\x91 Checked</atem:parameter><atem:parameter name=\"label\">"));
        assert!(tfsm.advance_bytes(b"Ship \xF0\x9F"));
        assert!(tfsm.advance_bytes(b"\x9A\x80</atem:parameter></atem:invoke>"));
        assert!(tfsm.required_complete());
    }

    #[test]
    fn enforces_nullable_multitype_union_anyof_const_and_local_refs() {
        // Direct nullable string: accepts string & null, strictly rejects integers/booleans/objects!
        let nullable_str = json!({ "type": ["string", "null"] });
        let mut fsm_s = JsonFsm::from_json_schema_value(&nullable_str);
        assert!(fsm_s.can_accept_bytes(b"\"ok\""));
        assert!(fsm_s.can_accept_bytes(b"null"));
        assert!(!fsm_s.can_accept_bytes(b"42"));
        assert!(!fsm_s.can_accept_bytes(b"true"));
        assert!(!fsm_s.can_accept_bytes(b"{}"));
        assert!(fsm_s.advance_bytes(b"null"));
        assert!(fsm_s.is_complete());

        // Nested object with nullable property, local #/$defs $ref, const, and anyOf!
        let complex = json!({
            "$defs": {
                "Status": { "type": "string", "enum": ["open", "closed"] }
            },
            "type": "object",
            "properties": {
                "version": { "const": 2 },
                "note": { "type": ["string", "null"] },
                "status": { "$ref": "#/$defs/Status" },
                "tag": {
                    "anyOf": [
                        { "type": "string", "enum": ["a", "b"] },
                        { "type": "null" }
                    ]
                }
            },
            "required": ["version", "note", "status", "tag"],
            "additionalProperties": false
        });
        let mut fsm = JsonFsm::from_json_schema_value(&complex);
        assert!(fsm.advance_bytes(b"{\"version\": "));
        assert!(!fsm.can_accept_bytes(b"3"));
        assert!(fsm.advance_bytes(b"2, \"note\": "));
        assert!(!fsm.can_accept_bytes(b"42"));
        assert!(fsm.advance_bytes(b"null, \"status\": "));
        assert!(!fsm.can_accept_bytes(b"\"pending\""));
        assert!(fsm.advance_bytes(b"\"open\", \"tag\": "));
        assert!(!fsm.can_accept_bytes(b"\"c\""));
        assert!(!fsm.can_accept_bytes(b"99"));
        assert!(fsm.advance_bytes(b"\"b\"}"));
        assert!(fsm.is_complete());
    }
}
