//! JSON Schema compiler for hard constrained decoding.
//!
//! A schema is compiled once into a flat arena of [`Node`]s. The compiler either *enforces* a
//! keyword or *refuses* the schema: it never ignores a constraint silently, because a client that
//! asked for `maximum: 10` and got `42` has no way to notice. (Tool schemas are compiled in
//! [`SchemaOptions::lenient`] mode instead, where unsupported keywords are treated as hints.)
//!
//! Three whole-schema checks run after compilation, so that the matcher in `json_fsm` can rely on
//! them at every byte:
//! - references and unions that loop without consuming any text are rejected,
//! - `oneOf` alternatives must be provably exclusive,
//! - every reachable node must have at least one finite value (no dead ends).

use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{Map, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

pub(crate) type NodeId = u32;

/// Hard cap on compiled schema nodes, so compilation stays O(schema size).
pub const MAX_SCHEMA_NODES: usize = 4096;
/// Maximum JSON container nesting depth the matcher will open.
pub const MAX_JSON_DEPTH: u32 = 256;
/// Maximum alternatives in one flattened `anyOf` / `oneOf` / `type` union.
pub const MAX_UNION_ALTERNATIVES: usize = 256;
/// Maximum nesting of compile/merge calls (bounds stack use on hostile input).
const MAX_COMPILE_DEPTH: usize = 192;
/// Largest magnitude tracked for bounded integers (fits comfortably in `i128`).
pub(crate) const INT_LIMIT: i128 = 1_000_000_000_000_000_000_000_000_000_000;
/// Maximum digits accepted in a number that has bounds.
pub(crate) const MAX_BOUNDED_DIGITS: u32 = 30;

pub(crate) const ANY: NodeId = 0;
pub(crate) const ANY_OBJECT: NodeId = 1;
pub(crate) const ANY_ARRAY: NodeId = 2;
pub(crate) const ANY_STRING: NodeId = 3;
pub(crate) const ANY_NUMBER: NodeId = 4;

const UNPRODUCTIVE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, Default)]
pub struct SchemaOptions {
    /// Treat an object that lists `properties` but omits `additionalProperties` as closed.
    /// Standard JSON Schema leaves it open; OpenAI `strict: true` schemas are always closed.
    pub closed_by_default: bool,
    /// Ignore unsupported keywords instead of refusing the schema (used for tool parameters).
    pub lenient: bool,
}

/// Sorted, de-duplicated byte strings supporting O(log n) prefix narrowing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct StrSet {
    pub items: Vec<Box<[u8]>>,
}

impl StrSet {
    pub fn new<I: IntoIterator<Item = Vec<u8>>>(items: I) -> Self {
        let set: BTreeSet<Vec<u8>> = items.into_iter().collect();
        Self {
            items: set.into_iter().map(Vec::into_boxed_slice).collect(),
        }
    }

    pub fn full(&self) -> StrRange {
        StrRange { lo: 0, hi: self.items.len() as u32, pos: 0 }
    }

    /// Narrow `r` (whose members all share their first `r.pos` bytes) to members continuing with `b`.
    pub fn narrow(&self, r: StrRange, b: u8) -> StrRange {
        let pos = r.pos as usize;
        let slice = &self.items[r.lo as usize..r.hi as usize];
        // Members of length `pos` sort first; `None < Some(_)` keeps the ordering consistent.
        let start = slice.partition_point(|s| s.get(pos).copied() < Some(b));
        let len = slice[start..].partition_point(|s| s.get(pos).copied() == Some(b));
        StrRange {
            lo: r.lo + start as u32,
            hi: r.lo + (start + len) as u32,
            pos: r.pos + 1,
        }
    }

    /// Index of the member that is exactly the text matched so far, if any.
    pub fn exact(&self, r: StrRange) -> Option<usize> {
        if r.lo < r.hi && self.items[r.lo as usize].len() == r.pos as usize {
            Some(r.lo as usize)
        } else {
            None
        }
    }

    pub fn find(&self, s: &[u8]) -> Option<usize> {
        self.items.binary_search_by(|x| x.as_ref().cmp(s)).ok()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StrRange {
    pub lo: u32,
    pub hi: u32,
    pub pos: u32,
}

impl StrRange {
    pub fn is_empty(&self) -> bool {
        self.lo >= self.hi
    }
    pub fn indices(&self) -> std::ops::Range<usize> {
        self.lo as usize..self.hi as usize
    }
}

/// The number `mant * 10^exp`, without rounding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Decimal {
    pub mant: i128,
    pub exp: i32,
}

impl Decimal {
    /// Whole numbers up to 64 bits are exact. JSON parsing has already turned any other number into an `f64`: that
    /// is the shortest decimal number with the same `f64`, which is what the schema says if it uses 15 digits or fewer.
    pub fn new(v: &Value) -> Option<Self> {
        if let Some(mant) = exact_integer(v) {
            return Some(Self { mant, exp: 0 });
        }
        let text = format!("{:e}", v.as_f64().filter(|f| f.is_finite())?);
        let (digits, exp) = text.split_once('e')?;
        let places = digits.split_once('.').map_or(0, |(_, d)| d.len() as i32);
        Some(Self { mant: digits.replace('.', "").parse().ok()?, exp: exp.parse::<i32>().ok()? - places })
    }

    pub fn compare(self, other: Self) -> Ordering {
        let (a, b) = (self.mant, other.mant);
        if a.signum() != b.signum() || a == 0 {
            return a.signum().cmp(&b.signum());
        }
        if self.exp < other.exp {
            return other.compare(self).reverse();
        }
        let scaled = 10i128.checked_pow((self.exp - other.exp) as u32).and_then(|p| a.checked_mul(p));
        // Too large for an `i128` is beyond whatever the other one is.
        scaled.map_or(a.cmp(&0), |a| a.cmp(&b))
    }

    /// The largest whole number up to `self * 10^places`, and whether it is exactly that. Limited to what an `i128` holds.
    pub fn floor_at(self, places: u32) -> (i128, bool) {
        let exp = self.exp + places as i32;
        let power = 10i128.checked_pow(exp.unsigned_abs());
        if self.mant == 0 {
            return (0, true);
        }
        match (exp >= 0, power) {
            (true, Some(p)) if self.mant.checked_mul(p).is_some() => (self.mant * p, true),
            (true, _) => (if self.mant > 0 { i128::MAX } else { i128::MIN }, false),
            (false, Some(p)) => (self.mant.div_euclid(p), self.mant.rem_euclid(p) == 0),
            (false, None) => (if self.mant > 0 { 0 } else { -1 }, false),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bound {
    pub exact: Decimal,
    /// The same, rounded.
    pub value: f64,
    pub exclusive: bool,
    /// Whether `exact` is what the schema says. Parsing has already rounded large numbers with a fraction or an exponent.
    pub sure: bool,
}

impl Bound {
    fn new(v: &Value, exclusive: bool) -> Option<Self> {
        let value = v.as_f64()?;
        Some(Self { exact: Decimal::new(v)?, value, exclusive, sure: exact_integer(v).is_some() || value.abs() < EXACT_F64 })
    }

    fn whole(mant: i128) -> Self {
        Self { exact: Decimal { mant, exp: 0 }, value: mant as f64, exclusive: false, sure: true }
    }

    /// Whether every number up to `self` is below every number from `lower` on. `false` also if that isn't certain.
    fn surely_below(self, lower: Self) -> bool {
        // Rounding keeps the order, so only a tie can hide a difference.
        (self.value != lower.value || (self.sure && lower.sure)) && match self.exact.compare(lower.exact) {
            Ordering::Less => true,
            order => order == Ordering::Equal && (self.exclusive || lower.exclusive),
        }
    }

    pub fn negated(self) -> Self {
        Self { exact: Decimal { mant: -self.exact.mant, ..self.exact }, value: -self.value, ..self }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct NumberSpec {
    pub integer: bool,
    /// What the schema allows. For integers these are the first and the last whole number.
    pub min: Option<Bound>,
    pub max: Option<Bound>,
    /// What is written for integers, set only if the schema constrains them.
    pub int: Option<IntSpec>,
}

/// Inclusive bounds and step. The bounds can be narrower than the schema's, so that clients read the numbers exactly.
/// They must never serve as proof that a schema does not allow a number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IntSpec {
    pub min: i128,
    pub max: i128,
    pub step: i128,
}

impl NumberSpec {
    pub fn is_bounded(&self) -> bool {
        self.min.is_some() || self.max.is_some() || self.int.is_some()
    }

    /// True if the number `v` is certainly outside these limits.
    fn surely_rejects(&self, v: &Value) -> bool {
        let Some(f) = v.as_f64() else { return false };
        if self.integer && f.fract() != 0.0 {
            return true;
        }
        if let Some(i) = self.int {
            let whole = exact_integer(v).or_else(|| (f.abs() < EXACT_F64).then_some(f as i128));
            if whole.is_some_and(|x| x % i.step != 0) {
                return true;
            }
        }
        let only = Bound::new(v, false);
        self.surely_apart(&NumberSpec { min: only, max: only, ..Default::default() })
    }

    /// True if no number is certainly within both limits.
    fn surely_apart(&self, other: &Self) -> bool {
        let below = |hi: Option<Bound>, lo: Option<Bound>| hi.zip(lo).is_some_and(|(hi, lo)| hi.surely_below(lo));
        below(self.max, other.min) || below(other.max, self.min)
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct StringSpec {
    /// `enum` / `const` values, or `None` for free text.
    pub set: Option<Arc<StrSet>>,
    /// Length limits in Unicode code points (always unset when `set` is present).
    pub min_len: u32,
    pub max_len: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ArraySpec {
    pub prefix: Vec<NodeId>,
    /// Schema for elements after `prefix`; `None` forbids them.
    pub items: Option<NodeId>,
    pub min: u32,
    pub max: Option<u32>,
}

impl ArraySpec {
    pub fn element(&self, index: u32) -> Option<NodeId> {
        if self.max.is_some_and(|m| index >= m) {
            return None;
        }
        self.prefix.get(index as usize).copied().or(self.items)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ObjectSpec {
    pub keys: StrSet,
    /// Value schema per key (aligned with `keys`); `None` marks a key that may never appear.
    pub vals: Vec<Option<NodeId>>,
    pub required: Vec<bool>,
    pub n_required: u32,
    /// Schema for other keys; `None` forbids them.
    pub additional: Option<NodeId>,
    pub min_props: u32,
    pub max_props: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Node {
    Any,
    Null,
    /// `None` accepts both booleans.
    Bool(Option<bool>),
    Number(NumberSpec),
    /// Exact number spellings from `enum` / `const`.
    NumberLiteral(Arc<StrSet>),
    String(StringSpec),
    Array(ArraySpec),
    Object(ObjectSpec),
    Union(Vec<NodeId>),
    Ref(NodeId),
}

/// A schema compiled for `JsonFsm`.
#[derive(Debug)]
pub struct CompiledSchema {
    pub(crate) nodes: Vec<Node>,
    /// For every node, the concrete (non-union, non-reference) alternatives a value may start as.
    pub(crate) leaves: Vec<Box<[NodeId]>>,
    /// Fewest nested containers needed to complete a value of each node.
    pub(crate) min_depth: Vec<u32>,
    pub(crate) root: NodeId,
}

impl CompiledSchema {
    /// Compile with standard JSON Schema semantics (unlisted keys are allowed unless forbidden).
    pub fn compile(schema: &Value) -> Result<Arc<Self>> {
        Self::compile_with(schema, SchemaOptions::default())
    }

    pub fn compile_with(schema: &Value, opts: SchemaOptions) -> Result<Arc<Self>> {
        Self::compile_within(schema, schema, opts)
    }

    /// Compile `schema`, resolving local `$ref`s against `document`.
    pub fn compile_within(document: &Value, schema: &Value, opts: SchemaOptions) -> Result<Arc<Self>> {
        let mut c = Compiler::new(document, opts);
        c.check_shapes(schema, 0)?;
        while let Some(target) = c.unchecked.pop() {
            c.check_shapes(target, 0)?;
        }
        let root = if std::ptr::eq(document, schema) {
            c.compile_ref("#")?
        } else {
            c.compile(schema)?
        };
        c.finish(root).map(Arc::new)
    }

    /// Any JSON value, or any JSON object.
    pub fn any(require_object: bool) -> Arc<Self> {
        let c = Compiler::new(&Value::Null, SchemaOptions::default());
        let root = if require_object { ANY_OBJECT } else { ANY };
        Arc::new(c.finish(root).expect("built-in schema is valid"))
    }

    /// Number of compiled nodes, not counting the built-in ones.
    pub fn compiled_node_count(&self) -> usize {
        self.nodes.len() - Compiler::BUILTIN_NODES
    }
}

// -----------------------------------------------------------------------------
// Compiler
// -----------------------------------------------------------------------------

const OBJECT_KEYWORDS: &[&str] = &[
    "properties", "required", "additionalProperties", "minProperties", "maxProperties",
    "patternProperties", "propertyNames", "dependentRequired", "dependentSchemas", "dependencies",
    "unevaluatedProperties",
];
const ARRAY_KEYWORDS: &[&str] = &[
    "items", "prefixItems", "additionalItems", "minItems", "maxItems", "uniqueItems", "contains",
    "minContains", "maxContains", "unevaluatedItems",
];
const STRING_KEYWORDS: &[&str] = &["minLength", "maxLength", "pattern"];
const NUMBER_KEYWORDS: &[&str] = &[
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
];

const COUNT_KEYWORDS: &[&str] = &[
    "minLength", "maxLength", "minItems", "maxItems", "minContains", "maxContains", "minProperties", "maxProperties",
];
/// Keywords with one schema as their value, and with an object that has a schema for each name.
const ONE_SCHEMA: &[&str] = &[
    "additionalItems", "additionalProperties", "unevaluatedItems", "unevaluatedProperties", "contains", "propertyNames",
    "not", "if", "then", "else",
];
const NAMED_SCHEMAS: &[&str] = &["properties", "patternProperties", "dependentSchemas", "$defs", "definitions"];
const TYPES: &[&str] = &["null", "boolean", "integer", "number", "string", "array", "object"];

/// Keywords that restrict values. Everything else (`title`, `format`, `x-...`, unknown names) is an
/// annotation, which JSON Schema 2020-12 says to ignore.
fn is_constraint(k: &str) -> bool {
    matches!(
        k,
        "$ref" | "$dynamicRef" | "$recursiveRef" | "allOf" | "anyOf" | "oneOf" | "not" | "if"
            | "then" | "else" | "const" | "enum" | "type"
    ) || OBJECT_KEYWORDS.contains(&k)
        || ARRAY_KEYWORDS.contains(&k)
        || STRING_KEYWORDS.contains(&k)
        || NUMBER_KEYWORDS.contains(&k)
}

struct Compiler<'a> {
    document: &'a Value,
    opts: SchemaOptions,
    nodes: Vec<Node>,
    refs: HashMap<String, NodeId>,
    /// The schemas that `check_shapes` has seen, by address, and the targets of `$ref`s it still has to see.
    checked: HashSet<*const Value>,
    unchecked: Vec<&'a Value>,
    one_ofs: Vec<Vec<NodeId>>,
    budget: usize,
    depth: usize,
}

impl<'a> Compiler<'a> {
    const BUILTIN_NODES: usize = 5;

    fn new(document: &'a Value, opts: SchemaOptions) -> Self {
        let nodes = vec![
            Node::Any,
            Node::Object(ObjectSpec {
                keys: StrSet::default(),
                vals: Vec::new(),
                required: Vec::new(),
                n_required: 0,
                additional: Some(ANY),
                min_props: 0,
                max_props: None,
            }),
            Node::Array(ArraySpec { prefix: Vec::new(), items: Some(ANY), min: 0, max: None }),
            Node::String(StringSpec::default()),
            Node::Number(NumberSpec::default()),
        ];
        debug_assert_eq!(nodes.len(), Self::BUILTIN_NODES);
        Self {
            document,
            opts,
            nodes,
            refs: HashMap::new(),
            checked: HashSet::new(),
            unchecked: Vec::new(),
            one_ofs: Vec::new(),
            budget: MAX_SCHEMA_NODES,
            depth: 0,
        }
    }

    fn push(&mut self, node: Node) -> Result<NodeId> {
        self.spend()?;
        self.nodes.push(node);
        Ok((self.nodes.len() - 1) as NodeId)
    }

    fn spend(&mut self) -> Result<()> {
        ensure!(
            self.budget > 0,
            "JSON Schema exceeded maximum compiled node limit ({MAX_SCHEMA_NODES})"
        );
        self.budget -= 1;
        Ok(())
    }

    /// Refuse the schema, or accept `Any` in lenient mode.
    fn unsupported(&self, msg: String) -> Result<NodeId> {
        if self.opts.lenient {
            Ok(ANY)
        } else {
            bail!("unsupported JSON Schema: {msg}")
        }
    }

    fn lookup_ref(&self, r: &str) -> Result<&'a Value> {
        let Some(ptr) = r.strip_prefix('#') else {
            bail!("unsupported non-local JSON Schema $ref: {r}");
        };
        if ptr.is_empty() {
            return Ok(self.document);
        }
        ensure!(ptr.starts_with('/'), "unsupported JSON Schema $ref (only `#/...` pointers): {r}");
        self.document
            .pointer(&percent_decode(ptr))
            .ok_or_else(|| anyhow!("unresolved JSON Schema $ref: {r}"))
    }

    /// Compile the target of a local `$ref` once; recursive uses link back to the same node.
    fn compile_ref(&mut self, r: &str) -> Result<NodeId> {
        if let Some(&id) = self.refs.get(r) {
            return Ok(id);
        }
        let target = match self.lookup_ref(r) {
            Ok(t) => t,
            Err(_) if self.opts.lenient => return Ok(ANY),
            Err(e) => return Err(e),
        };
        // Until it resolves, the slot matches nothing. If the target turns out to be impossible, any
        // node that already links here is then pruned instead of accepting everything.
        let slot = self.push(Node::Union(Vec::new()))?;
        self.refs.insert(r.to_string(), slot);
        let id = self.compile(target)?;
        self.nodes[slot as usize] = Node::Ref(id);
        Ok(slot)
    }

    fn compile(&mut self, schema: &Value) -> Result<NodeId> {
        self.spend()?;
        ensure!(self.depth < MAX_COMPILE_DEPTH, "JSON Schema is nested too deeply");
        self.depth += 1;
        let out = match schema {
            Value::Bool(true) => Ok(ANY),
            Value::Bool(false) => Err(Unsatisfiable("schema is `false`".into()).into()),
            Value::Object(m) => self.compile_map(m),
            _ => Err(anyhow!("JSON Schema must be an object or a boolean")),
        };
        self.depth -= 1;
        out
    }

    /// Compile an optional part of a schema; `None` if nothing can ever match it.
    fn compile_optional(&mut self, schema: &Value) -> Result<Option<NodeId>> {
        match self.compile(schema) {
            Ok(id) => Ok(Some(id)),
            Err(e) if e.is::<Unsatisfiable>() => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Refuse a schema if a keyword anywhere in it has a value of the wrong type. Reading such a keyword as if it were
    /// not there would accept anything.
    ///
    /// This looks at the schema as it was written, before anything is combined: a part that turns out to be impossible
    /// is dropped, and a mistake in it would go unnoticed. Only places where a schema belongs are visited, so what is in
    /// `enum`, `const`, `default` or `examples` stays plain data. The targets of `$ref`s are noted for later, because
    /// they can be anywhere in the document.
    fn check_shapes(&mut self, schema: &Value, depth: usize) -> Result<()> {
        if self.opts.lenient || !self.checked.insert(schema) {
            return Ok(());
        }
        ensure!(depth < MAX_COMPILE_DEPTH, "JSON Schema is nested too deeply");
        let Some(m) = schema.as_object() else { return Ok(()) };
        let is_schema = |v: &Value| v.is_object() || v.is_boolean();
        let list_of = |v: &Value, test: &dyn Fn(&Value) -> bool| v.as_array().is_some_and(|x| x.iter().all(test));
        let some_of = |v: &Value, test: &dyn Fn(&Value) -> bool| list_of(v, test) && v != &Value::Array(Vec::new());
        let is_type = |v: &Value| v.as_str().is_some_and(|t| TYPES.contains(&t));
        for (k, v) in m {
            let (ok, expected) = match k.as_str() {
                "$ref" | "pattern" => (v.is_string(), "a string"),
                "enum" => (v.is_array(), "a list"),
                "required" => (list_of(v, &Value::is_string), "a list of strings"),
                "type" => (is_type(v) || some_of(v, &is_type), "the name of a JSON type or a list of them"),
                "allOf" | "anyOf" | "oneOf" | "prefixItems" => (some_of(v, &is_schema), "a list of at least one schema"),
                // Generators write `items: []` for the empty tuple. The old drafts don't allow it, but it is clear.
                "items" => (is_schema(v) || list_of(v, &is_schema), "a schema or a list of schemas"),
                k if ONE_SCHEMA.contains(&k) => (is_schema(v), "a schema"),
                k if NAMED_SCHEMAS.contains(&k) => (v.as_object().is_some_and(|p| p.values().all(is_schema)), "an object of schemas"),
                "uniqueItems" => (v.is_boolean(), "true or false"),
                "exclusiveMinimum" | "exclusiveMaximum" => (v.is_number() || v.is_boolean(), "a number"),
                "minimum" | "maximum" => (v.is_number(), "a number"),
                "multipleOf" => (v.as_f64().is_some_and(|x| x > 0.0), "a number above 0"),
                k if COUNT_KEYWORDS.contains(&k) => (get_count(m, k).is_ok(), "a whole number, 0 or more"),
                _ => continue,
            };
            ensure!(ok, "invalid JSON Schema: `{k}` must be {expected}");
            match k.as_str() {
                // One that leads nowhere is only a mistake if it is used.
                "$ref" => self.unchecked.extend(v.as_str().and_then(|r| self.lookup_ref(r).ok())),
                "allOf" | "anyOf" | "oneOf" | "prefixItems" | "items" if v.is_array() => {
                    v.as_array().into_iter().flatten().try_for_each(|part| self.check_shapes(part, depth + 1))?
                }
                k if NAMED_SCHEMAS.contains(&k) => {
                    v.as_object().into_iter().flatten().try_for_each(|(_, part)| self.check_shapes(part, depth + 1))?
                }
                k if k == "items" || ONE_SCHEMA.contains(&k) => self.check_shapes(v, depth + 1)?,
                _ => {}
            }
        }
        Ok(())
    }

    fn compile_map(&mut self, m: &Map<String, Value>) -> Result<NodeId> {
        if let Some(r) = m.get("$ref").and_then(Value::as_str) {
            let rest = constraints_without(m, "$ref");
            if rest.is_empty() {
                return self.compile_ref(r);
            }
            let Ok(target) = self.lookup_ref(r) else {
                return self.unsupported(format!("cannot resolve $ref {r}"));
            };
            let target = self.part(target)?;
            let merged = self.merge(&target, &Value::Object(rest))?;
            return self.compile(&merged);
        }
        for kw in ["$dynamicRef", "$recursiveRef", "not", "if"] {
            if m.contains_key(kw) && !self.opts.lenient {
                bail!("unsupported JSON Schema keyword `{kw}`");
            }
        }
        if let Some(parts) = m.get("allOf").and_then(Value::as_array) {
            let mut merged = Value::Object(constraints_without(m, "allOf"));
            for p in parts {
                merged = match self.part(p).and_then(|p| self.merge(&merged, &p)) {
                    Ok(v) => v,
                    Err(_) if self.opts.lenient => merged,
                    Err(e) => return Err(e),
                };
            }
            return self.compile(&merged);
        }
        for kw in ["anyOf", "oneOf"] {
            let Some(parts) = m.get(kw).and_then(Value::as_array) else { continue };
            ensure!(!parts.is_empty(), "JSON Schema `{kw}` must list at least one alternative");
            let base = constraints_without(m, kw);
            let mut ids = Vec::with_capacity(parts.len());
            for p in parts {
                let compiled = if base.is_empty() {
                    self.compile(p)
                } else {
                    self.part(p).and_then(|p| self.merge(&Value::Object(base.clone()), &p)).and_then(|v| self.compile(&v))
                };
                match compiled {
                    Ok(id) => ids.push(id),
                    // An alternative that contradicts its siblings can never match: drop it.
                    Err(e) if e.is::<Unsatisfiable>() => {}
                    Err(e) => return Err(e),
                }
            }
            if ids.is_empty() {
                return Err(Unsatisfiable(format!("no `{kw}` alternative can match")).into());
            }
            if kw == "oneOf" && ids.len() > 1 {
                self.one_ofs.push(ids.clone());
            }
            return self.union(ids);
        }

        if let Some(v) = m.get("const") {
            if m.get("enum").and_then(Value::as_array).is_some_and(|e| !e.iter().any(|x| same_value(x, v))) {
                return Err(Unsatisfiable("`const` is not listed in `enum`".into()).into());
            }
            return self.compile_literals(m, std::slice::from_ref(v));
        }
        if let Some(vals) = m.get("enum").and_then(Value::as_array) {
            return self.compile_literals(m, vals);
        }

        match m.get("type") {
            Some(Value::String(t)) => self.compile_type(t, m),
            Some(Value::Array(ts)) => {
                let mut ids = Vec::with_capacity(ts.len());
                for t in ts {
                    let t = t.as_str().ok_or_else(|| anyhow!("JSON Schema `type` must list strings"))?;
                    ids.push(self.compile_type(t, m)?);
                }
                ensure!(!ids.is_empty(), "JSON Schema `type` must not be empty");
                self.union(ids)
            }
            Some(_) => bail!("JSON Schema `type` must be a string or a list of strings"),
            None => {
                // Without `type`, infer it from the keywords used, which is what authors mean.
                let has = |kws: &[&str]| kws.iter().any(|k| m.contains_key(*k));
                if has(OBJECT_KEYWORDS) {
                    self.compile_type("object", m)
                } else if has(ARRAY_KEYWORDS) {
                    self.compile_type("array", m)
                } else if has(STRING_KEYWORDS) {
                    self.compile_type("string", m)
                } else if has(NUMBER_KEYWORDS) {
                    self.compile_type("number", m)
                } else {
                    Ok(ANY)
                }
            }
        }
    }

    fn union(&mut self, ids: Vec<NodeId>) -> Result<NodeId> {
        if ids.len() == 1 {
            Ok(ids[0])
        } else {
            self.push(Node::Union(ids))
        }
    }

    fn reject_keywords(&self, m: &Map<String, Value>, kws: &[&str]) -> Result<()> {
        if self.opts.lenient {
            return Ok(());
        }
        for kw in kws {
            if m.contains_key(*kw) {
                bail!("unsupported JSON Schema keyword `{kw}`");
            }
        }
        Ok(())
    }

    fn compile_type(&mut self, ty: &str, m: &Map<String, Value>) -> Result<NodeId> {
        match ty {
            "null" => self.push(Node::Null),
            "boolean" => self.push(Node::Bool(None)),
            "integer" | "number" => {
                let whole_step = m.get("multipleOf").and_then(Value::as_f64).is_some_and(|s| s.fract() == 0.0);
                let spec = self.number_spec(ty == "integer" || whole_step, m)?;
                self.push(Node::Number(spec))
            }
            "string" => {
                self.reject_keywords(m, &["pattern"])?;
                let min_len = get_count(m, "minLength")?.unwrap_or(0);
                let max_len = get_count(m, "maxLength")?;
                check_range("minLength", min_len, "maxLength", max_len)?;
                self.push(Node::String(StringSpec { set: None, min_len, max_len }))
            }
            "array" => {
                self.reject_keywords(m, &["contains", "unevaluatedItems"])?;
                if m.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
                    self.reject_keywords(m, &["uniqueItems"])?;
                }
                // 2020-12 spells tuples `prefixItems` + `items`; older drafts `items: [..]` + `additionalItems`.
                let (prefix_vals, rest) = match (m.get("prefixItems"), m.get("items")) {
                    (Some(Value::Array(p)), rest) => (p.as_slice(), rest),
                    (None, Some(Value::Array(p))) => (p.as_slice(), m.get("additionalItems")),
                    (_, rest) => (&[][..], rest),
                };
                let mut items = match rest {
                    None => Some(ANY),
                    Some(v) => self.compile_optional(v)?,
                };
                let mut prefix = Vec::with_capacity(prefix_vals.len());
                for p in prefix_vals {
                    match self.compile_optional(p)? {
                        Some(id) => prefix.push(id),
                        // Nothing fits this position, so the list has to stop before it.
                        None => {
                            items = None;
                            break;
                        }
                    }
                }
                let min = get_count(m, "minItems")?.unwrap_or(0);
                let max = get_count(m, "maxItems")?;
                check_range("minItems", min, "maxItems", max)?;
                self.push(Node::Array(ArraySpec { prefix, items, min, max }))
            }
            "object" => self.compile_object(m),
            other => bail!("unknown JSON Schema type `{other}`"),
        }
    }

    fn number_spec(&self, integer: bool, m: &Map<String, Value>) -> Result<NumberSpec> {
        let num = |k: &str| -> Result<Option<f64>> {
            match m.get(k) {
                None => Ok(None),
                // Draft 4 wrote `exclusiveMinimum: true` next to `minimum`.
                Some(Value::Bool(_)) if k.starts_with("exclusive") => Ok(None),
                Some(v) => v
                    .as_f64()
                    .filter(|f| f.is_finite())
                    .map(Some)
                    .ok_or_else(|| anyhow!("JSON Schema `{k}` must be a number")),
            }
        };
        let flag = |k: &str| m.get(k).and_then(Value::as_bool) == Some(true);
        let tighter = |a: Option<Bound>, b: Option<Bound>, want_max: bool| match (a, b) {
            (Some(x), Some(y)) => {
                let y_tighter = match y.exact.compare(x.exact) {
                    Ordering::Equal => y.exclusive,
                    order => (order == Ordering::Greater) == want_max,
                };
                Some(if y_tighter { y } else { x })
            }
            (x, y) => x.or(y),
        };
        let limit = |k: &str, exclusive: bool| -> Result<Option<Bound>> { Ok(num(k)?.and_then(|_| Bound::new(&m[k], exclusive))) };
        let min = tighter(limit("minimum", flag("exclusiveMinimum"))?, limit("exclusiveMinimum", true)?, true);
        let max = tighter(limit("maximum", flag("exclusiveMaximum"))?, limit("exclusiveMaximum", true)?, false);
        let step = num("multipleOf")?;
        ensure!(step.is_none_or(|s| s > 0.0), "JSON Schema `multipleOf` must be positive");

        if !integer {
            if step.is_some() {
                self.reject_keywords(m, &["multipleOf"])?;
            }
            if let (Some(lo), Some(hi)) = (min, max) {
                let order = lo.exact.compare(hi.exact);
                if order == Ordering::Greater || (order == Ordering::Equal && (lo.exclusive || hi.exclusive)) {
                    return Err(Unsatisfiable("`minimum` is above `maximum`".into()).into());
                }
            }
            let spec = NumberSpec { integer, min, max, int: None };
            ensure!(
                !spec.is_bounded() || crate::json_fsm::can_be_written(&spec),
                "unsupported JSON Schema limits: no number between them can be written in {MAX_BOUNDED_DIGITS} digits"
            );
            return Ok(spec);
        }

        if min.is_none() && max.is_none() && step.is_none() {
            return Ok(NumberSpec { integer, ..Default::default() });
        }
        // Preserve integer literals through intersection and rounding. Converting to f64 first
        // loses consecutive representable integers starting at 2^53.
        let bound = |key: &str, lower: bool, exclusive: bool| -> Result<i128> {
            let open = if lower { -INT_LIMIT } else { INT_LIMIT };
            let Some(f) = num(key)? else { return Ok(open) };
            let rounded = if let Some(x) = exact_integer(&m[key]) {
                x
            } else {
                ensure!(f.abs() < (1u64 << 53) as f64, "inexact JSON Schema integer bound `{key}`");
                if lower { f.ceil() as i128 } else { f.floor() as i128 }
            };
            Ok(if exclusive && f.fract() == 0.0 {
                if lower { rounded + 1 } else { rounded - 1 }
            } else { rounded })
        };
        let lo = bound("minimum", true, flag("exclusiveMinimum"))?.max(bound("exclusiveMinimum", true, true)?);
        let hi = bound("maximum", false, flag("exclusiveMaximum"))?.min(bound("exclusiveMaximum", false, true)?);
        let step = match step {
            None => 1,
            Some(x) if x.fract() == 0.0 => {
                if let Some(i) = exact_integer(&m["multipleOf"]) { i } else {
                    ensure!(x < (1u64 << 53) as f64, "inexact JSON Schema multipleOf");
                    x as i128
                }
            }
            Some(_) => {
                self.reject_keywords(m, &["multipleOf"])?;
                1
            }
        };
        let (min, max) = ((lo != -INT_LIMIT).then(|| Bound::whole(lo)), (hi != INT_LIMIT).then(|| Bound::whole(hi)));
        // Keep generated multiples in the portable exact range for floating-point JSON clients.
        if step > (1 << 53) { bail!("unsupported JSON Schema multipleOf above 2^53"); }
        let exact = if step > 1 { 1 << 53 } else { INT_LIMIT };
        let possible = first_multiple(lo, step) <= hi;
        let (lo, hi) = (lo.max(-exact), hi.min(exact));
        if first_multiple(lo, step) > hi {
            ensure!(!possible, "unsupported JSON Schema limits: only numbers beyond the exact range of a float satisfy them");
            return Err(Unsatisfiable("no integer satisfies the numeric limits".into()).into());
        }
        Ok(NumberSpec { integer, min, max, int: Some(IntSpec { min: lo, max: hi, step }) })
    }

    fn compile_object(&mut self, m: &Map<String, Value>) -> Result<NodeId> {
        self.reject_keywords(
            m,
            &["patternProperties", "propertyNames", "dependentRequired", "dependentSchemas", "dependencies"],
        )?;
        let empty = Map::new();
        let props = match m.get("properties") {
            None => &empty,
            Some(Value::Object(p)) => p,
            Some(_) => bail!("JSON Schema `properties` must be an object"),
        };
        let mut entries: BTreeMap<Vec<u8>, (Option<NodeId>, bool)> = BTreeMap::new();
        for (k, v) in props {
            let id = self.compile_optional(v)?;
            entries.insert(k.clone().into_bytes(), (id, false));
        }
        // By the time this runs, `allOf` and siblings are merged, so nothing is left "unevaluated"
        // except what `additionalProperties` would cover. `anyOf` is stricter than the standard here: each
        // alternative allows only its own keys, even if a value matches several of them.
        let additional = match m.get("additionalProperties").or_else(|| m.get("unevaluatedProperties")) {
            Some(v) => self.compile_optional(v)?,
            None if self.opts.closed_by_default && m.contains_key("properties") => None,
            None => Some(ANY),
        };
        for r in m.get("required").and_then(Value::as_array).into_iter().flatten() {
            let Some(name) = r.as_str() else { bail!("JSON Schema `required` must list strings") };
            let entry = entries.entry(name.as_bytes().to_vec()).or_insert((additional, false));
            if entry.0.is_none() {
                return Err(Unsatisfiable(format!(
                    "`{name}` is required, but the schema does not allow it as a property"
                ))
                .into());
            }
            entry.1 = true;
        }
        let min_props = get_count(m, "minProperties")?.unwrap_or(0);
        let max_props = get_count(m, "maxProperties")?;
        check_range("minProperties", min_props, "maxProperties", max_props)?;
        let n_required = entries.values().filter(|e| e.1).count() as u32;
        if max_props.is_some_and(|mx| n_required > mx) {
            return Err(Unsatisfiable("more keys are required than `maxProperties` allows".into()).into());
        }
        let spec = ObjectSpec {
            keys: StrSet::new(entries.keys().cloned()),
            vals: entries.values().map(|e| e.0).collect(),
            required: entries.values().map(|e| e.1).collect(),
            n_required,
            additional,
            min_props,
            max_props,
        };
        self.push(Node::Object(spec))
    }

    /// Compile `enum` / `const` values, keeping only those the sibling keywords allow.
    fn compile_literals(&mut self, m: &Map<String, Value>, vals: &[Value]) -> Result<NodeId> {
        ensure!(!vals.is_empty(), "JSON Schema `enum` must list at least one value");
        if vals.iter().any(|v| v.is_array() || v.is_object()) {
            self.reject_keywords(m, OBJECT_KEYWORDS)?;
            self.reject_keywords(m, ARRAY_KEYWORDS)?;
        }
        self.reject_keywords(m, &["pattern"])?;
        let mut strings = Vec::new();
        let mut numbers = Vec::new();
        let mut ids = Vec::new();
        for v in vals {
            if !self.literal_allowed(m, v)? {
                continue;
            }
            match v {
                Value::String(s) => strings.push(s.clone().into_bytes()),
                Value::Number(n) => numbers.push(n.to_string().into_bytes()),
                _ => ids.push(self.compile_literal(v)?),
            }
        }
        if !strings.is_empty() {
            ids.push(self.string_set(strings)?);
        }
        if !numbers.is_empty() {
            ids.push(self.push(Node::NumberLiteral(Arc::new(StrSet::new(numbers))))?);
        }
        if ids.is_empty() {
            return Err(Unsatisfiable("no `enum` value satisfies the other keywords".into()).into());
        }
        self.union(ids)
    }

    fn string_set(&mut self, items: Vec<Vec<u8>>) -> Result<NodeId> {
        self.push(Node::String(StringSpec { set: Some(Arc::new(StrSet::new(items))), min_len: 0, max_len: None }))
    }

    fn compile_literal(&mut self, v: &Value) -> Result<NodeId> {
        match v {
            Value::Null => self.push(Node::Null),
            Value::Bool(b) => self.push(Node::Bool(Some(*b))),
            Value::Number(n) => {
                self.push(Node::NumberLiteral(Arc::new(StrSet::new([n.to_string().into_bytes()]))))
            }
            Value::String(s) => self.string_set(vec![s.clone().into_bytes()]),
            Value::Array(arr) => {
                let prefix = arr.iter().map(|x| self.compile_literal(x)).collect::<Result<Vec<_>>>()?;
                let n = prefix.len() as u32;
                self.push(Node::Array(ArraySpec { prefix, items: None, min: n, max: Some(n) }))
            }
            Value::Object(map) => {
                let mut entries = BTreeMap::new();
                for (k, x) in map {
                    entries.insert(k.clone().into_bytes(), self.compile_literal(x)?);
                }
                let n = entries.len();
                self.push(Node::Object(ObjectSpec {
                    keys: StrSet::new(entries.keys().cloned()),
                    vals: entries.values().map(|id| Some(*id)).collect(),
                    required: vec![true; n],
                    n_required: n as u32,
                    additional: None,
                    min_props: 0,
                    max_props: None,
                }))
            }
        }
    }

    fn literal_allowed(&self, m: &Map<String, Value>, v: &Value) -> Result<bool> {
        let type_ok = |t: &str| match t {
            "integer" => v.as_f64().is_some_and(|f| f.fract() == 0.0),
            t => json_type(v) == t,
        };
        let ok = match m.get("type") {
            Some(Value::String(t)) => type_ok(t),
            Some(Value::Array(ts)) => ts.iter().filter_map(Value::as_str).any(type_ok),
            _ => true,
        };
        if !ok {
            return Ok(false);
        }
        Ok(match v {
            Value::String(s) => {
                let n = s.chars().count() as u64;
                n >= u64::from(get_count(m, "minLength")?.unwrap_or(0))
                    && get_count(m, "maxLength")?.is_none_or(|mx| n <= u64::from(mx))
            }
            Value::Number(_) => self.number_allowed(m, v)?,
            _ => true,
        })
    }

    /// Whether the number `v` from `enum` or `const` satisfies the numeric keywords next to it.
    fn number_allowed(&self, m: &Map<String, Value>, v: &Value) -> Result<bool> {
        for (key, inside) in [
            ("minimum", Ordering::Greater),
            ("exclusiveMinimum", Ordering::Greater),
            ("maximum", Ordering::Less),
            ("exclusiveMaximum", Ordering::Less),
        ] {
            let limit = match m.get(key) {
                None => continue,
                // Draft 4 wrote `exclusiveMinimum: true` next to `minimum`.
                Some(Value::Bool(_)) if key.starts_with("exclusive") => continue,
                Some(limit) => limit,
            };
            ensure!(limit.is_number(), "JSON Schema `{key}` must be a number");
            let draft4 = if inside == Ordering::Greater { "exclusiveMinimum" } else { "exclusiveMaximum" };
            let exclusive = key == draft4 || m.get(draft4).and_then(Value::as_bool) == Some(true);
            let order = compare_numbers(v, limit)?;
            if order != inside && (exclusive || order != Ordering::Equal) {
                return Ok(false);
            }
        }
        let Some(step) = m.get("multipleOf") else { return Ok(true) };
        ensure!(step.as_f64().is_some_and(|s| s > 0.0), "JSON Schema `multipleOf` must be a positive number");
        let whole = |v: &Value| {
            let small = |f: &f64| f.fract() == 0.0 && f.abs() < EXACT_F64;
            exact_integer(v).or_else(|| v.as_f64().filter(small).map(|f| f as i128))
        };
        match (whole(v), whole(step)) {
            (Some(v), Some(step)) => Ok(v % step == 0),
            _ => self.reject_keywords(m, &["multipleOf"]).map(|()| true),
        }
    }

    // ---- Schema intersection (`allOf`, and keywords next to `$ref` / `anyOf`) ----

    /// Replace a top-level `$ref` by its target, merged with any siblings.
    fn inline_ref(&mut self, v: &Value) -> Result<Value> {
        self.spend()?;
        ensure!(self.depth < MAX_COMPILE_DEPTH, "JSON Schema is nested too deeply");
        let Some(r) = v.get("$ref").and_then(Value::as_str) else { return Ok(v.clone()) };
        let target = self.lookup_ref(r)?;
        let rest = constraints_without(v.as_object().unwrap(), "$ref");
        self.depth += 1;
        let out = if rest.is_empty() {
            self.inline_ref(target)
        } else {
            self.part(target).and_then(|target| self.merge(&target, &Value::Object(rest)))
        };
        self.depth -= 1;
        out
    }

    /// A schema that is about to be combined with its parent. Its `unevaluatedProperties` only knows the keys it
    /// lists itself, not those of the parent, so here it means the same as `additionalProperties`.
    fn part(&mut self, v: &Value) -> Result<Value> {
        let mut v = self.inline_ref(v)?;
        let Some(m) = v.as_object_mut() else { return Ok(v) };
        if m.contains_key("unevaluatedProperties") {
            if ["allOf", "anyOf", "oneOf"].iter().any(|k| m.contains_key(*k)) {
                self.reject_keywords(m, &["unevaluatedProperties"])?;
            }
            if let Some(rule) = m.remove("unevaluatedProperties") {
                m.entry("additionalProperties").or_insert(rule);
            }
        }
        Ok(v)
    }

    /// A schema that accepts exactly the values both `a` and `b` accept.
    fn merge(&mut self, a: &Value, b: &Value) -> Result<Value> {
        let a = with_numeric_limits(self.inline_ref(a)?)?;
        let b = with_numeric_limits(self.inline_ref(b)?)?;
        let (ma, mb) = match (&a, &b) {
            (Value::Bool(false), _) | (_, Value::Bool(false)) => {
                return Err(Unsatisfiable("a combined schema is `false`".into()).into())
            }
            (Value::Bool(true), x) | (x, Value::Bool(true)) => return Ok(x.clone()),
            (Value::Object(x), Value::Object(y)) => (x, y),
            _ => bail!("JSON Schema must be an object or a boolean"),
        };
        let mut out = ma.clone();
        merge_object_keywords(ma, mb, &mut out);
        // Each tuple's tail begins after its OWN prefix (2020-12 `items`).
        let tuple = |m: &Map<String, Value>| m.contains_key("prefixItems")
            || m.get("items").is_some_and(Value::is_array);
        let merge_arrays = tuple(ma) || tuple(mb);
        if merge_arrays {
            fn parts(m: &Map<String, Value>) -> Result<(&[Value], Option<&Value>)> {
                match (m.get("prefixItems"), m.get("items")) {
                    (None, Some(Value::Array(xs))) => Ok((xs, m.get("additionalItems"))),
                    (Some(Value::Array(xs)), tail) if !tail.is_some_and(Value::is_array) => Ok((xs, tail)),
                    (None, tail) => Ok((&[], tail)),
                    _ => bail!("invalid JSON Schema tuple"),
                }
            }
            let (a, at) = parts(ma)?;
            let (b, bt) = parts(mb)?;
            let any = Value::Bool(true);
            let (at, bt) = (at.unwrap_or(&any), bt.unwrap_or(&any));
            let mut prefix = Vec::new();
            for i in 0..a.len().max(b.len()) {
                self.spend()?;
                prefix.push(all_of(a.get(i).unwrap_or(at), b.get(i).unwrap_or(bt)));
            }
            out.remove("additionalItems");
            out.insert("prefixItems".into(), Value::Array(prefix));
            out.insert("items".into(), all_of(at, bt));
        }
        for (k, vb) in mb {
            if merge_arrays && matches!(k.as_str(), "prefixItems" | "items" | "additionalItems") {
                continue;
            }
            if matches!(k.as_str(), "properties" | "additionalProperties") {
                continue; // done above
            }
            let Some(va) = ma.get(k) else {
                out.insert(k.clone(), vb.clone());
                continue;
            };
            if va == vb || !is_constraint(k) {
                continue;
            }
            let combined = match k.as_str() {
                "type" => intersect_types(va, vb)?,
                "required" => {
                    let mut names = va.as_array().cloned().unwrap_or_default();
                    for n in vb.as_array().into_iter().flatten() {
                        if !names.contains(n) {
                            names.push(n.clone());
                        }
                    }
                    Value::Array(names)
                }
                "enum" => {
                    let theirs = vb.as_array().cloned().unwrap_or_default();
                    let both: Vec<Value> = va
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter(|x| theirs.iter().any(|y| same_value(x, y)))
                        .cloned()
                        .collect();
                    if both.is_empty() {
                        return Err(Unsatisfiable("combined `enum` lists share no value".into()).into());
                    }
                    Value::Array(both)
                }
                "const" if same_value(va, vb) => continue,
                "const" => return Err(Unsatisfiable("combined `const` values differ".into()).into()),
                "minimum" | "minLength" | "minItems" | "minProperties" => pick_number(va, vb, true)?,
                "maximum" | "maxLength" | "maxItems" | "maxProperties" => pick_number(va, vb, false)?,
                "exclusiveMinimum" => pick_number(va, vb, true)?,
                "exclusiveMaximum" => pick_number(va, vb, false)?,
                "uniqueItems" => Value::Bool(va == &Value::Bool(true) || vb == &Value::Bool(true)),
                "items" if !va.is_array() && !vb.is_array() => all_of(va, vb),
                "allOf" => {
                    let mut parts = va.as_array().cloned().unwrap_or_default();
                    parts.extend(vb.as_array().cloned().unwrap_or_default());
                    Value::Array(parts)
                }
                "anyOf" => {
                    let (xs, ys) = (va.as_array(), vb.as_array());
                    let mut parts = Vec::new();
                    for x in xs.into_iter().flatten() {
                        for y in ys.into_iter().flatten() {
                            parts.push(all_of(x, y));
                        }
                    }
                    ensure!(
                        parts.len() <= MAX_UNION_ALTERNATIVES,
                        "JSON Schema combines too many `anyOf` alternatives"
                    );
                    Value::Array(parts)
                }
                other => {
                    if self.opts.lenient {
                        continue;
                    }
                    bail!("unsupported JSON Schema: cannot combine two different `{other}` keywords")
                }
            };
            out.insert(k.clone(), combined);
        }
        Ok(Value::Object(out))
    }

    // ---- Whole-schema passes ----

    fn finish(mut self, root: NodeId) -> Result<CompiledSchema> {
        let n = self.nodes.len();
        let mut leaves: Vec<Option<Box<[NodeId]>>> = vec![None; n];
        let mut state = vec![0u8; n];
        for id in 0..n as NodeId {
            self.flatten(id, &mut state, &mut leaves)?;
        }
        if !self.opts.lenient {
            for alts in std::mem::take(&mut self.one_ofs) {
                self.check_exclusive(&alts, &leaves)?;
            }
        }
        // Merge unions of literals so a long list of `const`s is one branch, not many.
        for id in 0..n {
            let simplified = self.simplify(leaves[id].as_deref().unwrap_or(&[]).to_vec());
            ensure!(
                simplified.len() <= MAX_UNION_ALTERNATIVES,
                "JSON Schema union has more than {MAX_UNION_ALTERNATIVES} alternatives"
            );
            leaves[id] = Some(simplified.into_boxed_slice());
        }
        for id in n..self.nodes.len() {
            leaves.push(Some(vec![id as NodeId].into_boxed_slice()));
        }
        let leaves: Vec<Box<[NodeId]>> = leaves.into_iter().map(Option::unwrap_or_default).collect();
        let min_depth = self.min_depths(&leaves);
        ensure!(
            min_depth[root as usize] <= MAX_JSON_DEPTH,
            "JSON Schema cannot be satisfied by any finite value"
        );
        self.prune_unproductive(&min_depth)?;
        Ok(CompiledSchema { nodes: self.nodes, leaves, min_depth, root })
    }

    /// Collect the concrete alternatives of `id`, rejecting loops that consume no text.
    fn flatten(&self, id: NodeId, state: &mut [u8], leaves: &mut [Option<Box<[NodeId]>>]) -> Result<()> {
        const OPEN: u8 = 1;
        const CLOSED: u8 = 2;
        // Explicit stack: reference chains can be thousands of nodes long.
        let mut stack = vec![(id, false)];
        while let Some((cur, children_done)) = stack.pop() {
            let i = cur as usize;
            if state[i] == CLOSED {
                continue;
            }
            let children: &[NodeId] = match &self.nodes[i] {
                Node::Union(v) => v,
                Node::Ref(t) => std::slice::from_ref(t),
                _ => {
                    leaves[i] = Some(vec![cur].into_boxed_slice());
                    state[i] = CLOSED;
                    continue;
                }
            };
            if children_done {
                let mut out: Vec<NodeId> = Vec::new();
                for &c in children {
                    for &l in leaves[c as usize].as_deref().unwrap_or(&[]) {
                        if !out.contains(&l) {
                            out.push(l);
                        }
                    }
                }
                leaves[i] = Some(out.into_boxed_slice());
                state[i] = CLOSED;
            } else {
                state[i] = OPEN;
                stack.push((cur, true));
                for &c in children {
                    ensure!(
                        state[c as usize] != OPEN,
                        "JSON Schema $ref refers to itself without consuming any text"
                    );
                    if state[c as usize] != CLOSED {
                        stack.push((c, false));
                    }
                }
            }
        }
        Ok(())
    }

    fn simplify(&mut self, leaves: Vec<NodeId>) -> Vec<NodeId> {
        if leaves.len() <= 1 {
            return leaves;
        }
        let has = |n: &Node| leaves.iter().any(|&l| &self.nodes[l as usize] == n);
        if has(&Node::Any) {
            return vec![ANY];
        }
        let free_text = has(&Node::String(StringSpec::default()));
        let free_number = has(&Node::Number(NumberSpec::default()));
        let mut out: Vec<NodeId> = Vec::with_capacity(leaves.len());
        let mut strings: Vec<Vec<u8>> = Vec::new();
        let mut numbers: Vec<Vec<u8>> = Vec::new();
        for id in leaves {
            match &self.nodes[id as usize] {
                Node::String(StringSpec { set: Some(s), .. }) if !free_text => {
                    strings.extend(s.items.iter().map(|x| x.to_vec()));
                }
                Node::NumberLiteral(s) if !free_number => {
                    numbers.extend(s.items.iter().map(|x| x.to_vec()));
                }
                n @ Node::String(_) if free_text && *n != Node::String(StringSpec::default()) => {}
                n @ (Node::Number(_) | Node::NumberLiteral(_))
                    if free_number && *n != Node::Number(NumberSpec::default()) => {}
                n => {
                    if !out.iter().any(|&o| &self.nodes[o as usize] == n) {
                        out.push(id);
                    }
                }
            }
        }
        // Only already-counted literals are merged here, so this adds at most two nodes per union.
        if !strings.is_empty() {
            self.nodes.push(Node::String(StringSpec {
                set: Some(Arc::new(StrSet::new(strings))),
                min_len: 0,
                max_len: None,
            }));
            out.push((self.nodes.len() - 1) as NodeId);
        }
        if !numbers.is_empty() {
            self.nodes.push(Node::NumberLiteral(Arc::new(StrSet::new(numbers))));
            out.push((self.nodes.len() - 1) as NodeId);
        }
        out
    }

    /// Least fixpoint of the container depth each node needs (`UNPRODUCTIVE` if it has no finite value).
    fn min_depths(&self, leaves: &[Box<[NodeId]>]) -> Vec<u32> {
        let mut d = vec![UNPRODUCTIVE; self.nodes.len()];
        loop {
            let mut changed = false;
            for (i, node) in self.nodes.iter().enumerate() {
                let new = match node {
                    Node::Union(_) | Node::Ref(_) => {
                        leaves[i].iter().map(|&l| d[l as usize]).min().unwrap_or(UNPRODUCTIVE)
                    }
                    Node::Array(a) => {
                        let mut deepest = 0;
                        // Elements past the prefix share one schema, so checking one of them is enough.
                        let checked = a.min.min(a.prefix.len() as u32 + 1);
                        for k in 0..checked {
                            deepest = deepest.max(a.element(k).map_or(UNPRODUCTIVE, |e| d[e as usize]));
                        }
                        if a.element(a.min.saturating_sub(1)).is_none() && a.min > 0 {
                            deepest = UNPRODUCTIVE;
                        }
                        deepest.saturating_add(1)
                    }
                    Node::Object(o) => {
                        let mut deepest = 0;
                        let mut optional = Vec::new();
                        for (v, &req) in o.vals.iter().zip(&o.required) {
                            let vd = v.map_or(UNPRODUCTIVE, |v| d[v as usize]);
                            if req { deepest = deepest.max(vd) } else { optional.push(vd) }
                        }
                        // `minProperties` may ask for more keys than the required ones: the shallowest of the rest.
                        let more = o.min_props.saturating_sub(o.n_required) as usize;
                        if more > 0 {
                            optional.sort_unstable();
                            let listed = optional.get(more - 1).copied().unwrap_or(UNPRODUCTIVE);
                            let other = o.additional.map_or(UNPRODUCTIVE, |a| d[a as usize]);
                            deepest = deepest.max(listed.min(other));
                        }
                        deepest.saturating_add(1)
                    }
                    _ => 0,
                };
                if new < d[i] {
                    d[i] = new;
                    changed = true;
                }
            }
            if !changed {
                return d;
            }
        }
    }

    /// Remove optional parts that have no finite value, so the matcher never walks into them.
    fn prune_unproductive(&mut self, d: &[u32]) -> Result<()> {
        let dead = |id: NodeId| d[id as usize] == UNPRODUCTIVE;
        for node in &mut self.nodes {
            match node {
                Node::Object(o) => {
                    for v in &mut o.vals {
                        if v.is_some_and(dead) {
                            *v = None;
                        }
                    }
                    if o.additional.is_some_and(dead) {
                        o.additional = None;
                    }
                }
                Node::Array(a) => {
                    if let Some(k) = a.prefix.iter().position(|&p| dead(p)) {
                        a.prefix.truncate(k);
                        a.items = None;
                    }
                    if a.items.is_some_and(dead) {
                        a.items = None;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn check_exclusive(&self, alts: &[NodeId], leaves: &[Option<Box<[NodeId]>>]) -> Result<()> {
        ensure!(
            alts.len() <= MAX_UNION_ALTERNATIVES,
            "JSON Schema union has more than {MAX_UNION_ALTERNATIVES} alternatives"
        );
        for i in 0..alts.len() {
            for j in i + 1..alts.len() {
                ensure!(
                    self.disjoint(alts[i], alts[j], leaves, 0),
                    "JSON Schema `oneOf` alternatives {} and {} can both match the same value; \
                     use `anyOf`, or tell them apart with a required `const`",
                    i + 1,
                    j + 1
                );
            }
        }
        Ok(())
    }

    /// True if no value can match both nodes. `false` means "could not prove it".
    fn disjoint(&self, a: NodeId, b: NodeId, leaves: &[Option<Box<[NodeId]>>], depth: usize) -> bool {
        if depth > 6 {
            return false;
        }
        let of = |x: NodeId| leaves[x as usize].as_deref().unwrap_or(&[]);
        of(a).iter().all(|&x| of(b).iter().all(|&y| self.disjoint_leaves(x, y, leaves, depth)))
    }

    fn disjoint_leaves(&self, a: NodeId, b: NodeId, leaves: &[Option<Box<[NodeId]>>], depth: usize) -> bool {
        let lit = |s: &StrSet| -> Vec<Value> {
            s.items.iter().filter_map(|x| serde_json::from_slice(x).ok()).collect()
        };
        match (&self.nodes[a as usize], &self.nodes[b as usize]) {
            (Node::Any, _) | (_, Node::Any) => false,
            (Node::Null, Node::Null) => false,
            (Node::Bool(x), Node::Bool(y)) => x.is_some() && y.is_some() && x != y,
            (Node::NumberLiteral(x), Node::NumberLiteral(y)) => {
                let ys = lit(y);
                lit(x).iter().all(|a| ys.iter().all(|b| compare_numbers(a, b).is_ok_and(|o| o != Ordering::Equal)))
            }
            (Node::NumberLiteral(x), Node::Number(s)) | (Node::Number(s), Node::NumberLiteral(x)) => {
                lit(x).iter().all(|v| s.surely_rejects(v))
            }
            (Node::Number(x), Node::Number(y)) => x.surely_apart(y),
            (Node::String(x), Node::String(y)) => {
                let fits = |s: &StringSpec, t: &[u8]| {
                    let n = String::from_utf8_lossy(t).chars().count() as u32;
                    n >= s.min_len && s.max_len.is_none_or(|m| n <= m)
                };
                match (&x.set, &y.set) {
                    (Some(p), Some(q)) => p.items.iter().all(|t| q.find(t).is_none()),
                    (Some(p), None) => p.items.iter().all(|t| !fits(y, t)),
                    (None, Some(q)) => q.items.iter().all(|t| !fits(x, t)),
                    (None, None) => {
                        x.max_len.is_some_and(|m| m < y.min_len) || y.max_len.is_some_and(|m| m < x.min_len)
                    }
                }
            }
            (Node::Array(x), Node::Array(y)) => {
                if x.max.is_some_and(|m| m < y.min) || y.max.is_some_and(|m| m < x.min) {
                    return true;
                }
                (0..x.min.min(y.min).min(16)).any(|k| match (x.element(k), y.element(k)) {
                    (Some(p), Some(q)) => self.disjoint(p, q, leaves, depth + 1),
                    _ => true,
                })
            }
            (Node::Object(x), Node::Object(y)) => {
                let excludes = |p: &ObjectSpec, q: &ObjectSpec| {
                    p.keys.items.iter().zip(&p.vals).zip(&p.required).any(|((k, v), &req)| {
                        if !req {
                            return false;
                        }
                        let theirs = match q.keys.find(k) {
                            Some(i) => q.vals[i],
                            None => q.additional,
                        };
                        match (v, theirs) {
                            (Some(v), Some(t)) => self.disjoint(*v, t, leaves, depth + 1),
                            _ => true,
                        }
                    })
                };
                excludes(x, y) || excludes(y, x)
            }
            // Different JSON types never overlap.
            _ => true,
        }
    }
}

/// Marks an error as "this schema matches nothing", so a union can drop the alternative.
#[derive(Debug)]
struct Unsatisfiable(String);

impl std::fmt::Display for Unsatisfiable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JSON Schema can never be satisfied: {}", self.0)
    }
}
impl std::error::Error for Unsatisfiable {}

pub(crate) fn first_multiple(lo: i128, step: i128) -> i128 {
    let r = lo.rem_euclid(step);
    if r == 0 {
        lo
    } else {
        lo + (step - r)
    }
}

fn json_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn constraints_without(m: &Map<String, Value>, skip: &str) -> Map<String, Value> {
    m.iter()
        .filter(|(k, _)| k.as_str() != skip && is_constraint(k))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn get_count(m: &Map<String, Value>, k: &str) -> Result<Option<u32>> {
    match m.get(k) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|f| *f >= 0.0 && f.fract() == 0.0)
            .map(|f| Some(f.min(f64::from(u32::MAX)) as u32))
            .ok_or_else(|| anyhow!("JSON Schema `{k}` must be a non-negative integer")),
    }
}

fn check_range(lo_name: &str, lo: u32, hi_name: &str, hi: Option<u32>) -> Result<()> {
    if hi.is_some_and(|h| h < lo) {
        return Err(Unsatisfiable(format!("`{lo_name}` is above `{hi_name}`")).into());
    }
    Ok(())
}

fn all_of(a: &Value, b: &Value) -> Value {
    if a == b || b == &Value::Bool(true) {
        a.clone()
    } else if a == &Value::Bool(true) {
        b.clone()
    } else {
        serde_json::json!({ "allOf": [a, b] })
    }
}

/// Every whole number below this has an `f64` of its own.
const EXACT_F64: f64 = (1u64 << 53) as f64;

/// Compare two JSON numbers. Whole numbers are compared exactly; an `f64` can't tell neighbours above 2^53
/// apart. Fails if the answer depends on digits that parsing a fraction or an exponent has already lost.
fn compare_numbers(a: &Value, b: &Value) -> Result<Ordering> {
    let (whole_a, whole_b) = (exact_integer(a), exact_integer(b));
    if let (Some(a), Some(b)) = (whole_a, whole_b) {
        return Ok(a.cmp(&b));
    }
    let (Some(x), Some(y)) = (a.as_f64(), b.as_f64()) else { bail!("JSON Schema limits must be numbers") };
    // Rounding keeps the order, so only a tie can hide a difference.
    let tie_is_real = [whole_a, whole_b].into_iter().flatten().all(|w| w == x as i128);
    ensure!(x != y || tie_is_real, "JSON Schema compares {a} with {b}, which is too close to decide");
    x.partial_cmp(&y).ok_or_else(|| anyhow!("JSON Schema limits must be finite"))
}

/// Equality of JSON values. `2` and `2.0` are the same number.
fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(_), Value::Number(_)) => a == b || matches!(compare_numbers(a, b), Ok(Ordering::Equal)),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same_value(a, b)),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, a)| y.get(k).is_some_and(|b| same_value(a, b)))
        }
        _ => a == b,
    }
}

fn exact_integer(v: &Value) -> Option<i128> {
    v.as_i64().map(i128::from).or_else(|| v.as_u64().map(i128::from))
}

/// Draft 4 wrote `exclusiveMinimum: true` next to `minimum`. Combined with another schema's `minimum`, the flag
/// would apply to the wrong number, so write it as a limit of its own first.
fn with_numeric_limits(mut schema: Value) -> Result<Value> {
    let Some(m) = schema.as_object_mut() else { return Ok(schema) };
    for (limit, flag) in [("minimum", "exclusiveMinimum"), ("maximum", "exclusiveMaximum")] {
        let Some(exclusive) = m.get(flag).and_then(Value::as_bool) else { continue };
        m.remove(flag);
        if let Some(value) = m.remove(limit) {
            ensure!(value.is_number(), "JSON Schema `{limit}` must be a number");
            m.insert(if exclusive { flag } else { limit }.into(), value);
        }
    }
    Ok(schema)
}

/// The stricter of two limits.
fn pick_number(a: &Value, b: &Value, want_max: bool) -> Result<Value> {
    ensure!(a.is_number() && b.is_number(), "JSON Schema limits must be numbers, not {a} and {b}");
    let (Some(x), Some(y)) = (Decimal::new(a), Decimal::new(b)) else { bail!("JSON Schema limits must be finite") };
    Ok(if (y.compare(x) == Ordering::Greater) == want_max { b.clone() } else { a.clone() })
}

fn intersect_types(a: &Value, b: &Value) -> Result<Value> {
    let list = |v: &Value| -> Vec<String> {
        match v {
            Value::String(s) => vec![s.clone()],
            Value::Array(xs) => xs.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
            _ => Vec::new(),
        }
    };
    let theirs = list(b);
    let mut out: Vec<Value> = Vec::new();
    for t in list(a) {
        let both = if theirs.contains(&t) {
            Some(t.as_str())
        } else if (t == "integer" && theirs.iter().any(|x| x == "number"))
            || (t == "number" && theirs.iter().any(|x| x == "integer"))
        {
            Some("integer")
        } else {
            None
        };
        if let Some(t) = both {
            let v = Value::String(t.to_string());
            if !out.contains(&v) {
                out.push(v);
            }
        }
    }
    match out.len() {
        0 => Err(Unsatisfiable("combined `type` lists share no type".into()).into()),
        1 => Ok(out.remove(0)),
        _ => Ok(Value::Array(out)),
    }
}

/// Intersect `properties` and `additionalProperties`, which constrain each other: a key listed on
/// one side only must also satisfy the *other* side's rule for unlisted keys.
fn merge_object_keywords(a: &Map<String, Value>, b: &Map<String, Value>, out: &mut Map<String, Value>) {
    let empty = Map::new();
    let props = |m: &'_ Map<String, Value>| m.get("properties").and_then(Value::as_object).cloned();
    let (pa, pb) = (props(a), props(b));
    let (aa, ab) = (a.get("additionalProperties"), b.get("additionalProperties"));
    if pa.is_some() || pb.is_some() {
        let (xa, xb) = (pa.as_ref().unwrap_or(&empty), pb.as_ref().unwrap_or(&empty));
        let combine = |v: &Value, other: Option<&Value>| match other {
            None | Some(Value::Bool(true)) => v.clone(),
            Some(Value::Bool(false)) => Value::Bool(false),
            Some(s) => all_of(v, s),
        };
        let mut merged = Map::new();
        for (k, v) in xa {
            merged.insert(k.clone(), combine(v, xb.get(k).or(ab)));
        }
        for (k, v) in xb {
            if !xa.contains_key(k) {
                merged.insert(k.clone(), combine(v, aa));
            }
        }
        out.insert("properties".into(), Value::Object(merged));
    }
    match (aa, ab) {
        (None, None) => {}
        (Some(x), None) | (None, Some(x)) => {
            out.insert("additionalProperties".into(), x.clone());
        }
        (Some(x), Some(y)) => {
            let v = match (x, y) {
                (Value::Bool(false), _) | (_, Value::Bool(false)) => Value::Bool(false),
                (Value::Bool(true), o) | (o, Value::Bool(true)) => o.clone(),
                (x, y) => all_of(x, y),
            };
            out.insert("additionalProperties".into(), v);
        }
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
