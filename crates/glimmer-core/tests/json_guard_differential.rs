//! Compares the JSON guard with an independent validator on random schemas.
//!
//! `valid` below is a direct reading of the JSON Schema specification for the keywords the guard
//! enforces. It shares no code with the guard.

use glimmer_core::json_fsm::JsonFsm;
use glimmer_core::json_schema::CompiledSchema;
use serde_json::{json, Map, Value};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 11) as usize % n
    }
    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

const KEYS: &[&str] = &["a", "ab", "b", "é", "k\"q"];
const TEXTS: &[&str] = &["", "a", "ab", "abc", "é", "🚀", "🚀x", "line\n\"q\"\\", "1"];

fn valid(root: &Value, schema: &Value, v: &Value) -> bool {
    let s = match schema {
        Value::Bool(b) => return *b,
        Value::Object(s) => s,
        _ => panic!("bad schema {schema}"),
    };
    let sub = |x: &Value, v: &Value| valid(root, x, v);
    let num = |k: &str| s.get(k).and_then(Value::as_f64);
    let list = |k: &str| s.get(k).and_then(Value::as_array);
    let is = |t: &str| match (t, v) {
        ("integer", Value::Number(n)) => n.as_f64().unwrap().fract() == 0.0,
        ("number", Value::Number(_))
        | ("null", Value::Null)
        | ("boolean", Value::Bool(_))
        | ("string", Value::String(_))
        | ("array", Value::Array(_))
        | ("object", Value::Object(_)) => true,
        _ => false,
    };
    if let Some(r) = s.get("$ref").and_then(Value::as_str) {
        if !sub(root.pointer(&r[1..]).unwrap(), v) {
            return false;
        }
    }
    let type_ok = match s.get("type") {
        None => true,
        Some(Value::String(t)) => is(t),
        Some(Value::Array(ts)) => ts.iter().any(|t| is(t.as_str().unwrap())),
        _ => unreachable!(),
    };
    if !type_ok
        || s.get("const").is_some_and(|c| c != v)
        || list("enum").is_some_and(|e| !e.contains(v))
        || list("allOf").is_some_and(|a| !a.iter().all(|x| sub(x, v)))
        || list("anyOf").is_some_and(|a| !a.iter().any(|x| sub(x, v)))
        || list("oneOf").is_some_and(|a| a.iter().filter(|x| sub(x, v)).count() != 1)
    {
        return false;
    }
    match v {
        Value::Number(n) => {
            if let Some(x) = v.as_i64() {
                let bound = |key: &str| s.get(key).and_then(Value::as_i64);
                if ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"]
                    .iter().all(|key| !s.contains_key(*key) || bound(key).is_some())
                {
                    return bound("minimum").is_none_or(|m| x >= m)
                        && bound("maximum").is_none_or(|m| x <= m)
                        && bound("exclusiveMinimum").is_none_or(|m| x > m)
                        && bound("exclusiveMaximum").is_none_or(|m| x < m)
                        && bound("multipleOf").is_none_or(|m| x % m == 0);
                }
            }
            let x = n.as_f64().unwrap();
            num("minimum").is_none_or(|m| x >= m)
                && num("maximum").is_none_or(|m| x <= m)
                && num("exclusiveMinimum").is_none_or(|m| x > m)
                && num("exclusiveMaximum").is_none_or(|m| x < m)
                && num("multipleOf").is_none_or(|m| x % m == 0.0)
        }
        Value::String(t) => {
            let n = t.chars().count() as f64;
            num("minLength").is_none_or(|m| n >= m) && num("maxLength").is_none_or(|m| n <= m)
        }
        Value::Array(items) => {
            let prefix = list("prefixItems").map(Vec::as_slice).unwrap_or(&[]);
            let n = items.len() as f64;
            num("minItems").is_none_or(|m| n >= m)
                && num("maxItems").is_none_or(|m| n <= m)
                && items.iter().enumerate().all(|(i, x)| match prefix.get(i) {
                    Some(p) => sub(p, x),
                    None => s.get("items").is_none_or(|it| sub(it, x)),
                })
        }
        Value::Object(map) => {
            let props = s.get("properties").and_then(Value::as_object);
            let n = map.len() as f64;
            num("minProperties").is_none_or(|m| n >= m)
                && num("maxProperties").is_none_or(|m| n <= m)
                && list("required").is_none_or(|r| r.iter().all(|k| map.contains_key(k.as_str().unwrap())))
                && map.iter().all(|(k, x)| match props.and_then(|p| p.get(k)) {
                    Some(p) => sub(p, x),
                    None => s.get("additionalProperties").is_none_or(|a| sub(a, x)),
                })
        }
        _ => true,
    }
}

fn random_value(rng: &mut Rng, depth: usize) -> Value {
    match rng.below(if depth == 0 { 5 } else { 7 }) {
        0 => Value::Null,
        1 => Value::Bool(rng.chance(50)),
        2 => json!(rng.below(30) as i64 - 10),
        3 => json!((rng.below(120) as f64 - 40.0) / 8.0 + 0.0625),
        4 => json!(*rng.pick(TEXTS)),
        5 => (0..rng.below(4)).map(|_| random_value(rng, depth - 1)).collect(),
        _ => {
            let mut m = Map::new();
            for _ in 0..rng.below(4) {
                m.insert(rng.pick(KEYS).to_string(), random_value(rng, depth - 1));
            }
            Value::Object(m)
        }
    }
}

fn random_schema(rng: &mut Rng, depth: usize) -> Value {
    let mut s = Map::new();
    let kinds = if depth == 0 { 6 } else { 13 };
    match rng.below(kinds) {
        0 => return json!({}),
        1 => {
            s.insert("type".into(), json!(rng.pick(&["null", "boolean"])));
        }
        2 => {
            s.insert("type".into(), json!("integer"));
            let lo = rng.below(20) as i64 - 10;
            if rng.chance(50) {
                s.insert(rng.pick(&["minimum", "exclusiveMinimum"]).to_string(), json!(lo));
            }
            if rng.chance(50) {
                let hi = lo + rng.below(300) as i64;
                s.insert(rng.pick(&["maximum", "exclusiveMaximum"]).to_string(), json!(hi));
            }
            if rng.chance(25) {
                s.insert("multipleOf".into(), json!(1 + rng.below(7)));
            }
        }
        3 => {
            s.insert("type".into(), json!("number"));
            let lo = (rng.below(80) as f64 - 40.0) / 8.0;
            if rng.chance(50) {
                s.insert(rng.pick(&["minimum", "exclusiveMinimum"]).to_string(), json!(lo));
            }
            if rng.chance(50) {
                let hi = lo + rng.below(40) as f64 / 16.0;
                s.insert(rng.pick(&["maximum", "exclusiveMaximum"]).to_string(), json!(hi));
            }
        }
        4 => {
            s.insert("type".into(), json!("string"));
            let lo = rng.below(3);
            if rng.chance(40) {
                s.insert("minLength".into(), json!(lo));
            }
            if rng.chance(40) {
                s.insert("maxLength".into(), json!(lo + rng.below(3)));
            }
        }
        5 => {
            let vals: Vec<Value> = (0..1 + rng.below(4)).map(|_| random_value(rng, 1)).collect();
            if rng.chance(30) {
                s.insert("const".into(), vals[0].clone());
            } else {
                s.insert("enum".into(), Value::Array(vals));
            }
        }
        6 | 7 => {
            s.insert("type".into(), json!("array"));
            if rng.chance(70) {
                s.insert("items".into(), random_schema(rng, depth - 1));
            }
            if rng.chance(25) {
                let p: Vec<Value> = (0..1 + rng.below(2)).map(|_| random_schema(rng, depth - 1)).collect();
                s.insert("prefixItems".into(), Value::Array(p));
            }
            let lo = rng.below(3);
            if rng.chance(40) {
                s.insert("minItems".into(), json!(lo));
            }
            if rng.chance(40) {
                s.insert("maxItems".into(), json!(lo + rng.below(3)));
            }
        }
        8 | 9 => {
            s.insert("type".into(), json!("object"));
            let mut props = Map::new();
            let mut required = Vec::new();
            for _ in 0..rng.below(4) {
                let k = rng.pick(KEYS).to_string();
                if rng.chance(50) && !required.contains(&json!(k)) {
                    required.push(json!(k));
                }
                props.insert(k, random_schema(rng, depth - 1));
            }
            s.insert("properties".into(), Value::Object(props));
            s.insert("required".into(), Value::Array(required));
            match rng.below(4) {
                0 => {}
                1 => {
                    s.insert("additionalProperties".into(), random_schema(rng, depth - 1));
                }
                _ => {
                    s.insert("additionalProperties".into(), Value::Bool(false));
                }
            }
            if rng.chance(15) {
                s.insert("minProperties".into(), json!(rng.below(3)));
            }
            if rng.chance(15) {
                s.insert("maxProperties".into(), json!(1 + rng.below(3)));
            }
        }
        10 => {
            let alts: Vec<Value> = (0..1 + rng.below(3)).map(|_| random_schema(rng, depth - 1)).collect();
            let kw = *rng.pick(&["anyOf", "anyOf", "oneOf", "allOf"]);
            s.insert(kw.into(), Value::Array(alts));
            if rng.chance(25) {
                s.insert("type".into(), json!(["object", "string", "integer"]));
            }
        }
        11 => {
            s.insert("$ref".into(), json!(format!("#/$defs/{}", rng.pick(&["X", "Y"]))));
            if rng.chance(20) {
                // Without `type`, the guard reads string keywords as "this is a string".
                s.insert("type".into(), json!("string"));
                s.insert("maxLength".into(), json!(2));
            }
        }
        _ => {
            s.insert("type".into(), json!(["string", "null", "array"]));
            if rng.chance(50) {
                s.insert("maxItems".into(), json!(1));
            }
        }
    }
    Value::Object(s)
}

fn random_document(rng: &mut Rng) -> Value {
    let mut doc = random_schema(rng, 3);
    let defs = json!({ "X": random_schema(rng, 2), "Y": random_schema(rng, 2) });
    doc.as_object_mut().unwrap().insert("$defs".into(), defs);
    doc
}

fn accepts(schema: &std::sync::Arc<CompiledSchema>, text: &str) -> bool {
    let mut fsm = JsonFsm::from_schema(schema.clone());
    fsm.advance_bytes(text.as_bytes()) && fsm.is_complete()
}

const SHARDS: u64 = 8;

/// Run `work` on independent seeds in parallel and add up what each shard returns.
fn in_shards<const N: usize>(seed: u64, work: fn(Rng) -> [usize; N]) -> [usize; N] {
    std::thread::scope(|scope| {
        let shards: Vec<_> = (1..=SHARDS)
            .map(|i| scope.spawn(move || work(Rng(seed.wrapping_mul(2 * i + 1)))))
            .collect();
        shards.into_iter().fold([0; N], |mut sum, h| {
            let part = h.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
            sum.iter_mut().zip(part).for_each(|(s, p)| *s += p);
            sum
        })
    })
}

#[test]
fn guard_agrees_with_the_validator() {
    let [compiled, valid, invalid] = in_shards(0x9E37_79B9_7F4A_7C15, compare_random_schemas);
    // Guard against the test quietly testing nothing.
    assert!(compiled > 3000, "only {compiled} schemas compiled");
    assert!(valid > 5000 && invalid > 5000, "{valid} valid, {invalid} invalid");
}

fn compare_random_schemas(mut rng: Rng) -> [usize; 3] {
    let (mut compiled, mut agreed_valid, mut agreed_invalid) = (0, 0, 0);
    for _ in 0..6000 / SHARDS {
        let doc = random_document(&mut rng);
        let schema = match CompiledSchema::compile(&doc) {
            Ok(s) => s,
            Err(e) => {
                // "Can't be satisfied" is a claim about every value, so test it too.
                let msg = e.to_string();
                if msg.contains("never be satisfied") || msg.contains("finite") {
                    for _ in 0..40 {
                        let v = random_value(&mut rng, 2);
                        assert!(!valid(&doc, &doc, &v), "refused as impossible: {doc}\nbut {v} is valid");
                    }
                }
                continue;
            }
        };
        compiled += 1;
        for _ in 0..40 {
            let v = random_value(&mut rng, 3);
            let want = valid(&doc, &doc, &v);
            for text in [v.to_string(), serde_json::to_string_pretty(&v).unwrap()] {
                assert_eq!(accepts(&schema, &text), want, "schema {doc}\nvalue {text}");
            }
            if want {
                agreed_valid += 1;
            } else {
                agreed_invalid += 1;
            }
        }
    }
    [compiled, agreed_valid, agreed_invalid]
}

#[test]
fn random_walks_never_get_stuck_and_always_produce_valid_json() {
    let [finished] = in_shards(0xD1B5_4A32_D192_ED03, random_walks);
    assert!(finished > 1000, "only {finished} walks finished");
}

fn random_walks(mut rng: Rng) -> [usize; 1] {
    let mut finished = 0;
    for _ in 0..2500 / SHARDS {
        let doc = random_document(&mut rng);
        let Ok(schema) = CompiledSchema::compile(&doc) else { continue };
        let mut fsm = JsonFsm::from_schema(schema);
        let mut text: Vec<u8> = Vec::new();
        while !(fsm.is_complete() && rng.chance(60)) {
            let mask = fsm.allowed_first_byte_mask();
            let mut legal: Vec<u8> =
                (0u8..=255).filter(|&b| mask[usize::from(b >> 6)] >> (b & 63) & 1 != 0).collect();
            // Skip endless whitespace, and exponents that leave the range of a double, if there is a choice.
            if legal.iter().any(|b| !b" \t\r\neE".contains(b)) {
                legal.retain(|b| !b" \t\r\neE".contains(b));
            }
            if legal.is_empty() {
                assert!(fsm.is_complete(), "stuck after {:?}\nschema {doc}", String::from_utf8_lossy(&text));
                break;
            }
            // Late in the walk, prefer bytes that close things, so that it ends.
            let closers: Vec<u8> = legal.iter().copied().filter(|b| b"\"]}".contains(b)).collect();
            let b = if !closers.is_empty() && rng.chance(if text.len() > 60 { 90 } else { 25 }) {
                *rng.pick(&closers)
            } else {
                *rng.pick(&legal)
            };
            assert!(fsm.advance_bytes(&[b]), "mask allowed {b}, step refused it");
            text.push(b);
            if text.len() > 5000 {
                break;
            }
        }
        if !fsm.is_complete() {
            continue;
        }
        let text = String::from_utf8(text).expect("the guard only emits UTF-8");
        let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}\nschema {doc}"));
        assert!(valid(&doc, &doc, &v), "schema {doc}\nproduced {text}");
        finished += 1;
    }
    [finished]
}

#[test]
fn compare_independent_tuple_scopes_and_integer_boundaries() {
    for (schema, cases) in [
        (json!({"type":"array","allOf":[{"prefixItems":[{"type":"string"}]},
            {"items":{"type":"integer"}}]}), vec![json!([]), json!(["x"]), json!([5])]),
        (json!({"type":"integer","minimum":9007199254740993i64}),
            vec![json!(9007199254740992i64), json!(9007199254740993i64)]),
        (json!({"type":"integer","maximum":-9007199254740993i64}),
            vec![json!(-9007199254740992i64), json!(-9007199254740993i64)]),
    ] {
        let compiled = CompiledSchema::compile(&schema).unwrap();
        for v in cases {
            let mut guard = JsonFsm::from_schema(compiled.clone());
            assert_eq!(guard.advance_bytes(v.to_string().as_bytes()) && guard.is_complete(),
                valid(&schema, &schema, &v), "{schema} with {v}");
        }
    }
}
