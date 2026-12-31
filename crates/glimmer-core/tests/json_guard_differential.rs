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

/// `enum` and `const` next to numeric limits, around the values where an `f64` can no longer tell two whole
/// numbers apart. The reference works on `i128`.
#[test]
fn listed_integers_obey_their_limits_exactly() {
    let near: Vec<i128> = [0, 1 << 53, i128::from(i64::MAX), i128::from(u64::MAX) - 3, -(1 << 53), i128::from(i64::MIN) + 3]
        .into_iter()
        .flat_map(|c| (c - 3)..=(c + 3))
        .collect();
    let number = |x: i128| i64::try_from(x).map(Value::from).unwrap_or_else(|_| json!(u64::try_from(x).unwrap()));
    let mut rng = Rng(0x5EED_CAFE);
    let (mut kept, mut dropped, mut empty) = (0, 0, 0);
    for _ in 0..20_000 {
        let members: Vec<i128> = (0..1 + rng.below(4)).map(|_| *rng.pick(&near)).collect();
        let mut schema = Map::new();
        if rng.chance(70) {
            schema.insert("type".into(), json!(*rng.pick(&["integer", "number"])));
        }
        let mut limits: Vec<(&str, i128)> = Vec::new();
        for key in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
            if rng.chance(35) {
                limits.push((key, *rng.pick(&near)));
            }
        }
        if rng.chance(25) {
            limits.push(("multipleOf", *rng.pick(&[1, 2, 3, 7, 1 << 53, (1 << 53) + 1])));
        }
        for &(key, limit) in &limits {
            schema.insert(key.into(), number(limit));
        }
        if members.len() == 1 && rng.chance(50) {
            schema.insert("const".into(), number(members[0]));
        } else {
            schema.insert("enum".into(), members.iter().map(|&x| number(x)).collect());
        }
        let legal = |x: i128| {
            limits.iter().all(|&(key, l)| match key {
                "minimum" => x >= l,
                "maximum" => x <= l,
                "exclusiveMinimum" => x > l,
                "exclusiveMaximum" => x < l,
                _ => x % l == 0,
            })
        };
        let schema = Value::Object(schema);
        match CompiledSchema::compile(&schema) {
            Ok(compiled) => {
                for &x in &members {
                    let mut fsm = JsonFsm::from_schema(compiled.clone());
                    let accepted = fsm.advance_bytes(x.to_string().as_bytes()) && fsm.is_complete();
                    assert_eq!(accepted, legal(x), "{x} in {schema}");
                    *(if accepted { &mut kept } else { &mut dropped }) += 1;
                }
            }
            Err(e) => {
                assert!(!members.iter().any(|&x| legal(x)), "{e}: {schema}");
                empty += 1;
            }
        }
    }
    assert!(kept > 5_000 && dropped > 2_000 && empty > 2_000, "{kept} kept, {dropped} dropped, {empty} empty");
}

#[test]
fn listed_numbers_next_to_fractions_and_unsupported_limits() {
    let accepts = |schema: Value, text: &str| {
        let mut fsm = JsonFsm::from_schema(CompiledSchema::compile(&schema).unwrap_or_else(|e| panic!("{e}: {schema}")));
        fsm.advance_bytes(text.as_bytes()) && fsm.is_complete()
    };
    let reported = json!({"type": "integer", "maximum": 9007199254740992u64, "enum": [1, 9007199254740993u64]});
    assert!(accepts(reported.clone(), "1") && !accepts(reported, "9007199254740993"));
    let halves = json!({"minimum": 0.5, "exclusiveMaximum": 2.5, "enum": [0.5, 1, 2.5, -3, 0.25]});
    for (text, ok) in [("0.5", true), ("1", true), ("2.5", false), ("-3", false), ("0.25", false)] {
        assert_eq!(accepts(halves.clone(), text), ok, "{text}");
    }
    let draft4 = json!({"minimum": 3, "exclusiveMinimum": true, "enum": [3, 4]});
    assert!(!accepts(draft4.clone(), "3") && accepts(draft4, "4"));
    let even = json!({"multipleOf": 2, "enum": [3, 4, 6.0]});
    assert!(!accepts(even.clone(), "3") && accepts(even.clone(), "4") && accepts(even, "6.0"));
    for undecidable in [
        json!({"multipleOf": 0.5, "enum": [1.5, 2]}),
        json!({"multipleOf": 2, "enum": [1e300, 4]}),
        json!({"maximum": 9007199254740992.0, "enum": [1, 9007199254740993u64]}),
        json!({"maximum": "9", "enum": [1]}),
    ] {
        assert!(CompiledSchema::compile(&undecidable).is_err(), "{undecidable}");
    }
    // `oneOf` needs proof that its options don't overlap. Rounding must not provide a false one.
    let one_of = |a: Value, b: Value| CompiledSchema::compile(&json!({ "oneOf": [a, b] })).is_ok();
    let int = |lo: i64, hi: i64| json!({"type": "integer", "minimum": lo, "maximum": hi});
    let big = 1i64 << 53;
    assert!(one_of(int(0, big), int(big + 1, big + 5)), "neighbours that an f64 can't tell apart");
    assert!(!one_of(int(0, big + 1), int(big + 1, big + 5)));
    assert!(!one_of(int(0, big + 1), json!({"type": "number", "exclusiveMinimum": big})));
    assert!(one_of(int(0, 5), json!({"type": "number", "exclusiveMinimum": 5})));
    assert!(!one_of(json!({"const": big + 1}), int(big + 1, big + 1)));
    assert!(one_of(json!({"const": big + 1}), json!({"const": big})));
    assert!(!one_of(json!({"const": big + 1}), json!({"type": "number", "exclusiveMinimum": big})));
    // The tighter of two limits wins, however it is written.
    let both = json!({"allOf": [{"maximum": big + 1}, {"maximum": 9007199254740992.0}], "enum": [1, big + 1]});
    assert!(CompiledSchema::compile(&both).is_err() || !accepts(both, "9007199254740993"));
}

/// Whole numbers near 0, 2^53 and both ends of 64 bits, limited and combined in every way, against `i128`.
/// Multiples stay within 2^53 on purpose, where every client reads them exactly. The README says so.
#[test]
fn combined_whole_number_limits_agree_with_exact_arithmetic() {
    struct Limits { low: i128, high: i128, step: i128 }
    let centres = [0, 1i128 << 53, -(1i128 << 53), i128::from(i64::MAX), i128::from(i64::MIN) + 9, i128::from(u64::MAX) - 9];
    let json = |v: i128| i64::try_from(v).map_or_else(|_| json!(u64::try_from(v).unwrap()), |v| json!(v));
    let mut rng = Rng(0xA06_5EED);
    let (mut yes, mut no, mut empty, mut unsupported) = (0, 0, 0, 0);
    for _ in 0..12_000 {
        let centre = *rng.pick(&centres);
        // One option is one or two sets of limits that all have to hold.
        let option = |rng: &mut Rng| {
            let mut all = Limits { low: i128::MIN, high: i128::MAX, step: 1 };
            let mut parts = Vec::new();
            for _ in 0..1 + rng.below(2) {
                let mut part = Map::new();
                let limit = centre + rng.below(17) as i128 - 8;
                match rng.below(5) {
                    0 => { part.insert("minimum".into(), json(limit)); all.low = all.low.max(limit); }
                    1 => { part.insert("maximum".into(), json(limit)); all.high = all.high.min(limit); }
                    2 => { part.insert("exclusiveMinimum".into(), json(limit)); all.low = all.low.max(limit + 1); }
                    3 => { part.insert("exclusiveMaximum".into(), json(limit)); all.high = all.high.min(limit - 1); }
                    _ => {
                        let edge = limit.max(1) as u64;
                        let step = *rng.pick(&[1, 2, 3, 5, 10, 1 << 31, edge]);
                        // Two steps have to hold together, so the least common multiple counts.
                        let gcd = |mut a: i128, mut b: i128| { while b != 0 { (a, b) = (b, a % b); } a };
                        all.step = all.step / gcd(all.step, step.into()) * i128::from(step);
                        part.insert("multipleOf".into(), json!(step));
                    }
                }
                parts.push(Value::Object(part));
            }
            let mut schema = json!({"type": "integer"});
            let m = schema.as_object_mut().unwrap();
            match rng.below(3) {
                0 => { m.insert("allOf".into(), Value::Array(parts)); }
                1 => {
                    m.insert("$ref".into(), json!("#/$defs/p"));
                    let first = parts.remove(0);
                    if let Some(second) = parts.pop() { m.insert("allOf".into(), json!([second])); }
                    return (all, schema, Some(first));
                }
                _ => {
                    let first = parts.remove(0);
                    m.extend(first.as_object().unwrap().clone());
                    if let Some(second) = parts.pop() { m.insert("allOf".into(), json!([second])); }
                }
            }
            (all, schema, None)
        };
        let (a, mut schema, def) = option(&mut rng);
        let mut options = vec![a];
        if def.is_none() && rng.chance(40) {
            let (b, other, def) = option(&mut rng);
            if def.is_none() {
                options.push(b);
                schema = json!({"anyOf": [schema, other]});
            }
        }
        if let Some(def) = def { schema["$defs"] = json!({"p": def}); }
        let legal = |v: i128| options.iter().any(|o| o.low <= v && v <= o.high && v % o.step == 0 && (o.step == 1 || v.abs() <= 1 << 53));
        match CompiledSchema::compile(&schema) {
            Ok(compiled) => {
                for v in (-9..=9).map(|d| centre + d).chain([0, 1, -1, centre * 2, -centre]) {
                    let mut fsm = JsonFsm::from_schema(compiled.clone());
                    let accepted = fsm.advance_bytes(v.to_string().as_bytes()) && fsm.is_complete();
                    assert_eq!(accepted, legal(v), "{v} in {schema}");
                    *(if accepted { &mut yes } else { &mut no }) += 1;
                }
            }
            Err(e) if e.to_string().contains("never be satisfied") => {
                for o in &options {
                    // Another multiple always lies ahead where one side is open.
                    let first = if o.low == i128::MIN { None } else { Some(o.low.div_euclid(o.step) * o.step + if o.low.rem_euclid(o.step) == 0 { 0 } else { o.step }) };
                    assert!(first.is_some_and(|f| o.high != i128::MAX && f > o.high), "{e}: {schema}");
                }
                empty += 1;
            }
            Err(e) => {
                assert!(e.to_string().contains("unsupported"), "{e}: {schema}");
                unsupported += 1;
            }
        }
    }
    println!("{yes} accepted, {no} refused, {empty} impossible, {unsupported} unsupported schemas");
    assert!(yes > 40_000 && no > 40_000 && empty > 300, "{yes} accepted, {no} refused, {empty} impossible, {unsupported} unsupported");
}

/// `oneOf` is only accepted if no number matches both options. What the engine would write does not count for that.
#[test]
fn one_of_needs_options_that_really_have_no_number_in_common() {
    let one_of = |a: &Value, b: &Value| CompiledSchema::compile(&json!({"oneOf": [a, b]})).is_ok() && CompiledSchema::compile(&json!({"oneOf": [b, a]})).is_ok();
    let neither = |a: &Value, b: &Value| CompiledSchema::compile(&json!({"oneOf": [a, b]})).is_err() && CompiledSchema::compile(&json!({"oneOf": [b, a]})).is_err();
    let even = json!({"type": "integer", "multipleOf": 2});
    let far = 9_007_199_254_740_994i64; // 2^53 + 2
    for (a, b) in [
        (even.clone(), json!({"const": far})),
        (json!({"type": "integer", "multipleOf": 2, "minimum": 0}), json!({"type": "integer", "minimum": far})),
        (even.clone(), json!({"const": -far})),
        (even.clone(), json!({"type": "integer", "enum": [far]})),
        (json!({"type": "integer", "minimum": 0}), json!({"const": 1e31})),
        (json!({"type": "integer", "maximum": 0}), json!({"const": -1e31})),
        (json!({"type": "integer", "multipleOf": 3}), json!({"type": "number", "minimum": far})),
        (json!({"type": "integer", "multipleOf": 3}), json!({"type": "number", "maximum": -far})),
        (json!({"type": "number", "multipleOf": 2}), json!({"const": far})),
        (even.clone(), json!({"const": 9007199254740994.0})),
        (even.clone(), json!({"const": 1e300})),
        (json!({"type": "integer", "minimum": 0}), json!({"type": "number", "minimum": 1e25})),
        // Parsing may have rounded these to a neighbour.
        (json!({"type": "integer", "minimum": far - 1}), json!({"const": 9007199254740992.0})),
        (json!({"type": "number", "minimum": far - 1}), json!({"type": "number", "maximum": 9007199254740992.0})),
    ] {
        // Each is fine by itself, so it is the overlap that is refused.
        for option in [&a, &b] { CompiledSchema::compile(option).unwrap_or_else(|e| panic!("{e}: {option}")); }
        assert!(neither(&a, &b), "{a} {b}");
    }
    for (a, b) in [
        (json!({"type": "integer", "multipleOf": 2, "maximum": far - 2}), json!({"const": far})),
        (even.clone(), json!({"const": far - 1})), // odd
        (even.clone(), json!({"const": 3.0})),
        (even.clone(), json!({"const": 0.5})),
        (json!({"type": "integer", "multipleOf": 2, "maximum": far}), json!({"type": "integer", "minimum": far + 1})),
        (json!({"type": "integer", "minimum": 0.5}), json!({"type": "number", "maximum": 0.7})),
        (json!({"type": "integer", "exclusiveMinimum": 4}), json!({"type": "number", "exclusiveMaximum": 5})),
        (json!({"type": "integer", "maximum": 0}), json!({"const": 1e31})),
        (json!({"type": "integer", "maximum": 5}), json!({"type": "number", "minimum": 1e25})),
        (json!({"type": "number", "maximum": 0.1}), json!({"type": "number", "exclusiveMinimum": 0.1})),
    ] {
        assert!(one_of(&a, &b), "{a} {b}");
    }

    /// Whole numbers from `low` to `high` in steps, or all numbers in between (`step` 0).
    struct Set { low: Option<i128>, high: Option<i128>, step: i128, open: (bool, bool) }
    let gcd = |mut a: i128, mut b: i128| { while b != 0 { (a, b) = (b, a % b); } a };
    let overlap = |a: &Set, b: &Set| -> bool {
        if a.step == 0 && b.step == 0 {
            let below = |x: &Set, y: &Set| match (x.high, y.low) {
                (Some(h), Some(l)) => h < l || (h == l && (x.open.1 || y.open.0)),
                _ => false,
            };
            return !below(a, b) && !below(b, a);
        }
        let step = [a.step, b.step].into_iter().filter(|&s| s > 0).fold(1, |x, y| x / gcd(x, y) * y);
        let low = [a, b].iter().filter_map(|s| s.low.map(|l| l + i128::from(s.open.0))).max();
        let high = [a, b].iter().filter_map(|s| s.high.map(|h| h - i128::from(s.open.1))).min();
        match (low, high) {
            (Some(l), Some(h)) => -(-l).div_euclid(step) * step <= h,
            _ => true,
        }
    };
    let json = |v: i128| i64::try_from(v).map_or_else(|_| json!(u64::try_from(v).unwrap()), |v| json!(v));
    let centres = [0, 1i128 << 53, -(1i128 << 53), i128::from(i64::MAX), i128::from(i64::MIN) + 9, i128::from(u64::MAX) - 9];
    let mut rng = Rng(0x0E0F);
    let (mut apart, mut shared, mut unproven, mut skipped) = (0, 0, 0, 0);
    for _ in 0..20_000 {
        let centre = *rng.pick(&centres);
        let option = |rng: &mut Rng| {
            let mut near = || centre + rng.below(17) as i128 - 8;
            let (x, y) = (near(), near());
            if rng.chance(25) {
                return (Set { low: Some(x), high: Some(x), step: 1, open: (false, false) }, json!({"const": json(x)}));
            }
            let mut m = Map::new();
            let mut set = Set { low: None, high: None, step: i128::from(rng.chance(65)), open: (false, false) };
            m.insert("type".into(), json!(if set.step == 1 { "integer" } else { "number" }));
            if set.step == 1 && rng.chance(50) {
                set.step = *rng.pick(&[2, 3, 7, 10]);
                m.insert("multipleOf".into(), json(set.step));
            }
            if rng.chance(60) {
                (set.low, set.open.0) = (Some(x.min(y)), rng.chance(50));
                m.insert(if set.open.0 { "exclusiveMinimum" } else { "minimum" }.into(), json(x.min(y)));
            }
            if rng.chance(60) {
                (set.high, set.open.1) = (Some(x.max(y)), rng.chance(50));
                m.insert(if set.open.1 { "exclusiveMaximum" } else { "maximum" }.into(), json(x.max(y)));
            }
            (set, Value::Object(m))
        };
        let ((a, sa), (b, sb)) = (option(&mut rng), option(&mut rng));
        // An option that is impossible, or that the engine can't write, is another matter.
        if CompiledSchema::compile(&sa).is_err() || CompiledSchema::compile(&sb).is_err() { skipped += 1; continue; }
        let accepted = CompiledSchema::compile(&json!({"oneOf": [sa, sb]})).is_ok();
        match (overlap(&a, &b), accepted) {
            (true, true) => panic!("both options match some number: {sa} {sb}"),
            (true, false) => shared += 1,
            (false, true) => apart += 1,
            (false, false) => unproven += 1,
        }
    }
    println!("{apart} apart, {shared} with numbers in common, {unproven} not proven, {skipped} skipped");
    assert!(apart > 3000 && shared > 8000 && unproven < apart / 5, "{apart} {shared} {unproven} {skipped}");
}
