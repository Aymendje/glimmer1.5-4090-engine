//! Incremental RFC 8259 JSON + JSON Schema matcher used to mask logits.
//!
//! [`JsonFsm`] consumes text byte by byte and tracks every way it could still become a valid value
//! (one [`State`] per live `anyOf` alternative). States are small: containers live in a shared
//! linked stack, and free text is never stored, so checking a token costs the same at byte 10 and
//! at byte 100,000 of a string.
//!
//! Two properties matter to callers, and the tests check both against an independent validator:
//! - text the matcher accepts and calls complete is valid under the schema;
//! - a live state always has a legal next byte, so generation cannot be painted into a corner.

use crate::json_schema::{
    first_multiple, Bound, CompiledSchema, Node, NodeId, NumberSpec, ObjectSpec,
    StrRange, StrSet, ANY_ARRAY, ANY_NUMBER, ANY_OBJECT, ANY_STRING, MAX_BOUNDED_DIGITS,
    MAX_JSON_DEPTH,
};
use serde_json::Value;
use std::sync::Arc;

/// Live alternatives tracked at once. Dropping extras can only make the matcher stricter.
const MAX_BRANCHES: usize = 512;

/// True if every byte of `bytes` can be appended to a JSON string without escaping.
pub fn is_plain_json_text(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && !bytes.iter().any(|&b| b < 0x20 || b == b'"' || b == b'\\')
        && std::str::from_utf8(bytes).is_ok()
}

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Seen {
    Small(u64),
    Big(Arc<Vec<u64>>),
}

impl Seen {
    fn new(n: usize) -> Self {
        if n <= 64 {
            Self::Small(0)
        } else {
            Self::Big(Arc::new(vec![0; n.div_ceil(64)]))
        }
    }
    fn has(&self, i: usize) -> bool {
        match self {
            Self::Small(m) => (m >> i) & 1 != 0,
            Self::Big(v) => (v[i / 64] >> (i % 64)) & 1 != 0,
        }
    }
    fn set(&mut self, i: usize) {
        match self {
            Self::Small(m) => *m |= 1 << i,
            Self::Big(v) => Arc::make_mut(v)[i / 64] |= 1 << (i % 64),
        }
    }
}

/// Keys used so far that the schema doesn't list, newest first.
#[derive(Debug, PartialEq, Eq)]
struct ExtraKey {
    key: Vec<u8>,
    prev: Option<Arc<ExtraKey>>,
}

impl Drop for ExtraKey {
    /// Frees the list in a loop. One call per key would overflow the stack after some 100,000 of them.
    fn drop(&mut self) {
        let mut next = self.prev.take();
        while let Some(mut key) = next.and_then(|key| Arc::try_unwrap(key).ok()) {
            next = key.prev.take();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjPhase {
    KeyOrEnd,
    Key,
    Colon,
    Value,
    CommaOrEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrPhase {
    ValueOrEnd,
    Value,
    CommaOrEnd,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ObjFrame {
    node: NodeId,
    phase: ObjPhase,
    /// Schema of the value after the current key.
    val: NodeId,
    seen: Seen,
    extra: Option<Arc<ExtraKey>>,
    n_seen: u32,
    n_missing: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Frame {
    Root,
    Obj(ObjFrame),
    Arr { node: NodeId, count: u32, phase: ArrPhase },
}

#[derive(Debug, PartialEq, Eq)]
struct Below {
    frame: Frame,
    below: Option<Arc<Below>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Esc {
    None,
    /// After `\`.
    Slash,
    /// Inside `\uXXXX`: `n` digits read into `acc`; `high` is the pending high surrogate, or 0.
    Hex { n: u8, acc: u16, high: u16 },
    /// A high surrogate must be followed by `\u` and a low one.
    WantSlash { high: u16 },
    WantU { high: u16 },
}

/// Position inside a multi-byte UTF-8 character: bytes left, and the range allowed for the next one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Utf8 {
    rem: u8,
    lo: u8,
    hi: u8,
}

impl Utf8 {
    const GROUND: Self = Self { rem: 0, lo: 0, hi: 0 };

    fn step(&mut self, b: u8) -> bool {
        if self.rem > 0 {
            if b < self.lo || b > self.hi {
                return false;
            }
            *self = Self { rem: self.rem - 1, lo: 0x80, hi: 0xBF };
            return true;
        }
        let (rem, lo, hi) = match b {
            0x20..=0x7F => (0, 0, 0),
            0xC2..=0xDF => (1, 0x80, 0xBF),
            0xE0 => (2, 0xA0, 0xBF),
            0xED => (2, 0x80, 0x9F),
            0xE1..=0xEF => (2, 0x80, 0xBF),
            0xF0 => (3, 0x90, 0xBF),
            0xF1..=0xF3 => (3, 0x80, 0xBF),
            0xF4 => (3, 0x80, 0x8F),
            _ => return false,
        };
        *self = Self { rem, lo, hi };
        true
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StrState {
    key: bool,
    /// String node (values only).
    node: NodeId,
    esc: Esc,
    utf8: Utf8,
    /// Characters so far; only counted when the schema limits the length.
    chars: u32,
    /// `enum` values or declared keys that still match.
    range: Option<StrRange>,
    /// Text outside `range` is allowed too.
    free: bool,
    /// Decoded key, kept only while it may turn out to be an undeclared one.
    buf: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumStage {
    AfterMinus,
    LeadingZero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

impl NumStage {
    fn is_terminal(self) -> bool {
        matches!(self, Self::LeadingZero | Self::IntDigits | Self::FracDigits | Self::ExpDigits)
    }
}

/// `mant`, `scale` and `digits` stay zero unless the schema bounds the number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NumState {
    node: NodeId,
    stage: NumStage,
    neg: bool,
    mant: i128,
    scale: u32,
    digits: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Lex {
    Ready,
    Done,
    Literal { text: &'static [u8], pos: u8 },
    Number(NumState),
    NumberLiteral { node: NodeId, range: StrRange },
    Str(StrState),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct State {
    top: Frame,
    below: Option<Arc<Below>>,
    /// Open containers.
    depth: u32,
    lex: Lex,
}

/// Incremental JSON matcher; see the module docs.
#[derive(Debug, Clone)]
pub struct JsonFsm {
    schema: Arc<CompiledSchema>,
    branches: Vec<State>,
}

impl JsonFsm {
    /// Match any JSON value, or only objects.
    pub fn new(require_object_root: bool) -> Self {
        Self::from_schema(CompiledSchema::any(require_object_root))
    }

    pub fn from_schema(schema: Arc<CompiledSchema>) -> Self {
        let start = State { top: Frame::Root, below: None, depth: 0, lex: Lex::Ready };
        Self { schema, branches: vec![start] }
    }

    /// Compile and match `schema`, or any JSON value if it can't be compiled.
    pub fn from_json_schema_value(schema: &Value) -> Self {
        Self::from_schema(CompiledSchema::compile(schema).unwrap_or_else(|_| CompiledSchema::any(false)))
    }

    /// True if the text so far is a complete value.
    pub fn is_complete(&self) -> bool {
        self.branches.iter().any(|st| match &st.lex {
            Lex::Done => true,
            Lex::Number(n) => st.top == Frame::Root && self.schema.number_done(n),
            Lex::NumberLiteral { node, range } => {
                st.top == Frame::Root && self.schema.literal_set(*node).exact(*range).is_some()
            }
            _ => false,
        })
    }

    /// True inside an unrestricted string, where any [`is_plain_json_text`] token is legal.
    pub fn in_free_text(&self) -> bool {
        self.branches.iter().any(|st| match &st.lex {
            Lex::Str(s) => {
                s.free
                    && !s.key
                    && s.esc == Esc::None
                    && s.utf8 == Utf8::GROUND
                    && self.schema.length_limits(s.node).1.is_none()
            }
            _ => false,
        })
    }

    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        self.clone().advance_bytes(bytes)
    }

    /// 256-bit mask of legal next bytes, used to reject most of the vocabulary cheaply.
    pub fn allowed_first_byte_mask(&self) -> [u64; 4] {
        let mut mask = [0u64; 4];
        let mut probe = self.clone();
        for b in (0u8..=255).filter(|&b| self.branches.iter().any(|st| may_follow(&st.lex, b))) {
            probe.branches.clone_from(&self.branches);
            if probe.step(b) {
                mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
        }
        mask
    }

    /// Consume `bytes`. After a `false`, the matcher is dead and rejects everything.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.step(b))
    }

    pub(crate) fn step(&mut self, b: u8) -> bool {
        let schema = &*self.schema;
        // Almost every step has one live branch and one way to continue: advance it in place.
        if let [st] = self.branches.as_mut_slice() {
            let single = match schema.value_slot(st, b) {
                None => Some(schema.step(st, b)),
                Some(node) => match &*schema.leaves[node as usize] {
                    [leaf] => Some(schema.start_value(st, *leaf, b)),
                    _ => None,
                },
            };
            if let Some(ok) = single {
                if !ok {
                    self.branches.clear();
                }
                return ok;
            }
        }
        let mut next: Vec<State> = Vec::with_capacity(self.branches.len());
        for mut st in self.branches.drain(..) {
            match schema.value_slot(&st, b) {
                None => {
                    if schema.step(&mut st, b) {
                        next.push(st);
                    }
                }
                Some(node) => {
                    for &leaf in schema.leaves[node as usize].iter() {
                        let mut fork = st.clone();
                        if schema.start_value(&mut fork, leaf, b) {
                            next.push(fork);
                        }
                    }
                }
            }
        }
        // Alternatives that have finished the same value are now identical. Without this, a list of
        // ambiguous items would double the branch count at every element.
        if next.len() > 1 && next.iter().any(|s| matches!(s.lex, Lex::Ready | Lex::Done)) {
            let mut i = 1;
            while i < next.len() {
                if next[..i].contains(&next[i]) {
                    next.swap_remove(i);
                } else {
                    i += 1;
                }
            }
        }
        next.truncate(MAX_BRANCHES);
        self.branches = next;
        !self.branches.is_empty()
    }
}

impl CompiledSchema {
    fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id as usize]
    }

    fn object(&self, id: NodeId) -> &ObjectSpec {
        match self.node(id) {
            Node::Object(o) => o,
            other => unreachable!("object frame over {other:?}"),
        }
    }

    fn number(&self, id: NodeId) -> &NumberSpec {
        match self.node(id) {
            Node::Number(n) => n,
            other => unreachable!("number state over {other:?}"),
        }
    }

    fn literal_set(&self, id: NodeId) -> &StrSet {
        match self.node(id) {
            Node::NumberLiteral(s) => s,
            other => unreachable!("literal state over {other:?}"),
        }
    }

    fn length_limits(&self, id: NodeId) -> (u32, Option<u32>) {
        match self.node(id) {
            Node::String(s) => (s.min_len, s.max_len),
            _ => (0, None),
        }
    }

    /// Whether a value of `id` can still be completed with `depth` containers already open.
    fn fits(&self, id: NodeId, depth: u32) -> bool {
        self.min_depth[id as usize].saturating_add(depth) <= MAX_JSON_DEPTH
    }

    fn element(&self, node: NodeId, index: u32, depth: u32) -> Option<NodeId> {
        match self.node(node) {
            Node::Array(a) => a.element(index).filter(|&e| self.fits(e, depth)),
            other => unreachable!("array frame over {other:?}"),
        }
    }

    fn array_min(&self, node: NodeId) -> u32 {
        match self.node(node) {
            Node::Array(a) => a.min,
            other => unreachable!("array frame over {other:?}"),
        }
    }

    // ---- Keys ----

    /// Optional keys that still fit under `maxProperties` once the missing required ones are added.
    fn room(o: &ObjectSpec, f: &ObjFrame) -> bool {
        o.max_props.is_none_or(|m| f.n_seen + f.n_missing < m)
    }

    fn key_allowed(&self, o: &ObjectSpec, f: &ObjFrame, depth: u32, i: usize) -> bool {
        !f.seen.has(i)
            && o.vals[i].is_some_and(|v| self.fits(v, depth))
            && (o.required[i] || Self::room(o, f))
    }

    fn extra_allowed(&self, o: &ObjectSpec, f: &ObjFrame, depth: u32) -> bool {
        o.additional.is_some_and(|v| self.fits(v, depth)) && Self::room(o, f)
    }

    fn any_key_allowed(&self, f: &ObjFrame, depth: u32) -> bool {
        let o = self.object(f.node);
        self.extra_allowed(o, f, depth) || (0..o.vals.len()).any(|i| self.key_allowed(o, f, depth, i))
    }

    fn can_close(&self, f: &ObjFrame) -> bool {
        f.n_missing == 0 && f.n_seen >= self.object(f.node).min_props
    }

    // ---- Transitions ----

    /// Schema of the value that `b` would start, if a value is expected here.
    fn value_slot(&self, st: &State, b: u8) -> Option<NodeId> {
        if st.lex != Lex::Ready || is_ws(b) {
            return None;
        }
        match &st.top {
            Frame::Root => Some(self.root),
            Frame::Obj(f) => (f.phase == ObjPhase::Value).then_some(f.val),
            Frame::Arr { node, count, phase } => match phase {
                ArrPhase::ValueOrEnd if b == b']' => None,
                ArrPhase::ValueOrEnd | ArrPhase::Value => self.element(*node, *count, st.depth),
                ArrPhase::CommaOrEnd => None,
            },
        }
    }

    fn finish_value(&self, st: &mut State) {
        st.lex = Lex::Ready;
        match &mut st.top {
            Frame::Root => st.lex = Lex::Done,
            Frame::Obj(f) => f.phase = ObjPhase::CommaOrEnd,
            Frame::Arr { count, phase, .. } => {
                *count = count.saturating_add(1);
                *phase = ArrPhase::CommaOrEnd;
            }
        }
    }

    fn open(&self, st: &mut State, frame: Frame) {
        let frame = std::mem::replace(&mut st.top, frame);
        st.below = Some(Arc::new(Below { frame, below: st.below.take() }));
        st.depth += 1;
        st.lex = Lex::Ready;
    }

    fn close(&self, st: &mut State) -> bool {
        let Some(b) = st.below.take() else { return false };
        st.top = b.frame.clone();
        st.below = b.below.clone();
        st.depth -= 1;
        self.finish_value(st);
        true
    }

    fn start_value(&self, st: &mut State, leaf: NodeId, b: u8) -> bool {
        if !self.fits(leaf, st.depth) {
            return false;
        }
        match self.node(leaf) {
            Node::Any => match b {
                b'{' => self.start_value(st, ANY_OBJECT, b),
                b'[' => self.start_value(st, ANY_ARRAY, b),
                b'"' => self.start_value(st, ANY_STRING, b),
                b'-' | b'0'..=b'9' => self.start_value(st, ANY_NUMBER, b),
                b't' | b'f' => start_literal(st, b, None),
                b'n' => start_null(st),
                _ => false,
            },
            Node::Null => b == b'n' && start_null(st),
            Node::Bool(only) => start_literal(st, b, *only),
            Node::Number(spec) => {
                let mut n = NumState {
                    node: leaf,
                    stage: NumStage::AfterMinus,
                    neg: b == b'-',
                    mant: 0,
                    scale: 0,
                    digits: 0,
                };
                // A leading digit is handled exactly like the digit after a minus sign.
                let ok = if n.neg { feasible(spec, &n) } else { step_number(spec, &mut n, b) };
                st.lex = Lex::Number(n);
                ok
            }
            Node::NumberLiteral(set) => {
                let range = set.narrow(set.full(), b);
                self.continue_number_literal(st, leaf, range)
            }
            Node::String(spec) => {
                st.lex = Lex::Str(StrState {
                    key: false,
                    node: leaf,
                    esc: Esc::None,
                    utf8: Utf8::GROUND,
                    chars: 0,
                    range: spec.set.as_ref().map(|s| s.full()),
                    free: spec.set.is_none(),
                    buf: Vec::new(),
                });
                b == b'"'
            }
            Node::Array(_) if b != b'[' => false,
            Node::Object(_) if b != b'{' => false,
            Node::Array(_) => {
                self.open(st, Frame::Arr { node: leaf, count: 0, phase: ArrPhase::ValueOrEnd });
                b == b'['
            }
            Node::Object(o) => {
                self.open(
                    st,
                    Frame::Obj(ObjFrame {
                        node: leaf,
                        phase: ObjPhase::KeyOrEnd,
                        val: leaf,
                        seen: Seen::new(o.vals.len()),
                        extra: None,
                        n_seen: 0,
                        n_missing: o.n_required,
                    }),
                );
                b == b'{'
            }
            Node::Union(_) | Node::Ref(_) => false, // never a leaf
        }
    }

    fn continue_number_literal(&self, st: &mut State, node: NodeId, range: StrRange) -> bool {
        if range.is_empty() {
            return false;
        }
        st.lex = Lex::NumberLiteral { node, range };
        if range.hi - range.lo == 1 && self.literal_set(node).exact(range).is_some() {
            self.finish_value(st);
        }
        true
    }

    /// Advance on a byte that does not start a value.
    fn step(&self, st: &mut State, b: u8) -> bool {
        match &mut st.lex {
            Lex::Done => is_ws(b),
            Lex::Literal { text, pos } => {
                if text.get(usize::from(*pos)) != Some(&b) {
                    return false;
                }
                *pos += 1;
                if usize::from(*pos) == text.len() {
                    self.finish_value(st);
                }
                true
            }
            Lex::Number(n) => {
                let spec = self.number(n.node);
                if !matches!(b, b',' | b'}' | b']') && !is_ws(b) {
                    return step_number(spec, n, b);
                }
                if !self.number_done(n) {
                    return false;
                }
                self.finish_value(st);
                self.step(st, b)
            }
            Lex::NumberLiteral { node, range } => {
                let (node, range) = (*node, *range);
                let set = self.literal_set(node);
                if matches!(b, b',' | b'}' | b']') || is_ws(b) {
                    if set.exact(range).is_none() {
                        return false;
                    }
                    self.finish_value(st);
                    return self.step(st, b);
                }
                self.continue_number_literal(st, node, set.narrow(range, b))
            }
            Lex::Str(_) => self.step_string(st, b),
            Lex::Ready => self.step_structure(st, b),
        }
    }

    fn step_structure(&self, st: &mut State, b: u8) -> bool {
        if is_ws(b) {
            return true;
        }
        let depth = st.depth;
        match &mut st.top {
            Frame::Root => false,
            Frame::Obj(f) => match (f.phase, b) {
                (ObjPhase::KeyOrEnd | ObjPhase::Key, b'"') => {
                    if !self.any_key_allowed(f, depth) {
                        return false;
                    }
                    let o = self.object(f.node);
                    st.lex = Lex::Str(StrState {
                        key: true,
                        node: f.node,
                        esc: Esc::None,
                        utf8: Utf8::GROUND,
                        chars: 0,
                        range: Some(o.keys.full()),
                        free: self.extra_allowed(o, f, depth),
                        buf: Vec::new(),
                    });
                    true
                }
                (ObjPhase::KeyOrEnd | ObjPhase::CommaOrEnd, b'}') => self.can_close(f) && self.close(st),
                (ObjPhase::Colon, b':') => {
                    f.phase = ObjPhase::Value;
                    true
                }
                (ObjPhase::CommaOrEnd, b',') if self.any_key_allowed(f, depth) => {
                    f.phase = ObjPhase::Key;
                    true
                }
                _ => false,
            },
            Frame::Arr { node, count, phase } => match (*phase, b) {
                (ArrPhase::ValueOrEnd | ArrPhase::CommaOrEnd, b']') => {
                    *count >= self.array_min(*node) && self.close(st)
                }
                (ArrPhase::CommaOrEnd, b',') if self.element(*node, *count, depth).is_some() => {
                    *phase = ArrPhase::Value;
                    true
                }
                _ => false,
            },
        }
    }

    // ---- Strings ----

    fn candidates(&self, s: &StrState) -> Option<&StrSet> {
        match self.node(s.node) {
            Node::Object(o) => Some(&o.keys),
            Node::String(spec) => spec.set.as_deref(),
            _ => None,
        }
    }

    /// Whether candidate `i` may still be chosen (a key can be used only once).
    fn candidate_allowed(&self, top: &Frame, depth: u32, s: &StrState, i: usize) -> bool {
        match (s.key, top) {
            (true, Frame::Obj(f)) => self.key_allowed(self.object(f.node), f, depth, i),
            _ => true,
        }
    }

    /// Append decoded text. Fails if a restricted string no longer matches any candidate.
    fn feed(&self, top: &Frame, depth: u32, s: &mut StrState, text: &[u8]) -> bool {
        if let (Some(set), Some(r)) = (self.candidates(s), s.range.as_mut()) {
            for &b in text {
                if r.is_empty() {
                    break;
                }
                *r = set.narrow(*r, b);
            }
        }
        if s.free {
            if s.key {
                s.buf.extend_from_slice(text);
            }
            return true;
        }
        let range = s.range;
        range.is_some_and(|r| r.indices().any(|i| self.candidate_allowed(top, depth, s, i)))
    }

    /// Whether some value could continue with a character that `test` accepts.
    fn next_char_can(&self, top: &Frame, depth: u32, s: &StrState, test: impl Fn(char) -> bool) -> bool {
        if s.free {
            return true;
        }
        let (Some(set), Some(r)) = (self.candidates(s), s.range) else { return false };
        r.indices().any(|i| {
            self.candidate_allowed(top, depth, s, i)
                && std::str::from_utf8(&set.items[i][r.pos as usize..])
                    .ok()
                    .and_then(|t| t.chars().next())
                    .is_some_and(&test)
        })
    }

    fn step_string(&self, st: &mut State, b: u8) -> bool {
        let State { top, lex, depth, .. } = &mut *st;
        let depth = *depth;
        let Lex::Str(s) = lex else { return false };
        let (min_len, max_len) = if s.key { (0, None) } else { self.length_limits(s.node) };
        let counted = min_len > 0 || max_len.is_some();
        let full = max_len.is_some_and(|m| s.chars >= m);
        // Each arm either returns or finishes an escape, which stands for one character.
        let decoded = match s.esc {
            Esc::None => {
                if s.utf8.rem == 0 && b == b'"' {
                    return s.chars >= min_len && self.finish_string(st);
                }
                if s.utf8.rem == 0 && b == b'\\' {
                    s.esc = Esc::Slash;
                    return !full && self.next_char_can(top, depth, s, |_| true);
                }
                if s.utf8.rem == 0 {
                    if full {
                        return false;
                    }
                    s.chars += u32::from(counted);
                }
                return s.utf8.step(b) && self.feed(top, depth, s, &[b]);
            }
            Esc::Slash => match b {
                b'"' | b'\\' | b'/' => Some(b as char),
                b'b' => Some('\u{8}'),
                b'f' => Some('\u{c}'),
                b'n' => Some('\n'),
                b'r' => Some('\r'),
                b't' => Some('\t'),
                b'u' => {
                    s.esc = Esc::Hex { n: 0, acc: 0, high: 0 };
                    return true;
                }
                _ => return false,
            },
            Esc::WantSlash { high } => {
                s.esc = Esc::WantU { high };
                return b == b'\\';
            }
            Esc::WantU { high } => {
                s.esc = Esc::Hex { n: 0, acc: 0, high };
                return b == b'u';
            }
            Esc::Hex { n, acc, high } => {
                let Some(d) = (b as char).to_digit(16) else { return false };
                let (n, acc) = (n + 1, acc << 4 | d as u16);
                let shift = 4 * (4 - u32::from(n));
                let matches_prefix = |unit: u16| u32::from(unit) >> shift == u32::from(acc);
                // The digits must lead to a surrogate that is legal here...
                let low = matches_prefix_range(acc, shift, 0xDC00, 0xDFFF);
                let dead_end = if high != 0 { Overlap::None } else { Overlap::All };
                if low == dead_end {
                    return false;
                }
                // ...and, in a restricted string, to a character that some value has next.
                let reachable = self.next_char_can(top, depth, s, |c| {
                    let mut units = [0u16; 2];
                    let units = c.encode_utf16(&mut units);
                    if high == 0 {
                        matches_prefix(units[0])
                    } else {
                        units[0] == high && units.len() == 2 && matches_prefix(units[1])
                    }
                });
                if !reachable {
                    return false;
                }
                if n < 4 {
                    s.esc = Esc::Hex { n, acc, high };
                    return true;
                }
                if high == 0 && (0xD800..0xDC00).contains(&acc) {
                    s.esc = Esc::WantSlash { high: acc };
                    return true;
                }
                let units = [high, acc];
                let units = if high == 0 { &units[1..] } else { &units[..] };
                char::decode_utf16(units.iter().copied()).next().and_then(Result::ok)
            }
        };
        let Some(c) = decoded else { return false };
        s.esc = Esc::None;
        s.chars += u32::from(counted);
        let mut utf8 = [0u8; 4];
        let text = c.encode_utf8(&mut utf8).as_bytes();
        self.feed(top, depth, s, text)
    }

    /// Handle the closing quote.
    fn finish_string(&self, st: &mut State) -> bool {
        let depth = st.depth;
        let Lex::Str(s) = &mut st.lex else { return false };
        let exact = self.candidates(s).zip(s.range).and_then(|(set, r)| set.exact(r));
        if !s.key {
            if !s.free && exact.is_none() {
                return false;
            }
            self.finish_value(st);
            return true;
        }
        let buf = std::mem::take(&mut s.buf);
        let free = s.free;
        let Frame::Obj(f) = &mut st.top else { return false };
        let o = self.object(f.node);
        if let Some(i) = exact {
            // A declared key is never "additional", even if it was already used.
            let Some(val) = o.vals[i].filter(|_| self.key_allowed(o, f, depth, i)) else { return false };
            f.val = val;
            f.seen.set(i);
            f.n_missing -= u32::from(o.required[i]);
        } else {
            let mut prev = f.extra.as_ref();
            while let Some(e) = prev {
                if e.key == buf {
                    return false;
                }
                prev = e.prev.as_ref();
            }
            let Some(val) = o.additional.filter(|_| free) else { return false };
            f.val = val;
            f.extra = Some(Arc::new(ExtraKey { key: buf, prev: f.extra.take() }));
        }
        f.n_seen += 1;
        f.phase = ObjPhase::Colon;
        st.lex = Lex::Ready;
        true
    }

    fn number_done(&self, n: &NumState) -> bool {
        let spec = self.number(n.node);
        n.stage.is_terminal()
            && match spec.int {
                Some(i) => {
                    let v = if n.neg { -n.mant } else { n.mant };
                    v >= i.min && v <= i.max && v % i.step == 0
                }
                None => {
                    let (min, max) = limits_for(spec, n.neg);
                    any_within(n.mant, n.mant, n.scale, min, max)
                }
            }
    }
}

#[derive(PartialEq)]
enum Overlap {
    None,
    Some,
    All,
}

/// A quick look at whether `b` could come next. It only rules out what no schema allows there: a full step copies
/// the state, and with hundreds of alternatives that takes a millisecond or more for all 256 bytes.
fn may_follow(lex: &Lex, b: u8) -> bool {
    match lex {
        Lex::Ready => is_ws(b) || b.is_ascii_digit() || b"\"{}[],:-tfn".contains(&b),
        Lex::Done => is_ws(b),
        Lex::Literal { text, pos } => text.get(usize::from(*pos)) == Some(&b),
        Lex::Number(_) => is_ws(b) || b.is_ascii_digit() || b"+-.eE,}]".contains(&b),
        Lex::NumberLiteral { .. } | Lex::Str(_) => true,
    }
}

/// How the 16-bit values starting with the hex digits `acc` relate to `lo..=hi`.
fn matches_prefix_range(acc: u16, shift: u32, lo: u32, hi: u32) -> Overlap {
    let first = u32::from(acc) << shift;
    let last = first | ((1 << shift) - 1);
    if first >= lo && last <= hi {
        Overlap::All
    } else if last < lo || first > hi {
        Overlap::None
    } else {
        Overlap::Some
    }
}

fn start_null(st: &mut State) -> bool {
    st.lex = Lex::Literal { text: b"null", pos: 1 };
    true
}

fn start_literal(st: &mut State, b: u8, only: Option<bool>) -> bool {
    let (value, text): (bool, &'static [u8]) = match b {
        b't' => (true, b"true"),
        b'f' => (false, b"false"),
        _ => return false,
    };
    st.lex = Lex::Literal { text, pos: 1 };
    only.is_none_or(|o| o == value)
}

// -----------------------------------------------------------------------------
// Numbers
// -----------------------------------------------------------------------------

fn step_number(spec: &NumberSpec, n: &mut NumState, b: u8) -> bool {
    use NumStage::*;
    let bounded = spec.is_bounded();
    let real = !spec.integer;
    let stage = match (n.stage, b) {
        // `-0` is legal JSON but not an integer to most parsers.
        (AfterMinus, b'0') if n.neg && !real => return false,
        (AfterMinus, b'0') => LeadingZero,
        (AfterMinus, b'1'..=b'9') | (IntDigits, b'0'..=b'9') => IntDigits,
        (LeadingZero | IntDigits, b'.') if real => AfterDot,
        // Bounded numbers are written out in full, so the limits can be checked digit by digit.
        (LeadingZero | IntDigits | FracDigits, b'e' | b'E') if real && !bounded => AfterExp,
        (AfterDot | FracDigits, b'0'..=b'9') => FracDigits,
        (AfterExp, b'+' | b'-') => AfterExpSign,
        (AfterExp | AfterExpSign | ExpDigits, b'0'..=b'9') => ExpDigits,
        _ => return false,
    };
    n.stage = stage;
    if !bounded {
        return true;
    }
    if b.is_ascii_digit() {
        n.mant = n.mant * 10 + i128::from(b - b'0');
        n.digits += 1;
        n.scale += u32::from(stage == FracDigits);
        if n.digits > MAX_BOUNDED_DIGITS {
            return false;
        }
    }
    // A decimal point needs at least one more digit.
    !(stage == AfterDot && n.digits == MAX_BOUNDED_DIGITS) && feasible(spec, n)
}

fn magnitude(mant: i128, scale: u32) -> f64 {
    // Parsing is correctly rounded, which matches how a client will read the same digits.
    format!("{mant}e-{scale}").parse().unwrap_or(f64::MAX)
}

/// Whether the digits so far can still be extended to a number the schema allows.
fn feasible(spec: &NumberSpec, n: &NumState) -> bool {
    if !spec.is_bounded() {
        return true;
    }
    let rest = MAX_BOUNDED_DIGITS - n.digits.min(MAX_BOUNDED_DIGITS);
    // How many more digits there may be before the decimal point.
    let extra = if n.stage == NumStage::IntDigits { rest } else { 0 };
    if let Some(i) = spec.int {
        let (lo, hi) = if n.neg { (-i.max, -i.min) } else { (i.min, i.max) };
        if n.stage == NumStage::AfterMinus {
            return first_multiple(lo.max(1), i.step) <= hi;
        }
        return (0..=extra).any(|k| {
            let p = 10i128.pow(k);
            let first = n.mant.saturating_mul(p);
            first_multiple(first.max(lo), i.step) <= hi.min(first.saturating_add(p - 1))
        });
    }
    let (min, max) = limits_for(spec, n.neg);
    if n.stage == NumStage::AfterMinus {
        return any_first_digit(spec, n);
    }
    // With all digits used, the number is one of these, divided by a power of ten. Fewer digits are the same as
    // zeros at the end.
    let first = n.mant * 10i128.pow(rest);
    let last = first + 10i128.pow(rest) - 1;
    (0..=extra).any(|k| any_within(first, last, n.scale + rest - k, min, max))
}

/// The limits for the digits after the sign.
fn limits_for(spec: &NumberSpec, neg: bool) -> (Option<Bound>, Option<Bound>) {
    let flip = |b: Option<Bound>| b.map(Bound::negated);
    if neg { (flip(spec.max), flip(spec.min)) } else { (spec.min, spec.max) }
}

fn any_first_digit(spec: &NumberSpec, n: &NumState) -> bool {
    (0..10).any(|digit| {
        let stage = if digit == 0 { NumStage::LeadingZero } else { NumStage::IntDigits };
        feasible(spec, &NumState { stage, mant: digit, digits: 1, ..*n })
    })
}

/// Whether the limits leave any number that can be written out in `MAX_BOUNDED_DIGITS` digits.
pub(crate) fn can_be_written(spec: &NumberSpec) -> bool {
    [false, true].into_iter().any(|neg| {
        any_first_digit(spec, &NumState { node: 0, stage: NumStage::AfterMinus, neg, mant: 0, scale: 0, digits: 0 })
    })
}

/// Whether any of the numbers `first..=last`, divided by `10^scale`, is within the limits.
///
/// The digits are compared as they are written. A fraction must also stay inside an exclusive limit after rounding to
/// `f64`: `0.99999999999999999999` is below 1, but a client reads 1.
fn any_within(first: i128, last: i128, scale: u32, min: Option<Bound>, max: Option<Bound>) -> bool {
    // Nearly always a rough look is enough. It is off by a few units in the 16th digit.
    let rough = |mant: i128| {
        let v = mant as f64 / 10f64.powi(scale as i32);
        (v * (1.0 - 1e-12), v * (1.0 + 1e-12))
    };
    let ((a, a_up), (_, b_up)) = (rough(first), rough(last));
    if max.is_some_and(|m| a > m.value) || min.is_some_and(|m| b_up < m.value) {
        return false;
    }
    if min.is_none_or(|m| a > m.value) && max.is_none_or(|m| a_up < m.value) {
        return true;
    }
    // The first and last of them inside the limits, with `places` digits after the decimal point.
    let within = |first: i128, last: i128, places: u32| {
        let low = min.map_or(first, |m| {
            let (floor, exact) = m.exact.floor_at(places);
            first.max(floor.saturating_add(i128::from(!exact || m.exclusive)))
        });
        let high = max.map_or(last, |m| {
            let (floor, exact) = m.exact.floor_at(places);
            last.min(floor.saturating_sub(i128::from(exact && m.exclusive)))
        });
        (low <= high).then_some((low, high))
    };
    let Some((low, high)) = within(first, last, scale) else { return false };
    let unit = 10i128.checked_pow(scale);
    // The whole numbers among them: rounding is no concern there, as many clients read those exactly.
    let whole = unit.is_some_and(|u| within(first.div_euclid(u) + i128::from(first.rem_euclid(u) != 0), last.div_euclid(u), 0).is_some());
    if whole {
        return true;
    }
    // Larger digits never round to a smaller number, so look for the first one that stays above the lower limit.
    let open = |b: Option<Bound>| b.filter(|b| b.exclusive).map(|b| b.value);
    let clear = |mant: i128| open(min).is_none_or(|m| magnitude(mant, scale) > m);
    if !clear(high) {
        return false;
    }
    let (mut low, mut end) = (low, high);
    while low < end {
        let mid = low + (end - low) / 2;
        if clear(mid) { end = mid } else { low = mid + 1 }
    }
    open(max).is_none_or(|m| magnitude(low, scale) < m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_schema::SchemaOptions;
    use crate::tool_fsm::{ToolCallFsm, ToolParamSchema};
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
        assert!(fsm.can_end());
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
        assert!(tfsm.can_end());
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

    #[test]
    fn anyof_object_union_supports_second_variant_and_escaped_enum_const() {
        let union_schema = json!({
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "kind": { "const": "text" },
                        "body": { "type": "string", "enum": ["line1\n\"quoted\"\\end"] }
                    },
                    "required": ["kind", "body"],
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": {
                        "kind": { "const": "image" },
                        "url": { "type": "string" }
                    },
                    "required": ["kind", "url"],
                    "additionalProperties": false
                }
            ]
        });

        // Variant 2 (image block) MUST succeed even though both variants start with '{'!
        let mut f2 = JsonFsm::from_json_schema_value(&union_schema);
        assert!(f2.advance_bytes(br#"{"kind":"image","url":"https://example.com/a.png"}"#));
        assert!(f2.is_complete());

        // Variant 1 with escaped quote, newline, and backslash inside enum string MUST match!
        let mut f1 = JsonFsm::from_json_schema_value(&union_schema);
        assert!(f1.advance_bytes(br#"{"kind":"text","body":"line1\n\"quoted\"\\end"}"#));
        assert!(f1.is_complete());

        // Mixing variant 1 key with variant 2 field MUST be rejected!
        let mut f_bad = JsonFsm::from_json_schema_value(&union_schema);
        assert!(!f_bad.advance_bytes(br#"{"kind":"image","body":"line1\n\"quoted\"\\end"}"#));

        // 256-bit first-byte mask must match can_accept_bytes(&[b]) on every single byte!
        let f_mask = JsonFsm::from_json_schema_value(&union_schema);
        let mask = f_mask.allowed_first_byte_mask();
        for b in 0u8..=255u8 {
            let bit = ((mask[(b as usize) >> 6] >> ((b as usize) & 63)) & 1) != 0;
            assert_eq!(bit, f_mask.can_accept_bytes(&[b]), "mask mismatch at byte {b}");
        }
    }

    #[test]
    fn recursive_multi_ref_schema_compiles_in_constant_nodes_and_enforces_recursion() {
        // Classic 4-way self-referential AST schema ({op, args[], then, else}) that used to explode to 26M+ nodes!
        let ast = json!({
            "$defs": {
                "Expr": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string" },
                        "args": { "type": "array", "items": { "$ref": "#/$defs/Expr" } },
                        "then": { "anyOf": [{ "$ref": "#/$defs/Expr" }, { "type": "null" }] },
                        "else": { "anyOf": [{ "$ref": "#/$defs/Expr" }, { "type": "null" }] }
                    },
                    "required": ["op"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/Expr"
        });
        let compiled = CompiledSchema::compile(&ast).expect("recursive schema must compile");
        assert!(
            compiled.compiled_node_count() <= 16,
            "memoized recursive schema should use tiny node count, got {}",
            compiled.compiled_node_count()
        );
        let mut fsm = JsonFsm::from_schema(compiled);
        assert!(fsm.advance_bytes(br#"{"op":"if","args":[{"op":"lit"}],"then":{"op":"a"},"else":null}"#));
        assert!(fsm.is_complete());

        // Impossible required key with additionalProperties=false must return Err (HTTP 400)!
        let bad = json!({
            "type": "object",
            "properties": { "a": { "type": "integer" } },
            "required": ["a", "missing_key"],
            "additionalProperties": false
        });
        assert!(CompiledSchema::compile(&bad).is_err());
    }

    #[test]
    fn tuple_intersections_and_exact_integer_limits() {
        let schema = json!({"type":"array","allOf":[
            {"prefixItems":[{"type":"string"}]}, {"items":{"type":"integer"}}
        ]});
        assert!(accepts(schema.clone(), "[]"));
        assert!(!accepts(schema, r#"["x"]"#));
        let schema = json!({"type":"array","allOf":[
            {"prefixItems":[{"type":"integer"}],"items":false}, {"items":{"minimum":3}}
        ]});
        assert!(accepts(schema.clone(), "[3]"));
        assert!(!accepts(schema.clone(), "[2]"));
        assert!(!accepts(schema, "[3,4]"));
        let lo = json!({"type":"integer","allOf":[{"minimum":9007199254740992u64},{"minimum":9007199254740993u64}]});
        assert!(accepts(lo.clone(), "9007199254740993"));
        assert!(!accepts(lo, "9007199254740992"));
        assert!(!accepts(json!({"type":"integer","maximum":-9007199254740993i64}), "-9007199254740992"));
        assert!(CompiledSchema::compile(&json!({"type":"integer","multipleOf":9007199254740993u64})).is_err());
    }

    fn accepts(schema: Value, text: &str) -> bool {
        let mut fsm = JsonFsm::from_schema(CompiledSchema::compile(&schema).unwrap());
        fsm.advance_bytes(text.as_bytes()) && fsm.is_complete()
    }

    fn refused(schema: Value) -> String {
        CompiledSchema::compile(&schema).expect_err("schema must be refused").to_string()
    }

    #[test]
    fn references_that_consume_nothing_are_refused() {
        let msg = refused(json!({"anyOf": [{"$ref": "#"}, {"type": "string"}]}));
        assert!(msg.contains("refers to itself"), "{msg}");
        refused(json!({"$ref": "#"}));
        refused(json!({"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"}));
        // Recursion that does consume text, but can never stop.
        let msg = refused(json!({"type": "object", "properties": {"a": {"$ref": "#"}}, "required": ["a"]}));
        assert!(msg.contains("finite"), "{msg}");
        // Deep and wide input must fail cleanly instead of exhausting the stack or memory.
        let mut deep = json!({"type": "string"});
        for _ in 0..100 {
            deep = json!({"allOf": [deep, {"minLength": 1}]});
        }
        let _ = CompiledSchema::compile(&deep);
        refused(json!({"$defs": {"N": {"allOf": [{"$ref": "#/$defs/N"}, {"type": "object"}]}}, "$ref": "#/$defs/N"}));
    }

    #[test]
    fn additional_properties_follow_the_schema() {
        let base = json!({"type": "object", "properties": {"a": {"type": "integer"}}});
        assert!(accepts(base.clone(), r#"{"a": 1, "b": "x"}"#), "open unless the schema says otherwise");
        assert!(!accepts(base.clone(), r#"{"b": 1, "a": "x"}"#), "declared keys keep their type");
        let strict = SchemaOptions { closed_by_default: true, lenient: false };
        let mut fsm = JsonFsm::from_schema(CompiledSchema::compile_with(&base, strict).unwrap());
        assert!(!fsm.advance_bytes(br#"{"b"#));

        let map = json!({"type": "object", "additionalProperties": {"type": "integer"}});
        assert!(accepts(map.clone(), r#"{"x": 1, "y": 2}"#));
        assert!(!accepts(map.clone(), r#"{"x": "1"}"#));
        assert!(!accepts(map, r#"{"x": 1, "x": 2}"#), "repeated key");
        let closed = json!({"type": "object", "properties": {}, "additionalProperties": false});
        assert!(accepts(closed.clone(), "{ }"));
        assert!(!accepts(closed, r#"{"x":1}"#));
    }

    #[test]
    fn escapes_decode_like_a_json_parser() {
        let rocket = json!({"const": "🚀"});
        assert!(accepts(rocket.clone(), r#""\uD83D\uDE80""#));
        assert!(accepts(rocket.clone(), "\"🚀\""));
        assert!(!accepts(rocket, r#""\uD83D""#));
        let text = json!({"type": "string"});
        assert!(accepts(text.clone(), r#""\ud83d\ude80 \u00e9 \n""#));
        for bad in [r#""\uD83D""#, r#""\uD83Dx""#, r#""\uD83D\n""#, r#""\uDE80""#, r#""\uD83DA""#] {
            assert!(!accepts(text.clone(), bad), "{bad}");
        }
        let mut fsm = JsonFsm::from_json_schema_value(&text);
        assert!(!fsm.advance_bytes(b"\"\xC0\xAF\""), "invalid UTF-8");
        // An escape that cannot lead to an allowed value is refused at its first wrong digit.
        let mut fsm = JsonFsm::from_json_schema_value(&json!({"enum": ["é", "x"]}));
        assert!(fsm.advance_bytes(br#""\u00"#));
        assert!(!fsm.can_accept_bytes(b"1"));
        assert!(fsm.advance_bytes(br#"e9""#) && fsm.is_complete());
    }

    #[test]
    fn unions_keep_every_alternative() {
        let many: Vec<Value> = (0..40)
            .map(|i| json!({"type": "object", "properties": {"k": {"const": format!("k{i}")}}, "required": ["k"]}))
            .collect();
        assert!(accepts(json!({ "anyOf": many }), r#"{"k": "k39"}"#));
        let too_many: Vec<Value> = (0..300)
            .map(|i| json!({"type": "object", "properties": {"k": {"const": i}}, "required": ["k"]}))
            .collect();
        refused(json!({ "anyOf": too_many }));
        // 300 plain constants are one alternative, not 300.
        let consts: Vec<Value> = (0..300).map(|i| json!({"const": format!("v{i}")})).collect();
        assert!(accepts(json!({ "anyOf": consts }), r#""v299""#));

        let mixed = json!({"anyOf": [{"enum": ["a", "b"]}, {"enum": ["c", 1, null, {"k": [1]}]}]});
        for ok in [r#""a""#, r#""c""#, "1", "null", r#"{ "k" : [ 1 ] }"#] {
            assert!(accepts(mixed.clone(), ok), "{ok}");
        }
        assert!(!accepts(mixed, r#"{"k": [2]}"#));

        let msg = refused(json!({"oneOf": [{"type": "number"}, {"type": "integer"}]}));
        assert!(msg.contains("oneOf"), "{msg}");
        let tagged = json!({"oneOf": [
            {"type": "object", "properties": {"t": {"const": "a"}}, "required": ["t"]},
            {"type": "object", "properties": {"t": {"const": "b"}, "n": {"type": "integer"}}, "required": ["t"]}
        ]});
        assert!(accepts(tagged, r#"{"t":"b","n":1}"#));
        // Ambiguous list items must not multiply the live alternatives.
        let items = json!({"type": "array", "items": {"anyOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}}},
            {"type": "object", "properties": {"b": {"type": "integer"}}}
        ]}});
        let mut fsm = JsonFsm::from_json_schema_value(&items);
        assert!(fsm.advance_bytes(format!("[{}{{}}]", "{},".repeat(500)).as_bytes()));
        assert!(fsm.is_complete());
    }

    #[test]
    fn limits_are_enforced_or_refused() {
        let int = json!({"type": "integer", "minimum": 8, "maximum": 120, "multipleOf": 4});
        for (text, ok) in [("8", true), ("120", true), ("4", false), ("121", false), ("10", false), ("-8", false)] {
            assert_eq!(accepts(int.clone(), text), ok, "{text}");
        }
        let real = json!({"type": "number", "exclusiveMinimum": 0, "maximum": 1.5});
        for (text, ok) in [("0", false), ("0.0", false), ("0.01", true), ("1.5", true), ("1.51", false), ("2", false)] {
            assert_eq!(accepts(real.clone(), text), ok, "{text}");
        }
        let list = json!({"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3});
        for (text, ok) in [("[]", false), ("[1]", false), ("[1,2]", true), ("[1,2,3]", true), ("[1,2,3,4]", false)] {
            assert_eq!(accepts(list.clone(), text), ok, "{text}");
        }
        let text = json!({"type": "string", "minLength": 2, "maxLength": 3});
        for (t, ok) in [("\"a\"", false), ("\"🚀é\"", true), ("\"abc\"", true), ("\"abcd\"", false), ("\"\\n\\u0041b\"", true)] {
            assert_eq!(accepts(text.clone(), t), ok, "{t}");
        }
        let both = json!({"allOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]}
        ]});
        assert!(accepts(both.clone(), r#"{"a": 1, "b": "x"}"#));
        assert!(!accepts(both, r#"{"a": 1}"#));

        for kw in [
            json!({"type": "string", "pattern": "^a"}),
            json!({"type": "array", "uniqueItems": true}),
            json!({"type": "object", "patternProperties": {"a": {}}}),
            json!({"type": "number", "multipleOf": 0.01}),
            json!({"not": {"type": "string"}}),
        ] {
            let msg = refused(kw.clone());
            assert!(msg.contains("unsupported"), "{kw}: {msg}");
        }
        for impossible in [
            json!({"type": "integer", "minimum": 5, "maximum": 4}),
            json!({"type": "integer", "exclusiveMinimum": 1, "exclusiveMaximum": 2}),
            json!({"type": "string", "minLength": 3, "maxLength": 2}),
            json!({"allOf": [{"type": "string"}, {"type": "integer"}]}),
        ] {
            refused(impossible);
        }
    }

    /// Every byte the grammar allows next.
    fn legal(fsm: &JsonFsm) -> Vec<u8> {
        let mask = fsm.allowed_first_byte_mask();
        (0..=255).filter(|b| mask[usize::from(b >> 6)] >> (b & 63) & 1 == 1).collect()
    }

    #[test]
    fn the_mask_holds_exactly_the_bytes_that_can_follow() {
        let mut state = 88_172_645_463_325_252u64;
        let mut random = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) as usize % n
        };
        let kinds: Vec<Value> = (0..30).map(|i| json!({"type": "object", "required": ["kind", "v"], "properties": {
            "kind": {"const": format!("k{i}")}, "v": {"type": "number", "minimum": i}}})).collect();
        let schemas = [
            json!({"type": "array", "items": {"anyOf": kinds}}),
            json!({"anyOf": [{"type": "null"}, {"type": "boolean"}, {"enum": [1.5, -2, "x", "\u{e9}"]}, {"type": "string", "maxLength": 3}]}),
            json!({"type": ["integer", "array", "object"], "minimum": -5, "maximum": 1200, "maxItems": 3}),
            json!(true),
        ];
        for schema in schemas {
            let start = JsonFsm::from_schema(CompiledSchema::compile(&schema).unwrap());
            for _ in 0..60 {
                let mut fsm = start.clone();
                for _ in 0..40 {
                    let tried: Vec<u8> = (0..=255).filter(|b| fsm.can_accept_bytes(&[*b])).collect();
                    assert_eq!(legal(&fsm), tried, "{schema}");
                    if tried.is_empty() { break; }
                    assert!(fsm.advance_bytes(&[tried[random(tried.len())]]));
                }
            }
        }
    }

    #[test]
    fn keywords_of_the_wrong_type_are_refused() {
        for schema in [
            json!({"type": "object", "required": "a"}), json!({"allOf": "bad"}), json!({"anyOf": {}}), json!({"$ref": 42}),
            json!({"enum": 1}), json!({"type": "array", "prefixItems": true}), json!({"allOf": [{"required": "a"}, {"required": ["b"]}]}),
            json!({"anyOf": [{"$ref": 42}], "type": "string"}),
        ] {
            let err = CompiledSchema::compile(&schema).unwrap_err().to_string();
            assert!(err.contains("invalid JSON Schema") && err.contains("must be"), "{schema}: {err}");
            // Tool schemas are enforced as far as possible.
            assert!(CompiledSchema::compile_with(&schema, SchemaOptions { lenient: true, ..Default::default() }).is_ok(), "{schema}");
        }
    }

    #[test]
    fn equal_numbers_match_however_they_are_written() {
        let accepts = |schema: Value, text: &str| {
            let mut fsm = JsonFsm::from_schema(CompiledSchema::compile(&schema).unwrap());
            fsm.advance_bytes(text.as_bytes()) && fsm.is_complete()
        };
        assert!(accepts(json!({"allOf": [{"enum": [1, 2]}, {"enum": [2.0, 3]}]}), "2"));
        assert!(accepts(json!({"allOf": [{"const": 2}, {"const": 2.0}]}), "2"));
        assert!(accepts(json!({"const": [2, {"a": 1.0}], "enum": [[2.0, {"a": 1}]]}), "[2,{\"a\":1.0}]"));
        refused(json!({"allOf": [{"const": 2}, {"const": 2.5}]}));
        refused(json!({"allOf": [{"enum": ["2"]}, {"enum": [2]}]}));
        // There is no such number that every client reads exactly, but the schema is not impossible.
        let far = json!({"type": "integer", "minimum": 9_007_199_254_740_993i64, "multipleOf": 2});
        assert!(refused(far.clone()).contains("unsupported"));
        assert!(refused(json!({"anyOf": [far, {"type": "string"}]})).contains("unsupported"), "not dropped in silence");
        assert!(accepts(json!({"anyOf": [{"type": "integer", "minimum": 3, "maximum": 3, "multipleOf": 2}, {"type": "string"}]}), "\"x\""));
    }

    #[test]
    fn a_part_only_closes_the_keys_it_knows() {
        let accepts = |schema: &Value, text: &str| {
            let mut fsm = JsonFsm::from_schema(CompiledSchema::compile(schema).unwrap());
            fsm.advance_bytes(text.as_bytes()) && fsm.is_complete()
        };
        // The first part allows no key but `a`, whatever the second one lists.
        let part = json!({"type": "object", "allOf": [
            {"properties": {"a": {"type": "integer"}}, "unevaluatedProperties": false}, {"properties": {"b": {"type": "integer"}}}]});
        assert!(accepts(&part, r#"{"a":1}"#) && !accepts(&part, r#"{"a":1,"b":2}"#));
        // Next to `allOf` it knows the keys of all parts.
        let whole = json!({"type": "object", "unevaluatedProperties": false, "allOf": [
            {"properties": {"a": {"type": "integer"}}}, {"properties": {"b": {"type": "integer"}}}]});
        assert!(accepts(&whole, r#"{"a":1,"b":2}"#) && !accepts(&whole, r#"{"c":1}"#));
        let by_ref = json!({"$defs": {"p": {"properties": {"a": {}}, "unevaluatedProperties": false}}, "$ref": "#/$defs/p",
            "type": "object", "properties": {"b": {}}});
        assert!(accepts(&by_ref, r#"{"a":1}"#) && !accepts(&by_ref, r#"{"b":1}"#));
        assert!(refused(json!({"allOf": [{"unevaluatedProperties": false, "anyOf": [{"properties": {"a": {}}}]}]})).contains("unsupported"));
    }

    #[test]
    fn number_limits_never_lead_into_a_dead_end() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) as usize % n
        };
        let after = |x: f64, steps: u32| (0..steps).fold(x, |x, _| x.next_up());
        let mut limits = vec![
            (0.0, 100.0), (-5.5, -5.25), (1234.5, 1234.6), (0.0, 3e-29), (-3e-29, 0.0), (1.0, after(1.0, 2)), (1.0, after(1.0, 3)),
            (-after(0.1, 2), -0.1), (1e15, after(1e15, 2)), (9.99e28, 1e29), (-1e-20, 1e-20), (999_999.5, 1_000_000.5),
        ];
        for _ in 0..60 {
            let x = (random(2_000_000) as f64 - 1e6) / 10f64.powi(random(12) as i32);
            limits.push((x, after(x, 2 + random(5) as u32)));
        }
        for (low, high) in limits {
            for exclusive in [true, false] {
                let (min, max) = if exclusive { ("exclusiveMinimum", "exclusiveMaximum") } else { ("minimum", "maximum") };
                let start = JsonFsm::from_json_schema_value(&json!({"type": "number", min: low, max: high}));
                for _ in 0..40 {
                    let (mut fsm, mut text) = (start.clone(), String::new());
                    loop {
                        // White space is always legal around a value, but leads nowhere.
                        let next: Vec<u8> = legal(&fsm).into_iter().filter(|b| !b.is_ascii_whitespace()).collect();
                        if next.is_empty() || fsm.is_complete() && random(4) == 0 { break; }
                        let b = next[random(next.len())];
                        assert!(fsm.advance_bytes(&[b]));
                        text.push(char::from(b));
                    }
                    assert!(fsm.is_complete(), "stuck after {text:?} between {low:e} and {high:e}");
                    let v: f64 = text.parse().unwrap();
                    let inside = if exclusive { low < v && v < high } else { low <= v && v <= high };
                    assert!(inside, "{text} is not between {low:e} and {high:e}");
                }
                if !exclusive {
                    for v in [low, high].into_iter().filter(|v| v.to_string().len() <= 30) {
                        let mut fsm = start.clone();
                        assert!(fsm.advance_bytes(v.to_string().as_bytes()) && fsm.is_complete(), "{v} between {low:e} and {high:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn number_limits_are_compared_digit_by_digit() {
        let accepts = |schema: &Value, text: &str| {
            let mut fsm = JsonFsm::from_schema(CompiledSchema::compile(schema).unwrap());
            fsm.advance_bytes(text.as_bytes()) && fsm.is_complete()
        };
        let edge = 1i64 << 53;
        for (key, limit, good, bad) in [
            ("maximum", json!(edge), vec!["9007199254740992", "9007199254740992.0"], vec!["9007199254740993", "9007199254740992.1"]),
            ("minimum", json!(-edge), vec!["-9007199254740992"], vec!["-9007199254740993", "-9007199254740992.01"]),
            ("maximum", json!(edge + 1), vec!["9007199254740993"], vec!["9007199254740994"]),
            ("exclusiveMaximum", json!(edge + 1), vec!["9007199254740992"], vec!["9007199254740993"]),
            ("exclusiveMinimum", json!(edge), vec!["9007199254740993", "9007199254740993.0"], vec!["9007199254740992", "9007199254740992.5"]),
            ("maximum", json!(u64::MAX), vec!["18446744073709551615"], vec!["18446744073709551616"]),
            ("maximum", json!(1), vec!["1", "1.000", "0.99999999999999999999"], vec!["1.00000000000000001"]),
            ("exclusiveMaximum", json!(1), vec!["0.9999999999999999"], vec!["1", "0.99999999999999999999"]),
            ("maximum", json!(0.1), vec!["0.1", "0.10"], vec!["0.1000000000000000055"]),
            ("minimum", json!(-0.1), vec!["-0.1", "0"], vec!["-0.1000000000000000055"]),
            ("maximum", json!(1e22), vec!["10000000000000000000000"], vec!["10000000000000000000001"]),
        ] {
            let schema = json!({"type": "number", key: limit});
            for text in good { assert!(accepts(&schema, text), "{schema} {text}"); }
            for text in bad { assert!(!accepts(&schema, text), "{schema} {text}"); }
        }
        // Between two limits, and after combining schemas.
        let one = json!({"type": "number", "minimum": edge + 1, "maximum": edge + 1});
        assert!(accepts(&one, "9007199254740993") && !accepts(&one, "9007199254740992") && !accepts(&one, "9007199254740994"));
        let open = json!({"type": "number", "exclusiveMinimum": edge, "exclusiveMaximum": edge + 2});
        assert!(accepts(&open, "9007199254740993") && !accepts(&open, "9007199254740992") && !accepts(&open, "9007199254740994"));
        let both = json!({"type": "number", "allOf": [{"maximum": edge + 1}, {"maximum": edge}]});
        assert!(accepts(&both, "9007199254740992") && !accepts(&both, "9007199254740993"));
        for empty in [
            json!({"type": "number", "minimum": edge + 1, "maximum": edge}),
            json!({"type": "number", "exclusiveMinimum": edge + 1, "maximum": edge + 1}),
        ] {
            assert!(CompiledSchema::compile(&empty).unwrap_err().to_string().contains("never be satisfied"), "{empty}");
        }
        CompiledSchema::compile(&json!({"oneOf": [{"type": "number", "maximum": edge}, {"type": "number", "minimum": edge + 1}]})).unwrap();
        CompiledSchema::compile(&json!({"oneOf": [{"type": "number", "maximum": edge}, {"const": edge + 1}]})).unwrap();
        assert!(CompiledSchema::compile(&json!({"oneOf": [{"type": "number", "exclusiveMaximum": edge + 1}, {"type": "number", "minimum": edge}]})).is_err());
    }

    #[test]
    fn whole_number_limits_agree_with_integer_arithmetic() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut random = move |n: i128| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            i128::from(state >> 20) % n
        };
        for _ in 0..4000 {
            let centre = [0, 1 << 53, -(1 << 53), 1 << 60, i128::from(i64::MIN) + 8, i128::from(u64::MAX) - 8][random(6) as usize];
            let mut number = || centre + random(9) - 4;
            let (low, high, v) = (number(), number(), number());
            let json = |v: i128| i64::try_from(v).map_or_else(|_| json!(u64::try_from(v).unwrap()), |v| json!(v));
            let (open_low, open_high) = (random(2) == 1, random(2) == 1);
            let schema = json!({"type": "number", if open_low { "exclusiveMinimum" } else { "minimum" }: json(low),
                if open_high { "exclusiveMaximum" } else { "maximum" }: json(high)});
            let inside = low + i128::from(open_low) <= v && v <= high - i128::from(open_high);
            let accepted = CompiledSchema::compile(&schema).is_ok_and(|s| {
                let mut fsm = JsonFsm::from_schema(s);
                fsm.advance_bytes(v.to_string().as_bytes()) && fsm.is_complete()
            });
            assert_eq!(accepted, inside, "{schema} {v}");
        }
    }

    #[test]
    fn malformed_keywords_are_refused_wherever_they_are() {
        for bad in [
            json!({"properties": 1}), json!({"properties": {"a": 1}}), json!({"required": [7]}), json!({"required": "a"}),
            json!({"uniqueItems": "yes"}), json!({"type": false}), json!({"type": "text"}), json!({"type": []}), json!({"type": ["string", 1]}),
            json!({"items": 3}), json!({"prefixItems": [1]}), json!({"additionalProperties": "no"}), json!({"unevaluatedProperties": 0}),
            json!({"minLength": "1"}), json!({"maxItems": -1}), json!({"minProperties": 1.5}), json!({"minimum": "1"}), json!({"maximum": true}),
            json!({"exclusiveMinimum": "1"}), json!({"multipleOf": 0}), json!({"anyOf": [1]}), json!({"enum": 5}), json!({"$ref": 5}),
        ] {
            let mut with_enum = bad.clone();
            with_enum.as_object_mut().unwrap().entry("enum").or_insert(json!([5, "a", {"b": 2}]));
            let mut beside_ref = bad.clone();
            beside_ref.as_object_mut().unwrap().entry("$ref").or_insert(json!("#/$defs/x"));
            for schema in [
                bad.clone(), with_enum, json!({"allOf": [bad]}), json!({"type": "object", "allOf": [bad, {"properties": {"b": {}}}]}),
                json!({"allOf": [{"allOf": [bad]}, {}]}), json!({"anyOf": [bad, {"type": "null"}]}), json!({"type": "null", "anyOf": [bad, {}]}),
                json!({"properties": {"a": bad}}), json!({"$ref": "#/$defs/y", "type": "object", "$defs": {"y": bad}}),
                json!({"allOf": [beside_ref, {}], "$defs": {"x": {}}}),
                // Next to something impossible, in either order, and where nothing looks at it later.
                json!({"type": "object", "properties": {"b": false}, "allOf": [{"properties": {"b": bad}}]}),
                json!({"type": "object", "allOf": [{"properties": {"b": bad}}, {"properties": {"b": false}}]}),
                json!({"type": "object", "properties": {"b": {"allOf": [false, bad]}}}), json!({"type": "object", "properties": {"b": {"allOf": [bad, false]}}}),
                json!({"anyOf": [{"allOf": [false, bad]}, {"type": "null"}]}), json!({"type": "array", "prefixItems": [false, bad]}),
                json!({"type": "array", "items": [{}, bad]}), json!({"type": "boolean", "properties": {"a": bad}}),
                json!({"type": "boolean", "additionalProperties": bad}), json!({"type": "boolean", "items": bad}), json!({"type": "boolean", "contains": {"not": bad}}),
                json!({"type": "integer", "$defs": {"unused": bad}}), json!({"type": "integer", "definitions": {"unused": bad}}),
                json!({"$ref": "#/x-parts/y", "x-parts": {"y": {"properties": {"b": {"allOf": [false, bad]}}}}}),
                json!({"type": "object", "properties": {"b": false}, "allOf": [{"properties": {"b": {"$ref": "#/x-parts/y"}}}], "x-parts": {"y": bad}}),
                json!({"type": "null", "$defs": {"unused": {"$ref": "#/x-parts/y"}}, "x-parts": {"y": {"$ref": "#/x-parts/z"}, "z": bad}}),
            ] {
                let err = CompiledSchema::compile(&schema).map(|_| ()).expect_err(&schema.to_string()).to_string();
                assert!(err.contains("invalid JSON Schema") && err.contains("must be"), "{schema}: {err}");
                let lenient = SchemaOptions { lenient: true, ..Default::default() };
                let _ = CompiledSchema::compile_with(&schema, lenient);
            }
        }
        for empty in [json!({"allOf": []}), json!({"anyOf": []}), json!({"oneOf": []}), json!({"type": "array", "prefixItems": []})] {
            assert!(CompiledSchema::compile(&empty).unwrap_err().to_string().contains("at least one schema"), "{empty}");
        }
        // A part of a document that refers to all of it.
        let document = json!({"type": "object", "properties": {"a": {"type": "null"}, "b": {"$ref": "#"}, "c": {"type": false}}});
        for (part, ok) in [("a", true), ("b", false)] {
            let compiled = CompiledSchema::compile_within(&document, &document["properties"][part], SchemaOptions::default());
            assert_eq!(compiled.is_ok(), ok, "{part}");
        }
        // The same shapes as data, or as the names of keys, are fine.
        for good in [
            json!({"enum": [{"type": false}, {"minimum": "1"}]}), json!({"const": {"allOf": []}}), json!({"type": "object", "properties": {"type": {"type": "string"}, "allOf": {}}}),
            json!({"type": "string", "default": {"type": 5}, "examples": [{"required": 1}]}), json!({"type": "array", "items": []}),
            json!({"type": "object", "properties": {"b": false}, "allOf": [{"properties": {"b": {"type": "string"}}}]}),
            json!({"type": "string", "x-note": {"type": false}}), json!({"type": "null", "$defs": {"unused": {"$ref": "#/nowhere"}}}), json!({"$ref": "#/$defs/n", "$defs": {"n": {"properties": {"n": {"$ref": "#/$defs/n"}}}}}),
        ] {
            CompiledSchema::compile(&good).unwrap_or_else(|e| panic!("{good}: {e}"));
        }
        // Values that several alternatives match have only the keys of one of them. The README says so.
        let either = json!({"type": "object", "unevaluatedProperties": false, "anyOf": [{"properties": {"a": {}}}, {"properties": {"b": {}}}]});
        let mut fsm = JsonFsm::from_schema(CompiledSchema::compile(&either).unwrap());
        assert!(fsm.advance_bytes(br#"{"a":1"#) && !fsm.can_accept_bytes(br#","b":2}"#) && fsm.can_accept_bytes(b"}"));
    }

    #[test]
    fn many_references_to_a_large_part_are_checked_once() {
        // `%61` is an `a`, so each of these is written differently.
        let name = |i: usize| (0..12).map(|b| if i >> b & 1 == 1 { "%61" } else { "a" }).collect::<String>();
        let large: Vec<Value> = (0..20_000).map(|i| json!({"const": i})).collect();
        let refs: serde_json::Map<String, Value> = (0..4096).map(|i| (i.to_string(), json!({"$ref": format!("#/$defs/{}", name(i))}))).collect();
        let schema = json!({"type": "null", "properties": refs, "$defs": {"aaaaaaaaaaaa": {"anyOf": large}}});
        let start = std::time::Instant::now();
        CompiledSchema::compile(&schema).unwrap();
        assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
    }

    #[test]
    fn limits_that_no_written_number_meets_are_refused() {
        for schema in [
            json!({"type": "number", "minimum": 1e35}),
            json!({"type": "number", "maximum": -1e35}),
            json!({"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1e-29}),
            json!({"type": "number", "exclusiveMinimum": 1.0, "exclusiveMaximum": 1.0f64.next_up()}),
        ] {
            let err = CompiledSchema::compile(&schema).unwrap_err().to_string();
            assert!(err.contains("unsupported JSON Schema limits"), "{schema}: {err}");
        }
        for schema in [json!({"type": "number", "minimum": -1e35}), json!({"type": "number", "maximum": 1e35}), json!({"type": "number", "minimum": 1e29})] {
            CompiledSchema::compile(&schema).unwrap();
        }
    }

    #[test]
    fn combined_limits_keep_their_own_flag() {
        let accepts = |schema: &Value, text: &str| {
            let mut fsm = JsonFsm::from_schema(CompiledSchema::compile(schema).unwrap());
            fsm.advance_bytes(text.as_bytes()) && fsm.is_complete()
        };
        // Above 5, and at least 10.
        let both = json!({"type": "number", "allOf": [{"minimum": 5, "exclusiveMinimum": true}, {"minimum": 10}]});
        assert!(accepts(&both, "10") && !accepts(&both, "9.5"));
        let beside = json!({"type": "number", "minimum": 5, "exclusiveMinimum": true, "allOf": [{"minimum": 10}]});
        assert!(accepts(&beside, "10") && !accepts(&beside, "9.5"));
        let both = json!({"type": "integer", "allOf": [{"maximum": 5, "exclusiveMaximum": true}, {"maximum": 5, "exclusiveMaximum": false}]});
        assert!(accepts(&both, "4") && !accepts(&both, "5"));
        let mixed = json!({"type": "number", "allOf": [{"minimum": 5, "exclusiveMinimum": true}, {"exclusiveMinimum": 7}]});
        assert!(accepts(&mixed, "7.5") && !accepts(&mixed, "7"));
        for bad in [json!({"allOf": [{"minimum": "bad"}, {"minimum": 5}]}), json!({"allOf": [{"minimum": "bad", "exclusiveMinimum": true}, {"maximum": 5}]})] {
            assert!(CompiledSchema::compile(&bad).unwrap_err().to_string().contains("must be"), "{bad}");
        }
    }

    #[test]
    fn enough_depth_is_left_for_the_fewest_properties() {
        // Each object needs one of two optional keys: another object, or 20 arrays in a row.
        let mut deep = json!({"type": "integer"});
        for _ in 0..20 { deep = json!({"type": "array", "minItems": 1, "items": deep}); }
        let open = |levels: usize, extra: Value| {
            let mut node = json!({"type": "object", "properties": {"c": {"$ref": "#/$defs/n"}, "x": deep}, "additionalProperties": false});
            node.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let mut fsm = JsonFsm::from_schema(CompiledSchema::compile(&json!({"$ref": "#/$defs/n", "$defs": {"n": node}})).unwrap());
            fsm.advance_bytes(format!("{}{{", "{\"c\":".repeat(levels)).as_bytes())
        };
        for levels in [200, 235, 236, 254] {
            let same = open(levels, json!({"required": ["x"]}));
            assert_eq!((open(levels, json!({"minProperties": 1})), same), (levels <= 235, levels <= 235), "{levels}");
            assert!(open(levels, json!({})), "an empty object is always possible");
        }
        // Any other key will do as well, if there may be some.
        assert!(open(254, json!({"minProperties": 1, "additionalProperties": true})));
        assert!(!open(254, json!({"minProperties": 1, "additionalProperties": deep})));
    }

    #[test]
    fn a_very_long_object_is_freed_without_recursion() {
        let mut last = None;
        for _ in 0..300_000 { last = Some(Arc::new(ExtraKey { key: Vec::new(), prev: last })); }
        let shared = last.clone();
        let drop_it = |keys| std::thread::Builder::new().stack_size(64 << 10).spawn(move || drop(keys)).unwrap().join().unwrap();
        drop_it(last);
        assert!(shared.as_ref().unwrap().prev.is_some(), "another state still has these keys");
        drop_it(shared);
    }

    #[test]
    fn digit_limit_leaves_a_way_out() {
        let mut fsm = JsonFsm::from_json_schema_value(&json!({"type": "number", "minimum": 0}));
        assert!(fsm.advance_bytes("9".repeat(MAX_BOUNDED_DIGITS as usize).as_bytes()));
        assert!(fsm.is_complete());
        assert!(!fsm.can_accept_bytes(b"9") && !fsm.can_accept_bytes(b"."));
    }

    #[test]
    fn nesting_limit_leaves_a_way_out() {
        let mut fsm = JsonFsm::new(false);
        assert!(fsm.advance_bytes("[".repeat(MAX_JSON_DEPTH as usize).as_bytes()));
        assert!(!fsm.can_accept_bytes(b"["));
        assert!(fsm.can_accept_bytes(b"1"));
        assert!(fsm.advance_bytes("]".repeat(MAX_JSON_DEPTH as usize).as_bytes()));
        assert!(fsm.is_complete());
    }

    #[test]
    fn long_text_is_not_stored() {
        let mut fsm = JsonFsm::from_json_schema_value(&json!({"type": "object"}));
        assert!(fsm.advance_bytes(br#"{"k": ""#));
        assert!(fsm.in_free_text());
        let before = format!("{fsm:?}").len();
        assert!(fsm.advance_bytes("text é ".repeat(10_000).as_bytes()));
        assert_eq!(format!("{fsm:?}").len(), before);
        assert!(is_plain_json_text("é ok".as_bytes()));
        assert!(!is_plain_json_text(b"a\"b") && !is_plain_json_text(b"a\\") && !is_plain_json_text(b"\xE2\x98"));
    }
}
