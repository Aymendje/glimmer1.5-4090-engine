//! All tokens as a prefix tree, to find the few that a matcher accepts without trying each of 200,000.

/// One byte of one or more tokens. Nodes are stored in the order of a walk that visits children first.
struct Node {
    byte: u8,
    /// Bytes before this one.
    depth: u16,
    /// Where the tokens that end here start in `ids`. They go up to the `tokens` of the next node.
    tokens: u32,
    /// The next node that does not start with the same bytes.
    skip: u32,
}

pub struct TokenTree {
    nodes: Vec<Node>,
    /// Token IDs, sorted by their bytes.
    ids: Vec<u32>,
}

impl TokenTree {
    /// Tokens without bytes are left out.
    pub fn new<'a>(tokens: impl Iterator<Item = (u32, &'a [u8])>) -> Self {
        let mut sorted: Vec<(&[u8], u32)> = tokens.filter(|(_, b)| !b.is_empty()).map(|(id, b)| (b, id)).collect();
        sorted.sort_unstable();
        let mut nodes: Vec<Node> = Vec::new();
        let mut open: Vec<usize> = Vec::new(); // the nodes of the last token
        let mut last: &[u8] = &[];
        for (at, (bytes, _)) in sorted.iter().enumerate() {
            let same = bytes.iter().zip(last).take_while(|(a, b)| a == b).count();
            for closed in open.drain(same..) {
                nodes[closed].skip = nodes.len() as u32;
            }
            for (depth, &byte) in bytes.iter().enumerate().skip(same) {
                open.push(nodes.len());
                nodes.push(Node { byte, depth: depth as u16, tokens: at as u32, skip: 0 });
            }
            last = bytes;
        }
        let end = nodes.len() as u32;
        open.into_iter().for_each(|n| nodes[n].skip = end);
        Self { nodes, ids: sorted.into_iter().map(|(_, id)| id).collect() }
    }

    /// Every token whose bytes `step` accepts one after another, beginning with the state `start`. `None` if
    /// that takes more than `most` steps, which means that there are many.
    pub fn accepted<S: Clone>(&self, start: &S, step: impl Fn(&mut S, u8) -> bool, most: usize) -> Option<Vec<u32>> {
        let mut found = Vec::new();
        let mut states = vec![start.clone()]; // after 0, 1, 2... bytes
        let (mut at, mut steps) = (0, 0);
        while let Some(node) = self.nodes.get(at) {
            if steps == most {
                return None;
            }
            steps += 1;
            states.truncate(usize::from(node.depth) + 1);
            let mut state = states[usize::from(node.depth)].clone();
            if step(&mut state, node.byte) {
                let end = self.nodes.get(at + 1).map_or(self.ids.len(), |next| next.tokens as usize);
                found.extend(&self.ids[node.tokens as usize..end]);
                states.push(state);
                at += 1;
            } else {
                at = node.skip as usize;
            }
        }
        Some(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tree_finds_what_trying_every_token_finds() {
        let mut seed = 5u64;
        let mut rnd = |n: u64| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) % n };
        for round in 0..200 {
            // Few letters, so that tokens share beginnings, contain each other and occur twice.
            let tokens: Vec<Vec<u8>> = (0..rnd(120)).map(|_| (0..rnd(6)).map(|_| b'a' + rnd(4) as u8).collect()).collect();
            let tree = TokenTree::new((0u32..).zip(tokens.iter().map(Vec::as_slice)));
            // Accepts a byte depending on all before it.
            let salt = rnd(1 << 20);
            let step = |s: &mut u64, b: u8| { *s = (*s ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15); *s >> 61 != 0 && *s >> 62 != 3 };
            let want: Vec<u32> = (0u32..).zip(&tokens)
                .filter(|(_, t)| { let mut s = salt; !t.is_empty() && t.iter().all(|&b| step(&mut s, b)) }).map(|(id, _)| id).collect();
            let mut got = tree.accepted(&salt, step, usize::MAX).unwrap();
            got.sort_unstable();
            assert_eq!(got, want, "round {round}");
            let all = tree.accepted(&(), |_, _| true, tree.nodes.len()).unwrap();
            assert_eq!(all.len(), tokens.iter().filter(|t| !t.is_empty()).count());
            assert!(tree.nodes.is_empty() || tree.accepted(&(), |_, _| true, tree.nodes.len() - 1).is_none());
        }
    }
}
