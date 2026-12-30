//! GPU check of the drafting step: runs drafts that are known to be right and compares their scores with those
//! of plain decoding, from the same cache.
//!
//! The kernels round differently, so the scores differ. What must not change them by a single bit is anything
//! a draft may not see: later drafts, other branches, other replies, and leftovers in the cache. And a wrong
//! position or mask, put in on purpose, shows how far off a real mistake would be.

use super::{paged::prefill, user_message, Args};
use anyhow::{ensure, Result};
use glimmer_runtime::{DraftTree, DraftTreeNode, GlimmerEngine, PagedKvPool, SampleParams};
use std::collections::HashMap;
use std::ops::Range;

type Scores = Vec<Vec<f32>>;

/// Limits for each single row of right scores, on the card with the model of 2026-12: right drafts stay within 0.50 and
/// 1.4 %, reading the same text at once within 0.53 and 3.0 %. The worst row of the smallest mistake has 1.10 and 4.7 %.
const MOST: f64 = 0.8;
const WORST: f64 = 0.04;
/// They fit the texts below. On other texts, scores of unlikely tokens were up to 3.4 apart, with hardly any effect.
///
/// `LEAD` is the limit for the lead of a best token that is not the best on the other side, in either row. It comes from
/// two sets of 60 undecided texts (random numbers, coin tosses), with and without graphs alike: in the 985 of 4,320 rows
/// where the best token led the second by less than 1, that lead shifted by 0.16 at most, and the clearest of 11 changes
/// had a lead of 0.03.
const LEAD: f64 = 0.25;

/// Stands for a wrong token in the shape of a draft tree.
const WRONG: usize = usize::MAX;

const MISTAKES: [&str; 5] = [
    "Mistake: drafts one position too far", "Mistake: drafts see a wrong branch", "Mistake: drafts miss the first one",
    "Mistake: plain decoding after a tree whose path was not moved", "Mistake: the same for several replies",
];

fn tree(nodes: &[(u32, Option<usize>)]) -> DraftTree {
    let mut out: Vec<DraftTreeNode> = Vec::new();
    for (j, &(token, parent)) in nodes.iter().enumerate() {
        let (depth, mask) = parent.map_or((0, 0), |p| (out[p].depth + 1, out[p].anc_mask));
        if let Some(p) = parent { out[p].children.push(j); }
        out.push(DraftTreeNode {
            token, parent: parent.map_or(-1, |p| p as i32), depth, anc_mask: mask | 1 << j, children: vec![], score: 1.0,
        });
    }
    let (mut depths, mut masks) = ([0; 16], [0; 16]);
    for (j, n) in out.iter().enumerate() { (depths[j], masks[j]) = (n.depth as i32, n.anc_mask); }
    DraftTree { nodes: out, depths, masks }
}

fn chain(tokens: &[u32]) -> DraftTree {
    tree(&tokens.iter().enumerate().map(|(j, &t)| (t, j.checked_sub(1))).collect::<Vec<_>>())
}

/// The right path in rows 0, 1, 3, 5 ... 15, and next to it a wrong branch of its own in the rows between.
fn branches(right: &[u32], wrong: u32) -> (DraftTree, Vec<usize>) {
    let (mut nodes, mut path) = (vec![(right[0], None)], vec![0]);
    for j in 1..8 {
        let before = path[j - 1];
        path.push(nodes.len());
        nodes.push((right[j], Some(before)));
        nodes.push((wrong + 13 * j as u32, Some(if j == 1 { 0 } else { nodes.len() - 2 })));
    }
    path.push(nodes.len());
    nodes.push((right[8], Some(path[7])));
    (tree(&nodes), path)
}

/// The best token changed: `was` led `now` by `before`, and trails it by `after`.
#[derive(Default, Clone, Copy)]
struct Turn { row: usize, was: usize, now: usize, before: f64, after: f64 }

impl Turn {
    fn lead(&self) -> f64 {
        self.before.max(self.after)
    }
}

/// How far rows of scores are apart: `mean` over the best scores and `moved` are sums over the rows, `most`, `worst`
/// and `turn` belong to the worst single row, which an average would hide.
#[derive(Default, Clone, Copy)]
struct Gap { rows: f64, mean: f64, most: f64, moved: f64, worst: f64, turns: usize, turn: Turn }

impl Gap {
    /// Compares the 8 best scores of either row, so a token that only one of them ranks high counts too.
    /// Rows that can't be compared are infinitely far apart.
    fn of(a: &[f32], b: &[f32]) -> Self {
        if a.is_empty() || a.len() != b.len() || a.iter().chain(b).any(|v| !v.is_finite()) {
            let far = f64::INFINITY;
            return Gap { rows: 1.0, mean: far, most: far, moved: far, worst: far, ..Default::default() };
        }
        let top = |r: &[f32]| {
            let mut ids: Vec<usize> = (0..r.len()).collect();
            if ids.len() > 8 {
                ids.select_nth_unstable_by(8, |&x, &y| by_rank(r, x, y));
                ids.truncate(8);
            }
            ids
        };
        let mut ids = [top(a), top(b)].concat();
        ids.sort_unstable();
        ids.dedup();
        let gaps: Vec<f64> = ids.iter().map(|&i| (f64::from(a[i]) - f64::from(b[i])).abs()).collect();
        let shares = |r: &[f32]| {
            let top = r.iter().copied().fold(f32::MIN, f32::max);
            let w: Vec<f64> = r.iter().map(|&v| (f64::from(v) - f64::from(top)).exp()).collect();
            let sum: f64 = w.iter().sum();
            w.into_iter().map(move |x| x / sum).collect::<Vec<_>>()
        };
        // Total variation: how often a draw at temperature 1 would come out differently.
        let moved = shares(a).iter().zip(shares(b)).map(|(p, q)| (p - q).abs()).sum::<f64>() / 2.0;
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let (was, now) = (best(a) as usize, best(b) as usize);
        let lead = |r: &[f32], x: usize, y: usize| f64::from(r[x]) - f64::from(r[y]);
        let turn = Turn { row: 0, was, now, before: lead(a, was, now), after: lead(b, now, was) };
        Gap {
            rows: 1.0, mean, most: gaps.iter().copied().fold(0.0, f64::max), moved, worst: moved,
            turns: usize::from(was != now), turn,
        }
    }

    fn add(&mut self, o: Gap) {
        if o.turns > 0 && (self.turns == 0 || o.turn.lead() > self.turn.lead()) {
            self.turn = Turn { row: self.rows as usize + o.turn.row, ..o.turn };
        }
        self.turns += o.turns;
        self.rows += o.rows;
        self.mean += o.mean;
        self.most = self.most.max(o.most);
        self.moved += o.moved;
        self.worst = self.worst.max(o.worst);
    }

    fn average(&self) -> f64 {
        self.mean / self.rows
    }

    fn is_finite(&self) -> bool {
        self.rows > 0.0 && [self.mean, self.most, self.moved, self.worst].iter().all(|v| v.is_finite())
    }

    /// Whether every single row is as close as rounding leaves it.
    fn all_close(&self) -> bool {
        self.is_finite() && self.most < MOST && self.worst < WORST && (self.turns == 0 || self.turn.lead() < LEAD)
    }

    fn show(&self) -> String {
        format!("{:.4} avg {:.3} max {:.2}% ({:.2}%)", self.average(), self.most, 100.0 * self.moved / self.rows, 100.0 * self.worst)
    }

    /// Like `show`, and with the clearest change of the best token.
    fn explain(&self) -> String {
        if self.turns == 0 { return self.show(); }
        let t = &self.turn;
        format!("{}, another best token in {} of {} rows. The clearest is row {}: {} led {} by {:.3} and now trails by {:.3}",
            self.show(), self.turns, self.rows, t.row, t.was, t.now, t.before, t.after)
    }
}

fn same(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
}

fn prompt(e: &GlimmerEngine, text: &str, len: usize) -> Result<Vec<u32>> {
    let chat = e.tokenizer.encode_glimmer_chat_prompt(&[user_message(text)], None, Some("low"), None, false)?.0;
    let filler = e.tokenizer.encode_plain("The harbour master wrote down every ship, its cargo and the weather. fn step(x: u8) -> u8 { x ^ 3 }\n")?;
    let mut out: Vec<u32> = filler.iter().copied().cycle().take(len.saturating_sub(chat.len())).collect();
    out.extend(chat);
    Ok(out)
}

/// Feed `tokens` one at a time, or the best token each time if there are none. Returns what was fed and the scores.
fn plain(e: &mut GlimmerEngine, slot: usize, table: &[i32], start: usize, first: u32, tokens: Option<&[u32]>, n: usize)
    -> Result<(Vec<u32>, Scores)> {
    let (greedy, empty) = (SampleParams { temperature: 0.0, ..Default::default() }, HashMap::new());
    let (mut fed, mut scores, mut next) = (Vec::new(), Vec::new(), first);
    for j in 0..n {
        let token = tokens.map_or(next, |t| t[j]);
        next = e.decode_batched_paged(&[slot as i32], &[(start + j) as i32], &[table], &[token], &[greedy], &mut [1],
            &[&empty], &[None], &[None], false, None)?[0].0;
        fed.push(token);
        scores.extend(e.row_scores(0, 1)?);
    }
    Ok((fed, scores))
}

/// Go on without drafts after some were accepted, and compare with plain decoding from the start.
fn go_on_plain(e: &mut GlimmerEngine, slot: usize, table: &[i32], prompt: usize, fed: &[u32], truth: &Scores, next: Range<usize>)
    -> Result<Gap> {
    let scores = plain(e, slot, table, prompt + next.start, 0, Some(&fed[next.clone()]), next.len())?.1;
    ensure!(scores.len() == next.len() && truth.len() >= next.end, "not every token has its scores");
    let mut gap = Gap::default();
    scores.iter().zip(&truth[next]).for_each(|(got, want)| gap.add(Gap::of(want, got)));
    Ok(gap)
}

/// The cache has to be as good after moving an accepted path together as after drafts that were in place
/// already, and much better than if nothing had been moved.
fn check_moved(what: &str, moved: &Gap, straight: &Gap, unmoved: &Gap) -> Result<()> {
    let [m, s, u] = [moved, straight, unmoved].map(Gap::average);
    ensure!([moved, straight, unmoved].iter().all(|g| g.is_finite() && g.rows == moved.rows),
        "scores are missing or not finite: {what}");
    ensure!(
        m < 0.1 + 3.0 * s && 4.0 * m < u,
        "the cache is wrong after accepting drafts ({what}): {m:.4} away from plain decoding, against {s:.4} after a \
         chain and {u:.4} if the accepted path is not moved"
    );
    // An average can hide one bad row. The chain has to keep to the same limits, as it is what the path is measured by.
    for (path, g) in [("a moved path", moved), ("a chain", straight)] {
        ensure!(g.all_close(), "one row is wrong after {path} ({what}): {}", g.explain());
    }
    Ok(())
}

/// The engine's order: the best score first, and the lower token first among equal scores. -0 and +0 are equal there,
/// and adding +0 makes them the same number.
fn by_rank(row: &[f32], x: usize, y: usize) -> std::cmp::Ordering {
    (row[y] + 0.0).total_cmp(&(row[x] + 0.0)).then(x.cmp(&y))
}

fn best(row: &[f32]) -> u32 {
    (0..row.len()).min_by(|&x, &y| by_rank(row, x, y)).unwrap() as u32
}

pub(super) fn run(e: &mut GlimmerEngine, args: &Args) -> Result<()> {
    ensure!(e.dflash.is_some(), "this check needs the drafter");
    e.opts.use_cuda_graphs = !args.no_cuda_graph;
    let texts = [
        "Write a Rust function to merge two sorted arrays. Include unit tests.",
        "Explain in three paragraphs why the sky is blue and sunsets are red.",
        "List ten French cities with their population as a JSON array.",
        "Translate into German: the library closes at nine, but the reading room stays open.",
        // Only used to have eight replies at once.
        "Name three uses of copper.",
        "Write a limerick about a tired robot.",
        "What is the difference between weather and climate?",
        "Give me a packing list for a weekend at the sea.",
    ];
    let mut wrong_bits: Vec<String> = Vec::new();
    let mut exact = 0;
    let mut check = |ok: bool, what: String| { exact += 1; if !ok { wrong_bits.push(what); } };
    let mut by_depth = [[Gap::default(); 5]; 16]; // chain, tree, reading, chain against reading, several replies
    let mut kinds: Vec<(&str, Gap)> = Vec::new();
    let mut note = |name: &'static str, gap: Gap| match kinds.iter_mut().find(|k| k.0 == name) {
        Some(k) => k.1.add(gap),
        None => kinds.push((name, gap)),
    };
    // Short, longer than the sliding window, and past the point where plain decoding changes its kernel.
    for len in [0, 2050, 40_000] {
        // Eight times 40,000 tokens would take too long.
        let replies = if len < 10_000 { 8 } else { 4 };
        let mut pool = PagedKvPool::new(e.kv.max_ctx, replies);
        let (mut tables, mut prompts, mut fed, mut truth) = (vec![], vec![], vec![], vec![]);
        for (slot, text) in texts.iter().take(replies).enumerate() {
            let p = prompt(e, text, len)?;
            let mut table = Vec::new();
            pool.ensure_pages(&mut table, p.len() + 16)?;
            prefill(e, slot, &table, &p, 0, true, false)?;
            let first = best(e.last_scores()?);
            let (tokens, scores) = plain(e, slot, &table, p.len(), first, None, 16)?;
            tables.push(table);
            prompts.push(p);
            fed.push(tokens);
            truth.push(scores);
        }
        for s in 0..4 {
            let (table, pos, right, a) = (&tables[s], prompts[s].len(), &fed[s], &truth[s]);
            let what = |w: &str| format!("{w}, prompt {s}, {pos} tokens");
            let score = |e: &mut GlimmerEngine, t: &DraftTree| -> Result<Scores> {
                Ok(e.score_drafts(&[s], &[table], &[pos], std::slice::from_ref(t))?.0.remove(0))
            };
            let junk = |k: u32| chain(&(0..16).map(|j| 1000 + 777 * k + 31 * j).collect::<Vec<_>>());

            // Leftovers in the cache.
            score(e, &junk(1))?;
            let b = score(e, &chain(right))?;
            score(e, &junk(2))?;
            check(same(&b, &score(e, &chain(right))?), what("leftovers"));
            // Later drafts.
            for keep in [1, 8, 13] {
                let mut other = right.clone();
                other[keep..].iter_mut().enumerate().for_each(|(j, t)| *t = 5000 + 97 * j as u32);
                check(same(&b[..keep], &score(e, &chain(&other))?[..keep]), what("later drafts"));
            }
            // Other branches.
            let (t, path) = branches(right, 3000);
            let on_path = |rows: Scores| path.iter().map(|&r| rows[r].clone()).collect::<Scores>();
            let c = on_path(score(e, &t)?);
            let other = on_path(score(e, &branches(right, 90_000).0)?);
            check(same(&c, &other), what("other branches"));

            // Mistakes on purpose. The tree with its masks and depths as they are came just before.
            let mut late = branches(right, 3000).0;
            late.depths[1..].iter_mut().for_each(|d| *d += 1);
            let mut sees = branches(right, 3000).0;
            path[1..].iter().for_each(|&r| sees.masks[r] |= 1 << (r + 1).min(15) | 1 << 2);
            let mut blind = branches(right, 3000).0;
            path[2..].iter().for_each(|&r| blind.masks[r] &= !(1 << path[1]));
            for (name, t) in [(MISTAKES[0], late), (MISTAKES[1], sees), (MISTAKES[2], blind)] {
                for (j, row) in on_path(score(e, &t)?).iter().enumerate().skip(2) { note(name, Gap::of(&a[j], row)); }
            }

            // Moving the accepted path together, then going on without drafts.
            score(e, &junk(3))?;
            score(e, &t)?;
            e.keep_drafts(s, 0, pos, &path)?;
            let next = 9..12;
            let go_on = |e: &mut GlimmerEngine| -> Result<Gap> { go_on_plain(e, s, table, pos, right, a, next.clone()) };
            let moved = go_on(e)?;
            score(e, &junk(3))?;
            score(e, &chain(right))?;
            let straight = go_on(e)?;
            score(e, &junk(3))?;
            score(e, &t)?;
            let unmoved = go_on(e)?;
            check_moved(&what("one reply"), &moved, &straight, &unmoved)?;
            note("Plain decoding after a tree whose path was moved together", moved);
            note("Plain decoding after a chain", straight);
            note(MISTAKES[3], unmoved);

            for j in 0..16 {
                by_depth[j][0].add(Gap::of(&a[j], &b[j]));
                if j < c.len() { by_depth[j][1].add(Gap::of(&a[j], &c[j])); }
            }
            if len > 10_000 { continue; }
            // The same text, read at once. This writes the whole slot again, so it comes last.
            for j in [0, 1, 3, 7, 15] {
                let text = [&prompts[s][..], &right[..=j]].concat();
                prefill(e, s, table, &text, 0, true, false)?;
                let r = e.last_scores()?.to_vec();
                by_depth[j][2].add(Gap::of(&a[j], &r));
                by_depth[j][3].add(Gap::of(&r, &b[j]));
            }
            prefill(e, s, table, &prompts[s], 0, true, false)?;
        }
        // Several replies in one pass: three with a chain of four and a wrong draft, five with a wrong draft
        // before the right one, and six to eight with one draft each.
        let three = [(0, None), (1, Some(0)), (WRONG, Some(0)), (2, Some(1)), (3, Some(3))];
        let five = [(0, None), (WRONG, Some(0)), (1, Some(0))];
        let eight = [(0, None), (1, Some(0))];
        let mut groups: Vec<(Vec<usize>, &[(usize, Option<usize>)], Vec<usize>)> =
            vec![(vec![0, 1, 2], &three, vec![0, 1, 3, 4]), (vec![3, 2, 0], &three, vec![0, 1, 3, 4])];
        if replies == 8 {
            groups.push((vec![4, 1, 3, 0, 2], &five[..], vec![0, 2]));
            groups.extend((6..=8).map(|n| ((0..n).rev().collect(), &eight[..], vec![0, 1])));
        }
        for (order, shape, rows) in groups {
            let (n, kept) = (order.len(), rows.len());
            let trees = |wrong: u32, others: bool| -> Vec<DraftTree> {
                order.iter().enumerate().map(|(k, &s)| {
                    let token = |i: usize| match i {
                        WRONG => wrong,
                        i if others && k > 0 => 7000 + 100 * i as u32 + 7 * k as u32,
                        i => fed[s][i],
                    };
                    tree(&shape.iter().map(|&(i, parent)| (token(i), parent)).collect::<Vec<_>>())
                }).collect()
            };
            let positions: Vec<usize> = order.iter().map(|&s| prompts[s].len()).collect();
            let bts: Vec<&[i32]> = order.iter().map(|&s| tables[s].as_slice()).collect();
            let one = e.score_drafts(&order, &bts, &positions, &trees(3000, false))?.0;
            let two = e.score_drafts(&order, &bts, &positions, &trees(90_000, true))?.0;
            let pick = |x: &Scores| rows.iter().map(|&r| x[r].clone()).collect::<Scores>();
            check(same(&pick(&one[0]), &pick(&two[0])), format!("other replies, {order:?}, {len}"));
            for (k, &s) in order.iter().enumerate() {
                for (j, &r) in rows.iter().enumerate() { by_depth[j][4].add(Gap::of(&truth[s][j], &one[k][r])); }
            }
            // Accept the path of each reply, and go on without drafts. The later replies start further down.
            // With eight replies there is nothing to move, so that group ends here.
            if rows.iter().enumerate().all(|(j, &r)| j == r) { continue; }
            let junk = vec![chain(&[7000, 7100, 7200, 7300, 7400][..shape.len()]); n];
            let chains: Vec<DraftTree> = order.iter().map(|&s| chain(&fed[s][..kept])).collect();
            let mut after = Vec::new();
            for (drafts, move_path) in [(trees(3000, false), true), (chains, false), (trees(3000, false), false)] {
                e.score_drafts(&order, &bts, &positions, &junk)?;
                let table_at = e.score_drafts(&order, &bts, &positions, &drafts)?.1;
                if move_path {
                    for k in 0..n { e.keep_drafts(order[k], table_at[k], positions[k], &rows)?; }
                }
                let next = kept..kept + 3;
                let gaps = order.iter().map(|&s| go_on_plain(e, s, &tables[s], prompts[s].len(), &fed[s], &truth[s], next.clone()));
                after.push(gaps.collect::<Result<Vec<_>>>()?);
            }
            for k in 0..n {
                let [moved, straight, unmoved] = [after[0][k], after[1][k], after[2][k]];
                check_moved(&format!("reply {k} of {order:?}, {} tokens", positions[k]), &moved, &straight, &unmoved)?;
                note("The same for several replies: path moved together", moved);
                note("The same for several replies: after a chain", straight);
                note(MISTAKES[4], unmoved);
            }
        }
    }

    println!("Average and largest difference of the 8 best scores of either side, and how often a draw would come out \
        differently (in the worst row)");
    println!("  draft | chain to plain | tree to plain | reading to plain | chain to reading | several replies to plain");
    for (j, g) in by_depth.iter().enumerate() {
        let cell = |g: &Gap| if g.rows > 0.0 { g.show() } else { "-".into() };
        println!("  {j:>2} | {}", g.iter().map(cell).collect::<Vec<_>>().join(" | "));
    }
    for (name, g) in &kinds { println!("  {name}: {}", g.explain()); }
    let column = |c: usize| by_depth.iter().fold(Gap::default(), |mut sum, g| { sum.add(g[c]); sum });
    println!("  Reading at once: {}", column(2).explain());
    println!("  {} exact comparisons, {} with a difference", exact, wrong_bits.len());
    wrong_bits.iter().for_each(|w| println!("    {w}"));
    ensure!(wrong_bits.is_empty(), "something a draft must not see changes its scores");
    let all = || by_depth.iter().flatten().filter(|g| g.rows > 0.0).chain(kinds.iter().map(|k| &k.1));
    ensure!(all().all(Gap::is_finite), "some scores are missing or not finite");
    // The smallest of the mistakes is about four times as far off as the right drafts.
    let mut right = column(0);
    [1, 4].into_iter().for_each(|c| right.add(column(c)));
    let mistake = kinds.iter().filter(|k| MISTAKES.contains(&k.0)).map(|k| k.1.average()).fold(f64::MAX, f64::min);
    println!("  All right drafts: {}", right.explain());
    ensure!(right.all_close(), "one row of right drafts is too far from plain decoding: {}", right.explain());
    ensure!(2.0 * right.average() < mistake, "right drafts are as far from plain decoding as a mistake would be");
    println!("PASS drafts");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_that_was_not_moved_does_not_pass() {
        let gap = |mean: f64| Gap { rows: 3.0, mean: 3.0 * mean, most: mean, ..Default::default() };
        let check = |m, s, u| check_moved("test", &gap(m), &gap(s), &gap(u)).is_ok();
        assert!(check(0.0257, 0.0273, 4.775));
        assert!(!check(4.775, 0.0273, 4.775), "nothing was moved at all");
        assert!(!check(0.9, 0.0273, 4.775), "moved to the wrong place");
        assert!(!check(0.03, 0.03, 0.03), "the control shows no difference, so the check proves nothing");
        assert!(!check(f64::NAN, 0.03, 4.0) && check_moved("test", &Gap::default(), &gap(0.03), &gap(4.0)).is_err());
        let row = |v: f32| vec![v; 3];
        assert!(same(&[row(1.0)], &[row(1.0)]) && !same(&[row(1.0)], &[row(1.0), row(1.0)]) && !same(&[row(0.0)], &[row(-0.0)]));
    }

    #[test]
    fn one_bad_row_does_not_pass() {
        let plain: Vec<f32> = (0..20).map(|i| -(i as f32)).collect();
        let with = |i: usize, v: f32| { let mut row = plain.clone(); row[i] = v; row };
        let rows = |rows: &[&[f32]]| rows.iter().fold(Gap::default(), |mut g, row| { g.add(Gap::of(&plain, row)); g });
        let (fine, tied) = (&with(0, 0.05)[..], &with(19, 0.0)[..]);
        let unmoved = rows(&[&[9.0; 20][..]; 3]);
        let check = |bad: &[f32]| check_moved("test", &rows(&[fine, bad, fine]), &rows(&[fine; 3]), &unmoved).is_ok();
        assert!(check(fine) && check(&plain));
        // Two tokens that are almost tied may change places.
        assert!(Gap::of(&[1.0, 0.98, -9.0], &[0.98, 1.0, -9.0]).all_close());
        // Far down in the plain row: a new best token, one that ties with the best, and scores that are none.
        for v in [30.0, 0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] { assert!(!check(&with(19, v)), "{v}"); }
        assert_eq!(Gap::of(&plain, tied).most, 19.0);
        // Each limit alone: an unlikely token far off changes hardly any draw, and the best one a little off many.
        let (score, share) = (&with(7, -8.5)[..], &with(0, 0.3)[..]);
        let [g, h] = [score, share].map(|row| Gap::of(&plain, row));
        assert!(g.worst < WORST && h.most < MOST && !check(score) && !check(share));
        // The best token lost its lead, and a row that is too short, too long or empty.
        assert!(!check(&with(0, -1.0)));
        for bad in [&plain[..19], &[&plain[..], &[-20.0]].concat(), &[]] { assert!(!check(bad), "{} scores", bad.len()); }
        assert!(!Gap::of(&[], &[]).is_finite());
        // One bad row among many still counts, also where its average would not show it.
        for bad in [score, share] {
            let mut many = rows(&vec![&plain[..]; 1000]);
            assert!(many.all_close());
            many.add(Gap::of(&plain, bad));
            assert!(many.average() < 0.01 && !many.all_close());
        }
        // The chain is held to the same limits, and all three need the same number of rows.
        assert!(check_moved("test", &rows(&[fine; 3]), &rows(&[fine, tied, fine]), &unmoved).is_err());
        assert!(check_moved("test", &rows(&[fine; 2]), &rows(&[fine; 3]), &unmoved).is_err());
        // Rows of different width are not the same, whichever is wider.
        assert!(!same(&[plain.clone()], &[plain[..19].to_vec()]) && !same(&[plain[..19].to_vec()], &[plain.clone()]));
    }

    #[test]
    fn a_clear_favourite_must_not_lose() {
        // Two leading tokens among many others, so that hardly any probability moves when they change places.
        let row = |a: f32, b: f32| { let mut r = vec![-1.5; 128]; (r[0], r[1]) = (a, b); r };
        let of = |(a, b), (c, d)| Gap::of(&row(a, b), &row(c, d));
        let near = of((0.0, -0.02), (-0.02, 0.0));
        assert!(near.all_close() && near.turns == 1);
        assert!(of((0.0, -0.5), (0.0, -0.4)).turns == 0);
        // Either lead alone is enough, the one it had and the one it lost by.
        for (before, after) in [(0.75, 0.75), (0.5, 0.01), (0.01, 0.5), (1.25, 0.25)] {
            let g = of((0.0, -before), (-(before + after) / 2.0, (after - before) / 2.0));
            assert!(g.most < MOST && g.worst < WORST && !g.all_close(), "{}", g.explain());
            assert!((g.turn.before - f64::from(before)).abs() < 1e-6 && (g.turn.after - f64::from(after)).abs() < 1e-6);
        }
        // The clearest change is kept with its place among all rows, in whatever order they are added.
        let (same, clear) = (of((0.0, -1.0), (0.0, -1.0)), of((0.0, -0.5), (-0.5, 0.0)));
        let mut first = Gap::default();
        [same, near].into_iter().for_each(|g| first.add(g));
        let mut all = first;
        [clear, near].into_iter().for_each(|g| all.add(g));
        assert_eq!((all.turns, all.turn.row, all.turn.was, all.turn.now), (3, 2, 0, 1));
        let mut later = first;
        later.add(all);
        assert_eq!((later.turns, later.turn.row), (4, 4));
        assert!(first.all_close() && !all.all_close() && !later.all_close());
        // Of equal scores the lower token counts as the best, as in the engine.
        assert_eq!(of((0.0, -0.1), (0.0, 0.0)).turns, 0);
        assert_eq!(of((0.0, 0.0), (0.0, 0.1)).turns, 1);
    }

    /// Scores for the whole vocabulary: two of their own, and -1.5 for all others.
    fn wide(a: f32, b: f32) -> Vec<f32> {
        let mut row = vec![-1.5; 202_048];
        (row[0], row[1]) = (a, b);
        row
    }

    #[test]
    fn the_limit_for_a_lead_is_exact() {
        let limit: f32 = 0.25;
        for (lead, passes) in [(limit.next_down(), true), (limit, false), (limit.next_up(), false)] {
            let (leads, trails) = (wide(0.0, -lead), wide(-0.02, 0.0));
            assert_eq!(Gap::of(&leads, &trails).all_close(), passes, "it led by {lead}");
            assert_eq!(Gap::of(&trails, &leads).all_close(), passes, "it trails by {lead}");
        }
    }

    #[test]
    fn equal_scores_rank_as_in_the_engine() {
        // Token 0 wins a tie of zeros, whatever their signs. Then it loses by 0.5, or the other way round.
        let behind = wide(-0.5, 0.0);
        for (x, y) in [(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0)] {
            let tie = wide(x, y);
            assert_eq!((best(&tie), best(&behind)), (0, 1));
            for g in [Gap::of(&tie, &behind), Gap::of(&behind, &tie)] {
                assert!(g.turns == 1 && g.turn.lead() == 0.5 && g.most < MOST && g.worst < WORST && !g.all_close(), "{x} {y}");
            }
        }
        // Many tokens share the eighth place. The lowest of them count, and no others, whatever the signs of zeros.
        let mut zeros = vec![0.0; 202_048];
        zeros[0] = 30.0;
        zeros[1..8].fill(-0.0);
        for row in [wide(1.0, -1.5), zeros] {
            for (token, counts) in [(1, true), (7, true), (8, false), (200_000, false)] {
                let mut other = row.clone();
                other[token] -= 2.0;
                for g in [Gap::of(&row, &other), Gap::of(&other, &row)] {
                    assert_eq!((g.most, g.all_close()), if counts { (2.0, false) } else { (0.0, true) }, "token {token}");
                }
            }
        }
    }

    #[test]
    fn a_wrong_branch_grows_next_to_the_right_path() {
        let right: Vec<u32> = (100..109).collect();
        let (t, path) = branches(&right, 3000);
        assert_eq!((t.nodes.len(), &path[..]), (16, &[0, 1, 3, 5, 7, 9, 11, 13, 15][..]));
        for (j, &r) in path.iter().enumerate() {
            let own = path[..=j].iter().fold(0, |m, &p| m | 1 << p);
            assert_eq!((t.nodes[r].token, t.depths[r], t.masks[r]), (right[j], j as i32, own));
        }
        // The other rows are one branch, from the same start.
        assert_eq!(t.masks[14], 0b101_0101_0101_0101);
        assert_eq!(t.nodes[0].children, [1, 2]);
    }
}
