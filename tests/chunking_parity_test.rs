//! `train.py` must cut long inputs into the same token windows as native inference, and pool
//! window logits the same way, or a fine-tune learns from text the model never sees at serve
//! time. This test pins the native rules in `tests/fixtures/chunking_parity.json`, which
//! `train.py --self-test-chunking` checks too. Run with `LEMMATA_BLESS=1` to rewrite the fixture
//! after an intended change.

use lemmata::model::native::state_windows_capped;
use lemmata::model::{ChunkStrategy, pool_window_logits};
use serde_json::{Value, json};

const FIXTURE: &str = "tests/fixtures/chunking_parity.json";

fn fixture() -> Value {
    let mut windows = Vec::new();
    for (n, room) in [
        (0, 8),
        (5, 8),
        (8, 8),
        (9, 8),
        (10, 4),
        (11, 4),
        (40, 12),
        (100, 30),
        (7, 0),
        (97, 9),
    ] {
        for strategy in [
            ChunkStrategy::TruncatePrefix,
            ChunkStrategy::HeadTail,
            ChunkStrategy::SlidingWindow,
        ] {
            for max_windows in [0usize, 1, 2, 3, 4] {
                if strategy != ChunkStrategy::SlidingWindow && max_windows > 0 {
                    continue;
                }
                let ids: Vec<u32> = (0..n).collect();
                windows.push(json!({
                    "n": n,
                    "room": room,
                    "strategy": strategy.as_str(),
                    "max_windows": max_windows,
                    "expected": state_windows_capped(&ids, room as usize, strategy, max_windows),
                }));
            }
        }
    }
    let logits: Vec<Vec<Vec<f64>>> = vec![
        vec![vec![0.3, -1.2, 2.5]],
        vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        vec![
            vec![4.0, -3.0, 0.5],
            vec![0.1, 0.2, 0.3],
            vec![-2.0, 6.0, 1.0],
        ],
        vec![
            vec![0.0, 0.0, 0.0, 0.0],
            vec![9.0, -9.0, 0.0, 1.0],
            vec![1.5, 1.4, -0.2, 0.0],
            vec![0.3, 2.2, 2.1, -4.0],
        ],
        vec![
            vec![10.0, -10.0],
            vec![-10.0, 10.0],
            vec![0.5, 0.4],
            vec![2.0, 2.0],
            vec![-1.0, 3.5],
        ],
    ];
    let pooling: Vec<Value> = logits
        .iter()
        .map(|w| json!({"window_logits": w, "expected": pool_window_logits(w)}))
        .collect();
    json!({"windows": windows, "pooling": pooling})
}

#[test]
fn chunking_rules_match_the_parity_fixture() {
    let now = serde_json::to_string_pretty(&fixture()).unwrap() + "\n";
    if std::env::var_os("LEMMATA_BLESS").is_some() {
        std::fs::write(FIXTURE, &now).unwrap();
    }
    let committed = std::fs::read_to_string(FIXTURE).expect("run once with LEMMATA_BLESS=1");
    assert!(
        now == committed,
        "native chunking changed; if intended, rerun with LEMMATA_BLESS=1 and update train.py"
    );
}

#[test]
fn capped_windows_keep_the_head_and_the_tail() {
    let ids: Vec<u32> = (0..100).collect();
    let w = state_windows_capped(&ids, 30, ChunkStrategy::SlidingWindow, 3);
    assert_eq!(w.len(), 3);
    assert_eq!(w[0][0], 0);
    assert_eq!(*w[2].last().unwrap(), 99);
    assert!(w.iter().all(|x| x.len() == 30));
    // No cap, or a cap that is not reached: the uncapped windows.
    let free = state_windows_capped(&ids, 30, ChunkStrategy::SlidingWindow, 0);
    assert_eq!(
        free,
        state_windows_capped(&ids, 30, ChunkStrategy::SlidingWindow, 99)
    );
    assert_eq!(free.len(), 5);
}
