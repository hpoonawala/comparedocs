use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::io::Read;
use std::path::Path;

/// Configuration
const SHINGLE_K: usize = 5;
const MIN_SHARED_SHINGLES_FOR_CANDIDATE: usize = 3; // filter threshold
const MIN_SHINGLE_RUNS: usize = 2; // min consecutive shingles to consider a match (shingles count)

/// Tokenize and normalize (simple)
fn tokenize(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|tok| {
            tok.chars()
               .filter(|c| c.is_alphabetic())
               .collect::<String>()
               .to_lowercase()
        })
        .filter(|s| !s.is_empty())
        .collect()
}

/// Hash a string -> u64 (use DefaultHasher; swap for faster crate in prod)
fn hash_str64(s: &str) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// Compute word hashes (per-word) - useful to combine into rolling shingle hash
fn word_hashes(words: &[String]) -> Vec<u64> {
    words.iter().map(|w| hash_str64(w)).collect()
}

/// Compute shingle hashes using polynomial rolling over word hashes (wrap-u64)
fn shingle_hashes(word_hashes: &[u64], k: usize) -> Vec<u64> {
    let n = word_hashes.len();
    if n < k { return Vec::new(); }
    // base can be a large odd constant; using multiplication and XOR to mix - purely 64-bit overflow arithmetic
    const BASE: u64 = 0x9ddfea08eb382d69_u64; // arbitrary
    let mut out = Vec::with_capacity(n - k + 1);
    // compute initial combined hash
    let mut h: u64 = 14695981039346656037_u64; // FNV offset basis as seed
    for i in 0..k {
        // mix: multiply by base and xor the word hash
        h = h.wrapping_mul(BASE) ^ word_hashes[i].wrapping_add(0x9e3779b97f4a7c15);
    }
    out.push(h);
    // Rolling: naive remove/add is non-trivial without precomputed powers; but we can recompute incrementally cheaply
    // For simplicity and speed, we recompute window hash by combining word hashes (still cheap because k small).
    for i in 1..=(n - k) {
        let mut hh: u64 = 14695981039346656037_u64;
        for j in i..(i + k) {
            hh = hh.wrapping_mul(BASE) ^ word_hashes[j].wrapping_add(0x9e3779b97f4a7c15);
        }
        out.push(hh);
    }
    out
}

/// Inverted index: shingle_hash -> Vec<(doc_id, shingle_pos)>
type ShingleIndex = HashMap<u64, Vec<(usize, usize)>>;

/// Build inverted index for all documents
fn build_shingle_index(all_shingle_hashes: &[Vec<u64>]) -> ShingleIndex {
    let mut index: ShingleIndex = HashMap::new();
    for (doc_id, svec) in all_shingle_hashes.iter().enumerate() {
        for (pos, &sh) in svec.iter().enumerate() {
            index.entry(sh).or_default().push((doc_id, pos));
        }
    }
    index
}

/// Generate candidate doc pairs by counting shared shingles
fn generate_candidates(index: &ShingleIndex, n_docs: usize, min_shared: usize) -> Vec<(usize, usize, usize)> {
    // We'll accumulate pairs in a map keyed by (min_doc,max_doc)
    let mut pair_counts: HashMap<(usize, usize), usize> = HashMap::new();

    for (_sh, occurrences) in index.iter() {
        // For each shingle, list of docs containing it; increment pair counts
        // To avoid O(m^2) per shingle across many occurrences in same doc, first deduplicate docs
        let mut docs_seen: Vec<usize> = Vec::new();
        for (doc, _pos) in occurrences.iter() {
            if docs_seen.last().copied() == Some(*doc) {
                // if occurrences are roughly sorted by doc, this avoids duplicates - but we can't rely on order
            }
            docs_seen.push(*doc);
        }
        // dedup
        docs_seen.sort_unstable();
        docs_seen.dedup();
        let m = docs_seen.len();
        if m < 2 { continue; }
        for i in 0..m {
            for j in (i+1)..m {
                let a = docs_seen[i];
                let b = docs_seen[j];
                let key = if a < b {(a,b)} else {(b,a)};
                *pair_counts.entry(key).or_insert(0) += 1;
            }
        }
    }

    let mut candidates = Vec::new();
    for ((a,b), &count) in pair_counts.iter() {
        if count >= min_shared {
            candidates.push((*a,*b,count));
        }
    }
    candidates
}

/// Verify a candidate pair by finding contiguous runs of matching shingles.
/// We use the index again to find positions for shared shingles between the two docs,
/// then group by shingle positions to find runs of consecutive shingle positions.
fn verify_pair(
    doc_a: usize,
    doc_b: usize,
    shingle_hashes_a: &[u64],
    shingle_hashes_b: &[u64],
    index: &ShingleIndex,
    min_run_shingles: usize,
) -> Vec<((usize, usize), (usize, usize))> {
    // We'll collect all matching (pos_a, pos_b) pairs
    let mut matches: Vec<(usize, usize)> = Vec::new();
    // For each shingle in doc_a, check occurrences in index, push matching doc_b positions
    for (pos_a, &sh) in shingle_hashes_a.iter().enumerate() {
        if let Some(occ) = index.get(&sh) {
            for &(doc_id, pos) in occ.iter() {
                if doc_id == doc_b {
                    matches.push((pos_a, pos));
                }
            }
        }
    }
    if matches.is_empty() { return Vec::new(); }
    // Sort matches by pos_a then pos_b
    matches.sort_unstable();

    // Find runs where pos_a and pos_b increment together (i.e., consecutive shingles)
    let mut runs = Vec::new();
    let mut i = 0;
    while i < matches.len() {
        let (mut a0, mut b0) = matches[i];
        let mut a_last = a0;
        let mut b_last = b0;
        let mut run_len = 1;
        i += 1;
        while i < matches.len() {
            let (aa, bb) = matches[i];
            if aa == a_last + 1 && bb == b_last + 1 {
                run_len += 1;
                a_last = aa;
                b_last = bb;
                i += 1;
                continue;
            } else {
                break;
            }
        }
        if run_len >= min_run_shingles {
            // convert shingle-run to word-span: each shingle covers k words; a run of r shingles covers r + (k-1) words
            let words_start_a = a0;
            let words_end_a = a_last + SHINGLE_K; // exclusive
            let words_start_b = b0;
            let words_end_b = b_last + SHINGLE_K; // exclusive
            runs.push(((words_start_a, words_end_a), (words_start_b, words_end_b)));
        }
    }

    runs
}

/// Example end-to-end usage
fn detect_matches_for_documents(texts: &[String]) {
    let n = texts.len();
    // 1. tokenize
    let docs_words: Vec<Vec<String>> = texts.iter().map(|t| tokenize(t)).collect();
    let docs_word_hashes: Vec<Vec<u64>> = docs_words.iter().map(|w| word_hashes(w)).collect();
    // 2. shingle hashes
    let docs_shingles: Vec<Vec<u64>> = docs_word_hashes.iter().map(|wh| shingle_hashes(wh, SHINGLE_K)).collect();
    // 3. build index
    let index = build_shingle_index(&docs_shingles);
    // 4. candidate generation
    let candidates = generate_candidates(&index, n, MIN_SHARED_SHINGLES_FOR_CANDIDATE);
    //println!("Candidates (docA, docB, shared_shingles): {:?}", candidates);
    // 5. verify each candidate
    for (a, b, shared) in candidates {
        let runs = verify_pair(a, b, &docs_shingles[a], &docs_shingles[b], &index, MIN_SHINGLE_RUNS);
        if !runs.is_empty() {
            //println!("Match between {} and {}: shared_shingles={}, runs={:?}", a, b, shared, runs);
            if shared>100{
            println!("Match between {} and {}: shared_shingles={}", a, b, shared);
         print_matching_shingles(
             &docs_words[a],
             &docs_words[b],
             &runs,
             SHINGLE_K,
         );
            }
            // You can map run word indices back to docs_words to create highlighted HTML or report stats
        }
    }
}

// -- Example main
// fn main() {
//     let docs = vec![
//         "This is a test document. It has some text that will be matched.".to_string(),
//         "A test document contains some text that will be matched in other documents.".to_string(),
//         "A test document contains some text that will be matched in other documents.".to_string(),
//         "Completely unrelated text that shares nothing.".to_string(),
//     ];
//     detect_matches_for_documents(&docs);
// }
//
fn print_matching_shingles(
    doc_a_words: &[String],
    doc_b_words: &[String],
    runs: &[((usize, usize), (usize, usize))],
    k: usize,
) {
    println!("=== Matching shingles (k = {}) ===", k);

    for (run_id, ((start_a_ref, end_a_ref), (start_b_ref, end_b_ref))) in runs.iter().enumerate() {
        // copy reference values into local usize variables
        let start_a = *start_a_ref;
        let end_a = *end_a_ref; // end is exclusive word index (as produced by verify_pair)
        let start_b = *start_b_ref;
        let end_b = *end_b_ref;

        println!("\n--- Run {} ---", run_id + 1);

        // compute last shingle index for each side (inclusive)
        // a shingle at index i covers words [i .. i+k)
        // valid shingle start indices are start ..= end - k (only if end >= start + k)
        if end_a > start_a && end_a.saturating_sub(k) >= start_a {
            let last_shingle_a = end_a - k; // safe: end_a >= start_a + k due to check
            for i in start_a..=last_shingle_a {
                let shingle_a = &doc_a_words[i..i + k];
                println!("DocA @ {}: {:?}", i, shingle_a);
            }
        } else {
            println!("DocA: no full shingles in this run (run words: {}..{})", start_a, end_a);
        }

        if end_b > start_b && end_b.saturating_sub(k) >= start_b {
            let last_shingle_b = end_b - k;
            for j in start_b..=last_shingle_b {
                let shingle_b = &doc_b_words[j..j + k];
                println!("DocB @ {}: {:?}", j, shingle_b);
            }
        } else {
            println!("DocB: no full shingles in this run (run words: {}..{})", start_b, end_b);
        }
    }
}



fn main() {
    let folder = "./texts";   // folder containing your .txt files

    let mut docs = Vec::new();
    let mut count = 0;

    for entry in fs::read_dir(folder).expect("Folder not found") {
        let path = entry.unwrap().path();
        if path.extension().map(|e| e == "txt").unwrap_or(false) {
            let mut f = fs::File::open(&path).unwrap();
            let mut text = String::new();
            f.read_to_string(&mut text).unwrap();
            docs.push(text);
            println!("Loaded: {}: {}", count, path.display());
            count+=1;
        }
    }

    if docs.is_empty() {
        println!("No .txt files found in {}", folder);
        return;
    }

    detect_matches_for_documents(&docs);
}
