//! Evaluation metrics used in medical image classification: accuracy,
//! ROC AUC (binary, or macro one-vs-rest for multi-class), per-class
//! sensitivity (recall) and specificity, and the confusion matrix.

use crate::tensor::Tensor;

/// Row-wise softmax of logits [N, C] (no gradient).
pub fn softmax(logits: &Tensor) -> Vec<f32> {
    let c = logits.shape()[1];
    let mut out = logits.to_vec();
    for row in out.chunks_mut(c) {
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0.0;
        for v in row.iter_mut() {
            *v = (*v - m).exp();
            z += *v;
        }
        row.iter_mut().for_each(|v| *v /= z);
    }
    out
}

/// Area under the ROC curve for scores of the positive class (ties count ½).
pub fn roc_auc(scores: &[f32], positive: &[bool]) -> Option<f64> {
    let n_pos = positive.iter().filter(|&&p| p).count();
    let n_neg = positive.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return None;
    }
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    // average ranks over ties (Mann–Whitney U)
    let mut rank_sum_pos = 0f64;
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && scores[idx[j + 1]] == scores[idx[i]] {
            j += 1;
        }
        let avg_rank = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            if positive[k] {
                rank_sum_pos += avg_rank;
            }
        }
        i = j + 1;
    }
    let u = rank_sum_pos - (n_pos * (n_pos + 1)) as f64 / 2.0;
    Some(u / (n_pos as f64 * n_neg as f64))
}

#[derive(Debug, Clone)]
pub struct Report {
    pub n: usize,
    pub accuracy: f64,
    /// Binary: AUC of class 1. Multi-class: mean one-vs-rest AUC.
    pub auc: f64,
    /// Per class: true-positive rate (recall).
    pub sensitivity: Vec<f64>,
    /// Per class: true-negative rate.
    pub specificity: Vec<f64>,
    /// confusion[true][predicted]
    pub confusion: Vec<Vec<usize>>,
}

/// Metrics from class probabilities [N*C] and true labels.
pub fn report(probs: &[f32], labels: &[usize], classes: usize) -> Report {
    let n = labels.len();
    assert_eq!(probs.len(), n * classes);
    let mut confusion = vec![vec![0usize; classes]; classes];
    for (i, &t) in labels.iter().enumerate() {
        let row = &probs[i * classes..(i + 1) * classes];
        let p = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        confusion[t][p] += 1;
    }
    let correct: usize = (0..classes).map(|k| confusion[k][k]).sum();
    let mut sensitivity = Vec::new();
    let mut specificity = Vec::new();
    for k in 0..classes {
        let tp = confusion[k][k] as f64;
        let fneg: f64 = (0..classes).filter(|&j| j != k).map(|j| confusion[k][j] as f64).sum();
        let fpos: f64 = (0..classes).filter(|&j| j != k).map(|j| confusion[j][k] as f64).sum();
        let tn = n as f64 - tp - fneg - fpos;
        sensitivity.push(if tp + fneg > 0.0 { tp / (tp + fneg) } else { f64::NAN });
        specificity.push(if tn + fpos > 0.0 { tn / (tn + fpos) } else { f64::NAN });
    }
    let auc_for = |k: usize| {
        let s: Vec<f32> = (0..n).map(|i| probs[i * classes + k]).collect();
        let pos: Vec<bool> = labels.iter().map(|&t| t == k).collect();
        roc_auc(&s, &pos)
    };
    let auc = if classes == 2 {
        auc_for(1).unwrap_or(f64::NAN)
    } else {
        let v: Vec<f64> = (0..classes).filter_map(auc_for).collect();
        if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
    };
    Report { n, accuracy: correct as f64 / n.max(1) as f64, auc, sensitivity, specificity, confusion }
}

/// Sensitivity, specificity and accuracy when "positive" means score >= `thr`.
pub fn at_threshold(scores: &[f32], positive: &[bool], thr: f32) -> (f64, f64, f64) {
    let (mut tp, mut fneg, mut tn, mut fpos) = (0f64, 0f64, 0f64, 0f64);
    for (s, &p) in scores.iter().zip(positive) {
        match (p, *s >= thr) {
            (true, true) => tp += 1.0,
            (true, false) => fneg += 1.0,
            (false, false) => tn += 1.0,
            (false, true) => fpos += 1.0,
        }
    }
    let n = (tp + fneg + tn + fpos).max(1.0);
    (tp / (tp + fneg).max(1.0), tn / (tn + fpos).max(1.0), (tp + tn) / n)
}

/// Threshold that maximises Youden's J (sensitivity + specificity - 1),
/// optionally subject to a minimum sensitivity. Pick it on the validation set.
pub fn choose_threshold(scores: &[f32], positive: &[bool], min_sensitivity: f64) -> f32 {
    let mut cands: Vec<f32> = scores.to_vec();
    cands.sort_by(|a, b| a.total_cmp(b));
    cands.dedup();
    let mut best = (f64::NEG_INFINITY, 0.5f32);
    for &t in &cands {
        let (se, sp, _) = at_threshold(scores, positive, t);
        if se + 1e-12 < min_sensitivity {
            continue;
        }
        let j = se + sp - 1.0;
        if j > best.0 {
            best = (j, t);
        }
    }
    if best.0 == f64::NEG_INFINITY {
        // no threshold reaches the sensitivity target: use the lowest score (flag everything)
        return cands.first().copied().unwrap_or(0.5);
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn auc_matches_hand_computation() {
        // perfect, inverted and tied rankings
        assert_eq!(roc_auc(&[0.1, 0.2, 0.8, 0.9], &[false, false, true, true]), Some(1.0));
        assert_eq!(roc_auc(&[0.9, 0.8, 0.2, 0.1], &[false, false, true, true]), Some(0.0));
        assert_eq!(roc_auc(&[0.5, 0.5, 0.5, 0.5], &[false, true, false, true]), Some(0.5));
        // 3 pos, 2 neg: pairs (pos>neg) = 5 of 6, one tie = 0.5 -> 5.5/6
        let a = roc_auc(&[0.1, 0.4, 0.4, 0.6, 0.9], &[false, true, false, true, true]).unwrap();
        assert!((a - 5.5 / 6.0).abs() < 1e-12);
        assert_eq!(roc_auc(&[0.3], &[true]), None);
    }
    #[test]
    fn threshold_choice() {
        let s = [0.1, 0.2, 0.3, 0.6, 0.7, 0.9];
        let p = [false, false, true, false, true, true];
        let t = choose_threshold(&s, &p, 0.0);
        assert_eq!(at_threshold(&s, &p, t).0 + at_threshold(&s, &p, t).1, 1.0 + 2.0 / 3.0);
        // demand full sensitivity: must go down to 0.3
        assert_eq!(choose_threshold(&s, &p, 1.0), 0.3);
    }
    #[test]
    fn confusion_sensitivity_specificity() {
        // labels 0,0,1,1 ; predictions 0,1,1,1
        let probs = [0.9, 0.1, 0.4, 0.6, 0.2, 0.8, 0.3, 0.7];
        let r = report(&probs, &[0, 0, 1, 1], 2);
        assert_eq!(r.confusion, vec![vec![1, 1], vec![0, 2]]);
        assert!((r.accuracy - 0.75).abs() < 1e-12);
        assert!((r.sensitivity[1] - 1.0).abs() < 1e-12 && (r.specificity[1] - 0.5).abs() < 1e-12);
        assert!((r.auc - 1.0).abs() < 1e-12);
    }
}
