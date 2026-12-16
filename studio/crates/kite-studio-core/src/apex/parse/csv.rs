//! RFC-4180 quote-aware CSV parser for KITE `results.csv` and `affinity_results.csv`.

#[derive(Debug)]
pub(crate) struct CsvPoseMeta {
    pub energy_score: Option<f32>,
    pub cnn_score: Option<f32>,
    pub cnn_affinity_pk: Option<f32>,
    pub source_engine: Option<String>,
    pub engine_rank: Option<u32>,
    pub model_scores: Option<[f32; 3]>,
    pub model_affinities_pk: Option<[f32; 3]>,
}

/// Splits a single RFC-4180 CSV line while preserving commas and escaped `""` inside quotes.
pub(crate) fn parse_csv_record(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' && cur.is_empty() {
            in_quotes = true;
        } else if ch == ',' {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else if ch != '\r' {
            cur.push(ch);
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

pub(crate) fn parse_results_csv(csv_text: &str) -> Vec<CsvPoseMeta> {
    let mut rows = Vec::new();
    let mut lines = csv_text.lines().filter(|l| !l.trim().is_empty());
    let Some(header_line) = lines.next() else {
        return rows;
    };
    let headers: Vec<String> = parse_csv_record(header_line)
        .into_iter()
        .map(|h| h.to_ascii_lowercase())
        .collect();
    let find_col = |names: &[&str]| -> Option<usize> {
        headers.iter().position(|h| names.contains(&h.as_str()))
    };

    let score_col = find_col(&[
        "native_score",
        "kite3_score",
        "affinity_kcal",
        "vina_score",
        "dock_score",
        "affinity",
        "energy",
        "kcal",
        "score",
    ]);
    let cnn_col = find_col(&["cnn_score", "cnnscore"]);
    let pk_col = find_col(&["cnn_affinity_pk", "cnnaffinity"]);
    let eng_col = headers
        .iter()
        .position(|h| h.contains("source_engine") || h == "engine");
    let eng_rank_col = find_col(&["engine_rank"]);
    let m0_col = find_col(&["dense_1_3"]);
    let m1_col = find_col(&["dense_1_3_pt_kd_3"]);
    let m2_col = find_col(&["crossdock_default2018_kd_4"]);
    let a0_col = find_col(&["cnn_affinity_dense_1_3_pk"]);
    let a1_col = find_col(&["cnn_affinity_dense_1_3_pt_kd_3_pk"]);
    let a2_col = find_col(&["cnn_affinity_crossdock_default2018_kd_4_pk"]);

    for line in lines {
        let cols = parse_csv_record(line);
        let parse_f = |c: Option<usize>| c.and_then(|i| cols.get(i)).and_then(|v| v.parse::<f32>().ok());
        let model_scores = match (parse_f(m0_col), parse_f(m1_col), parse_f(m2_col)) {
            (Some(a), Some(b), Some(c)) => Some([a, b, c]),
            _ => None,
        };
        let model_affinities_pk = match (parse_f(a0_col), parse_f(a1_col), parse_f(a2_col)) {
            (Some(a), Some(b), Some(c)) => Some([a, b, c]),
            _ => None,
        };
        rows.push(CsvPoseMeta {
            energy_score: parse_f(score_col),
            cnn_score: parse_f(cnn_col),
            cnn_affinity_pk: parse_f(pk_col),
            source_engine: eng_col
                .and_then(|c| cols.get(c))
                .filter(|v| !v.is_empty())
                .map(|v| v.to_string()),
            engine_rank: eng_rank_col
                .and_then(|c| cols.get(c))
                .and_then(|v| v.parse::<u32>().ok()),
            model_scores,
            model_affinities_pk,
        });
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc4180_quoted_commas_do_not_shift_numeric_columns() {
        let csv = "pose_id,source_engine,title,cnn_score,cnn_affinity_pk,native_score\r\n1,qvina2,\"Imatinib, mesylate\",0.9125,7.45,-9.80\r\n";
        let rows = parse_results_csv(csv);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].source_engine.as_deref(), Some("qvina2"));
        assert!((rows[0].cnn_score.unwrap() - 0.9125).abs() < 1e-4);
        assert!((rows[0].cnn_affinity_pk.unwrap() - 7.45).abs() < 1e-4);
        assert!((rows[0].energy_score.unwrap() - (-9.80)).abs() < 1e-4);
    }
}
