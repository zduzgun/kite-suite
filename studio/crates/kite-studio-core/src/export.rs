//! Zero-GPL RFC-4180 CSV and pure-std Rust OOXML `.xlsx` exporter.

use std::fmt::Write as _;

use kite_proto::{
    BatchDockingReport, BatchExportFormat, BatchItemStatus, BatchLigandResult, LigandFormat,
    MultiProteinBatchReport,
};

use crate::zip_archive::write_zip_stored;
use crate::CoreError;

const CSV_HEADERS: [&str; 25] = [
    "rank",
    "ligand_id",
    "ligand_name",
    "source_file",
    "format",
    "status",
    "best_cnn_score",
    "best_cnn_affinity_pk",
    "best_native_score",
    "best_affinity_kcal",
    "ligand_efficiency",
    "hbond_count",
    "heavy_atoms",
    "rotatable_bonds",
    "molecular_weight",
    "best_source_engine",
    "pose_count",
    "vdw_kcal",
    "hbond_kcal",
    "hydrophobic_kcal",
    "electrostatic_kcal",
    "metal_kcal",
    "torsion_penalty",
    "elapsed_ms",
    "error",
];

const AFFINITY_CSV_HEADERS: [&str; 33] = [
    "rank",
    "ligand_id",
    "ligand_name",
    "source_file",
    "format",
    "status",
    "best_cnn_score",
    "best_cnn_affinity_pk",
    "best_native_score",
    "best_affinity_kcal",
    "ligand_efficiency",
    "hbond_count",
    "heavy_atoms",
    "rotatable_bonds",
    "molecular_weight",
    "best_source_engine",
    "pose_count",
    "vdw_kcal",
    "hbond_kcal",
    "hydrophobic_kcal",
    "electrostatic_kcal",
    "metal_kcal",
    "torsion_penalty",
    "elapsed_ms",
    "error",
    "boltz2_rescored",
    "boltz2_affinity_rank",
    "boltz2_hybrid_s_rank",
    "boltz2_hybrid_pk",
    "boltz2_best_s_rank",
    "boltz2_best_p_bind",
    "boltz2_best_y_hat_log10_um",
    "boltz2_msa_source",
];

fn ligand_format_str(format: LigandFormat) -> &'static str {
    match format {
        LigandFormat::Sdf => "sdf",
        LigandFormat::Mol2 => "mol2",
    }
}

fn item_status_str(status: BatchItemStatus) -> &'static str {
    match status {
        BatchItemStatus::Pending => "pending",
        BatchItemStatus::Running => "running",
        BatchItemStatus::Completed => "completed",
        BatchItemStatus::Failed => "failed",
        BatchItemStatus::Skipped => "skipped",
    }
}

fn serde_enum_slug<T: serde::Serialize>(val: &T) -> String {
    serde_json::to_string(val)
        .map(|s| s.trim_matches('"').to_string())
        .unwrap_or_default()
}

fn format_finite(val: f32, decimals: usize) -> Option<String> {
    if !val.is_finite() {
        return None;
    }
    let normalized = if val.abs() < 1e-6 { 0.0_f32 } else { val };
    Some(format!("{normalized:.decimals$}"))
}

enum CellValue {
    Text(String),
    Number(String),
    Empty,
}

fn build_result_row_cells(row: &BatchLigandResult) -> [CellValue; 25] {
    let bd = row.poses.first().and_then(|p| p.breakdown.as_ref());
    let opt_num = |v: Option<f32>, dec: usize| -> CellValue {
        v.and_then(|f| format_finite(f, dec))
            .map(CellValue::Number)
            .unwrap_or(CellValue::Empty)
    };

    [
        CellValue::Number(row.rank.to_string()),
        CellValue::Text(row.ligand_id.clone()),
        CellValue::Text(row.ligand_name.clone()),
        CellValue::Text(row.source_file.clone()),
        CellValue::Text(ligand_format_str(row.format).to_string()),
        CellValue::Text(item_status_str(row.status).to_string()),
        opt_num(row.best_cnn_score, 4),
        opt_num(row.best_cnn_affinity_pk, 3),
        opt_num(row.best_native_score, 3),
        opt_num(row.best_affinity_kcal, 3),
        opt_num(row.best_ligand_efficiency, 3),
        CellValue::Number(row.best_hbond_count.to_string()),
        CellValue::Number(row.heavy_atom_count.to_string()),
        CellValue::Number(row.rotatable_bonds.to_string()),
        opt_num(Some(row.molecular_weight), 2),
        CellValue::Text(row.best_source_engine.clone()),
        CellValue::Number(row.pose_count.to_string()),
        opt_num(bd.map(|b| b.vdw_kcal), 3),
        opt_num(bd.map(|b| b.hbond_kcal), 3),
        opt_num(bd.map(|b| b.hydrophobic_kcal), 3),
        opt_num(bd.map(|b| b.electrostatic_kcal), 3),
        opt_num(bd.map(|b| b.metal_kcal), 3),
        opt_num(bd.map(|b| b.torsion_penalty), 3),
        CellValue::Number(row.elapsed_ms.to_string()),
        match &row.error {
            Some(err) => CellValue::Text(err.clone()),
            None => CellValue::Empty,
        },
    ]
}

fn push_csv_field(out: &mut String, field: &str) {
    let needs_quotes = field
        .bytes()
        .any(|b| matches!(b, b'"' | b',' | b'\n' | b'\r'));
    if !needs_quotes {
        out.push_str(field);
        return;
    }
    out.push('"');
    for ch in field.chars() {
        if ch == '"' {
            out.push_str("\"\"");
        } else {
            out.push(ch);
        }
    }
    out.push('"');
}

fn build_affinity_tail_cells(row: &BatchLigandResult) -> [CellValue; 8] {
    let opt_num = |v: Option<f32>, dec: usize| -> CellValue {
        v.and_then(|f| format_finite(f, dec))
            .map(CellValue::Number)
            .unwrap_or(CellValue::Empty)
    };
    let rescored = row.boltz2_affinity_rank.is_some()
        || row.boltz2_best_s_rank.is_some()
        || row.poses.iter().any(|p| p.boltz2_affinity.is_some());
    let best_y_hat = row
        .poses
        .iter()
        .filter_map(|p| p.boltz2_affinity.as_ref())
        .min_by_key(|a| a.affinity_rank)
        .map(|a| a.y_hat_log10_um)
        .or_else(|| row.boltz2_hybrid_pk.map(|pk| 6.0 - pk));

    [
        CellValue::Text(if rescored { "true" } else { "false" }.to_string()),
        row.boltz2_affinity_rank
            .map(|r| CellValue::Number(r.to_string()))
            .unwrap_or(CellValue::Empty),
        opt_num(row.boltz2_hybrid_s_rank, 4),
        opt_num(row.boltz2_hybrid_pk, 3),
        opt_num(row.boltz2_best_s_rank, 4),
        opt_num(row.boltz2_best_p_bind, 4),
        opt_num(best_y_hat, 4),
        row.boltz2_msa_source
            .as_ref()
            .filter(|s| !s.is_empty())
            .cloned()
            .map(CellValue::Text)
            .unwrap_or(CellValue::Empty),
    ]
}

fn append_csv_cells(out: &mut String, cells: &[CellValue], need_comma_prefix: bool) {
    for (idx, cell) in cells.iter().enumerate() {
        if need_comma_prefix || idx > 0 {
            out.push(',');
        }
        match cell {
            CellValue::Text(s) | CellValue::Number(s) => push_csv_field(out, s),
            CellValue::Empty => {}
        }
    }
}

fn write_csv_table(headers: &[&str], rows: &[&BatchLigandResult], include_affinity: bool) -> Vec<u8> {
    let mut out = String::with_capacity(256 + rows.len() * 240);
    for (idx, header) in headers.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_csv_field(&mut out, header);
    }
    out.push_str("\r\n");

    for row in rows {
        let base_cells = build_result_row_cells(row);
        append_csv_cells(&mut out, &base_cells, false);
        if include_affinity {
            let tail_cells = build_affinity_tail_cells(row);
            append_csv_cells(&mut out, &tail_cells, true);
        }
        out.push_str("\r\n");
    }

    out.into_bytes()
}

/// Exports a [`BatchDockingReport`] as RFC-4180 CSV bytes (25 canonical screening columns).
pub fn export_batch_csv(report: &BatchDockingReport) -> Vec<u8> {
    let rows: Vec<&BatchLigandResult> = report.results.iter().collect();
    write_csv_table(&CSV_HEADERS, &rows, false)
}

/// Exports a [`BatchDockingReport`] with Boltz-2 GPU Affinity ranking & `est_pK` columns (33 columns).
pub fn export_batch_affinity_csv(report: &BatchDockingReport) -> Vec<u8> {
    let mut rows: Vec<&BatchLigandResult> = report.results.iter().collect();
    if report.boltz2_affinity_enabled {
        rows.sort_by_key(|r| (r.boltz2_affinity_rank.unwrap_or(usize::MAX), r.rank));
    }
    write_csv_table(&AFFINITY_CSV_HEADERS, &rows, true)
}

fn col_letters(col_idx: usize) -> String {
    let mut n = col_idx + 1;
    let mut rev = Vec::with_capacity(4);
    while n > 0 {
        let rem = (n - 1) % 26;
        rev.push(b'A' + (rem as u8));
        n = (n - 1) / 26;
    }
    rev.reverse();
    String::from_utf8(rev).unwrap_or_else(|_| "A".to_string())
}

fn push_xml_escaped(out: &mut String, text: &str) {
    for ch in text.chars() {
        // Strip XML 1.0 disallowed control chars
        if (ch as u32) < 0x20 && !matches!(ch, '\t' | '\n' | '\r') {
            continue;
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
}

fn push_inline_str_cell(out: &mut String, col_idx: usize, row_num: usize, style: Option<u8>, val: &str) {
    let cell_ref = format!("{}{}", col_letters(col_idx), row_num);
    if let Some(s) = style {
        let _ = write!(out, "<c r=\"{cell_ref}\" s=\"{s}\" t=\"inlineStr\"><is><t>");
    } else {
        let _ = write!(out, "<c r=\"{cell_ref}\" t=\"inlineStr\"><is><t>");
    }
    push_xml_escaped(out, val);
    out.push_str("</t></is></c>");
}

fn push_num_cell(out: &mut String, col_idx: usize, row_num: usize, val: &str) {
    let cell_ref = format!("{}{}", col_letters(col_idx), row_num);
    let _ = write!(out, "<c r=\"{cell_ref}\" t=\"n\"><v>{val}</v></c>");
}

fn build_results_sheet_xml(report: &BatchDockingReport) -> Vec<u8> {
    let mut xml = String::with_capacity(1024 + report.results.len() * 512);
    xml.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
         <worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\
         <sheetViews><sheetView workbookViewId=\"0\"/></sheetViews>\
         <sheetFormatPr defaultRowHeight=\"15\"/>\
         <sheetData>",
    );

    // Header row (row 1, bold style 1)
    xml.push_str("<row r=\"1\">");
    for (col_idx, header) in CSV_HEADERS.iter().enumerate() {
        push_inline_str_cell(&mut xml, col_idx, 1, Some(1), header);
    }
    xml.push_str("</row>");

    for (idx, row) in report.results.iter().enumerate() {
        let row_num = idx + 2;
        let _ = write!(xml, "<row r=\"{row_num}\">");
        let cells = build_result_row_cells(row);
        for (col_idx, cell) in cells.iter().enumerate() {
            match cell {
                CellValue::Text(s) => push_inline_str_cell(&mut xml, col_idx, row_num, None, s),
                CellValue::Number(n) => push_num_cell(&mut xml, col_idx, row_num, n),
                CellValue::Empty => {}
            }
        }
        xml.push_str("</row>");
    }

    xml.push_str("</sheetData></worksheet>");
    xml.into_bytes()
}

fn build_affinity_sheet_xml(report: &BatchDockingReport) -> Vec<u8> {
    let mut xml = String::with_capacity(1024 + report.results.len() * 640);
    xml.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
         <worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\
         <sheetViews><sheetView workbookViewId=\"0\"/></sheetViews>\
         <sheetFormatPr defaultRowHeight=\"15\"/>\
         <sheetData>",
    );

    xml.push_str("<row r=\"1\">");
    for (col_idx, header) in AFFINITY_CSV_HEADERS.iter().enumerate() {
        push_inline_str_cell(&mut xml, col_idx, 1, Some(1), header);
    }
    xml.push_str("</row>");

    let mut rows: Vec<&BatchLigandResult> = report.results.iter().collect();
    rows.sort_by_key(|r| (r.boltz2_affinity_rank.unwrap_or(usize::MAX), r.rank));

    for (idx, row) in rows.into_iter().enumerate() {
        let row_num = idx + 2;
        let _ = write!(xml, "<row r=\"{row_num}\">");
        let base = build_result_row_cells(row);
        let tail = build_affinity_tail_cells(row);
        for (col_idx, cell) in base.iter().chain(tail.iter()).enumerate() {
            match cell {
                CellValue::Text(s) => push_inline_str_cell(&mut xml, col_idx, row_num, None, s),
                CellValue::Number(n) => push_num_cell(&mut xml, col_idx, row_num, n),
                CellValue::Empty => {}
            }
        }
        xml.push_str("</row>");
    }

    xml.push_str("</sheetData></worksheet>");
    xml.into_bytes()
}
fn build_metadata_sheet_xml(report: &BatchDockingReport) -> Vec<u8> {
    let mut xml = String::with_capacity(2048);
    xml.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
         <worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\
         <sheetViews><sheetView workbookViewId=\"0\"/></sheetViews>\
         <sheetFormatPr defaultRowHeight=\"15\"/>\
         <sheetData>",
    );

    xml.push_str("<row r=\"1\">");
    push_inline_str_cell(&mut xml, 0, 1, Some(1), "Parameter");
    push_inline_str_cell(&mut xml, 1, 1, Some(1), "Value");
    xml.push_str("</row>");

    let center_str = format!(
        "[{:.3}, {:.3}, {:.3}]",
        report.grid_box.center[0], report.grid_box.center[1], report.grid_box.center[2]
    );
    let size_str = format!(
        "[{:.3}, {:.3}, {:.3}]",
        report.grid_box.size[0], report.grid_box.size[1], report.grid_box.size[2]
    );

    enum MetaVal {
        Str(String),
        Num(String),
    }

    let mut entries: Vec<(&str, MetaVal)> = vec![
        ("batch_id", MetaVal::Str(report.batch_id.clone())),
        ("complex_id", MetaVal::Str(report.complex_id.clone())),
        ("status", MetaVal::Str(serde_enum_slug(&report.status))),
        ("engine_mode", MetaVal::Str(report.engine_mode.clone())),
        ("profile", MetaVal::Str(serde_enum_slug(&report.profile))),
        (
            "scoring_function",
            MetaVal::Str(serde_enum_slug(&report.scoring_function)),
        ),
        ("grid_box_center", MetaVal::Str(center_str)),
        ("grid_box_size", MetaVal::Str(size_str)),
        ("seed", MetaVal::Num(report.seed.to_string())),
        (
            "total_ligands",
            MetaVal::Num(report.total_ligands.to_string()),
        ),
        (
            "completed_ligands",
            MetaVal::Num(report.completed_ligands.to_string()),
        ),
        (
            "failed_ligands",
            MetaVal::Num(report.failed_ligands.to_string()),
        ),
        ("elapsed_ms", MetaVal::Num(report.elapsed_ms.to_string())),
    ];
    if report.boltz2_affinity_enabled {
        entries.push(("boltz2_affinity_enabled", MetaVal::Str("true".to_string())));
        entries.push((
            "boltz2_rescored_count",
            MetaVal::Num(report.boltz2_rescored_count.to_string()),
        ));
        entries.push((
            "boltz2_gpu_device",
            MetaVal::Str(
                report
                    .boltz2_gpu_device
                    .clone()
                    .unwrap_or_else(|| "cuda".to_string()),
            ),
        ));
    }

    for (idx, (key, val)) in entries.iter().enumerate() {
        let row_num = idx + 2;
        let _ = write!(xml, "<row r=\"{row_num}\">");
        push_inline_str_cell(&mut xml, 0, row_num, None, key);
        match val {
            MetaVal::Str(s) => push_inline_str_cell(&mut xml, 1, row_num, None, s),
            MetaVal::Num(n) => push_num_cell(&mut xml, 1, row_num, n),
        }
        xml.push_str("</row>");
    }

    xml.push_str("</sheetData></worksheet>");
    xml.into_bytes()
}

const CONTENT_TYPES_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
</Types>"#;

const CONTENT_TYPES_3_SHEETS_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet3.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
</Types>"#;

const ROOT_RELS_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"#;

const WORKBOOK_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Screening Results" sheetId="1" r:id="rId1"/>
    <sheet name="Run Metadata" sheetId="2" r:id="rId2"/>
  </sheets>
</workbook>"#;

const WORKBOOK_3_SHEETS_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Screening Results" sheetId="1" r:id="rId1"/>
    <sheet name="Run Metadata" sheetId="2" r:id="rId2"/>
    <sheet name="Boltz-2 GPU Affinity" sheetId="3" r:id="rId3"/>
  </sheets>
</workbook>"#;

const WORKBOOK_RELS_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"#;

const WORKBOOK_RELS_3_SHEETS_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>
  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"#;

const STYLES_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="2">
    <font><sz val="11"/><name val="Calibri"/></font>
    <font><b/><sz val="11"/><name val="Calibri"/></font>
  </fonts>
  <fills count="2">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
  </fills>
  <borders count="1">
    <border><left/><right/><top/><bottom/><diagonal/></border>
  </borders>
  <cellStyleXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
  </cellStyleXfs>
  <cellXfs count="2">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>
  </cellXfs>
</styleSheet>"#;

/// Exports a [`BatchDockingReport`] as valid OOXML `.xlsx` bytes without external GPL crates.
pub fn export_batch_xlsx(report: &BatchDockingReport) -> Vec<u8> {
    let sheet1 = build_results_sheet_xml(report);
    let sheet2 = build_metadata_sheet_xml(report);

    if report.boltz2_affinity_enabled {
        let sheet3 = build_affinity_sheet_xml(report);
        let entries: [(&str, &[u8]); 8] = [
            ("[Content_Types].xml", CONTENT_TYPES_3_SHEETS_XML),
            ("_rels/.rels", ROOT_RELS_XML),
            ("xl/workbook.xml", WORKBOOK_3_SHEETS_XML),
            ("xl/_rels/workbook.xml.rels", WORKBOOK_RELS_3_SHEETS_XML),
            ("xl/styles.xml", STYLES_XML),
            ("xl/worksheets/sheet1.xml", &sheet1),
            ("xl/worksheets/sheet2.xml", &sheet2),
            ("xl/worksheets/sheet3.xml", &sheet3),
        ];
        write_zip_stored(&entries)
    } else {
        let entries: [(&str, &[u8]); 7] = [
            ("[Content_Types].xml", CONTENT_TYPES_XML),
            ("_rels/.rels", ROOT_RELS_XML),
            ("xl/workbook.xml", WORKBOOK_XML),
            ("xl/_rels/workbook.xml.rels", WORKBOOK_RELS_XML),
            ("xl/styles.xml", STYLES_XML),
            ("xl/worksheets/sheet1.xml", &sheet1),
            ("xl/worksheets/sheet2.xml", &sheet2),
        ];
        write_zip_stored(&entries)
    }
}

const WORKBOOK_MATRIX_3_SHEETS_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Selectivity Matrix" sheetId="1" r:id="rId1"/>
    <sheet name="All Docking Results" sheetId="2" r:id="rId2"/>
    <sheet name="Target Pockets" sheetId="3" r:id="rId3"/>
  </sheets>
</workbook>"#;

const MULTI_PROTEIN_CSV_HEADERS: [&str; 18] = [
    "complex_id",
    "target_title",
    "box_source",
    "box_center",
    "box_size",
    "rank_in_target",
    "ligand_id",
    "ligand_name",
    "format",
    "status",
    "best_affinity_kcal",
    "best_cnn_score",
    "best_cnn_affinity_pk",
    "best_native_score",
    "boltz2_hybrid_pk",
    "hbond_count",
    "pose_count",
    "error",
];

/// Exports a [`MultiProteinBatchReport`] as RFC-4180 flat CSV bytes across all target-ligand pairs.
pub fn export_multi_protein_csv(report: &MultiProteinBatchReport) -> Vec<u8> {
    let mut out = String::with_capacity(1024 + report.total_pairs * 128);
    for (idx, h) in MULTI_PROTEIN_CSV_HEADERS.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(h);
    }
    out.push_str("\r\n");

    let target_meta: std::collections::HashMap<&str, &kite_proto::MultiProteinTargetReport> =
        report
            .targets
            .iter()
            .map(|t| (t.complex_id.as_str(), t))
            .collect();

    for row in &report.matrix_rows {
        for cell in &row.cells {
            let tgt = target_meta.get(cell.complex_id.as_str()).copied();
            let title = tgt.map(|t| t.title.as_str()).unwrap_or("");
            let box_src = tgt.map(|t| t.box_source.as_str()).unwrap_or("");
            let box_center = tgt
                .map(|t| {
                    format!(
                        "{:.2};{:.2};{:.2}",
                        t.grid_box.center[0], t.grid_box.center[1], t.grid_box.center[2]
                    )
                })
                .unwrap_or_default();
            let box_size = tgt
                .map(|t| {
                    format!(
                        "{:.2}x{:.2}x{:.2}",
                        t.grid_box.size[0], t.grid_box.size[1], t.grid_box.size[2]
                    )
                })
                .unwrap_or_default();
            let fields: [String; 18] = [
                cell.complex_id.clone(),
                title.to_string(),
                box_src.to_string(),
                box_center,
                box_size,
                if cell.rank_in_target > 0 {
                    cell.rank_in_target.to_string()
                } else {
                    String::new()
                },
                row.ligand_id.clone(),
                row.ligand_name.clone(),
                ligand_format_str(row.format).to_string(),
                item_status_str(cell.status).to_string(),
                cell.best_affinity_kcal
                    .and_then(|v| format_finite(v, 3))
                    .unwrap_or_default(),
                cell.best_cnn_score
                    .and_then(|v| format_finite(v, 4))
                    .unwrap_or_default(),
                cell.best_cnn_affinity_pk
                    .and_then(|v| format_finite(v, 3))
                    .unwrap_or_default(),
                cell.best_native_score
                    .and_then(|v| format_finite(v, 3))
                    .unwrap_or_default(),
                cell.boltz2_hybrid_pk
                    .and_then(|v| format_finite(v, 3))
                    .unwrap_or_default(),
                cell.best_hbond_count.to_string(),
                cell.pose_count.to_string(),
                cell.error.clone().unwrap_or_default(),
            ];
            for (idx, field) in fields.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_csv_field(&mut out, field);
            }
            out.push_str("\r\n");
        }
    }
    out.into_bytes()
}

fn build_matrix_selectivity_sheet_xml(report: &MultiProteinBatchReport) -> Vec<u8> {
    let mut xml = String::with_capacity(1024 + report.matrix_rows.len() * 256);
    xml.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
         <worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\
         <sheetViews><sheetView workbookViewId=\"0\"/></sheetViews>\
         <sheetFormatPr defaultRowHeight=\"15\"/>\
         <sheetData>",
    );
    xml.push_str("<row r=\"1\">");
    push_inline_str_cell(&mut xml, 0, 1, Some(1), "ligand_id");
    push_inline_str_cell(&mut xml, 1, 1, Some(1), "ligand_name");
    push_inline_str_cell(&mut xml, 2, 1, Some(1), "best_target");
    push_inline_str_cell(&mut xml, 3, 1, Some(1), "best_kcal_mol");
    push_inline_str_cell(&mut xml, 4, 1, Some(1), "selectivity_delta_kcal");
    for (t_idx, tgt) in report.targets.iter().enumerate() {
        let hdr = format!("{} (kcal/mol)", tgt.complex_id);
        push_inline_str_cell(&mut xml, 5 + t_idx, 1, Some(1), &hdr);
    }
    xml.push_str("</row>");

    for (r_idx, row) in report.matrix_rows.iter().enumerate() {
        let row_num = r_idx + 2;
        let _ = write!(xml, "<row r=\"{row_num}\">");
        push_inline_str_cell(&mut xml, 0, row_num, None, &row.ligand_id);
        push_inline_str_cell(&mut xml, 1, row_num, None, &row.ligand_name);
        if let Some(best) = &row.best_complex_id {
            push_inline_str_cell(&mut xml, 2, row_num, None, best);
        }
        if let Some(v) = row.best_affinity_kcal.and_then(|f| format_finite(f, 3)) {
            push_num_cell(&mut xml, 3, row_num, &v);
        }
        if let Some(d) = row.selectivity_delta_kcal.and_then(|f| format_finite(f, 3)) {
            push_num_cell(&mut xml, 4, row_num, &d);
        }
        for (t_idx, cell) in row.cells.iter().enumerate() {
            if let Some(v) = cell.best_affinity_kcal.and_then(|f| format_finite(f, 3)) {
                push_num_cell(&mut xml, 5 + t_idx, row_num, &v);
            } else if cell.status == BatchItemStatus::Failed {
                push_inline_str_cell(&mut xml, 5 + t_idx, row_num, None, "FAILED");
            } else if cell.status == BatchItemStatus::Skipped {
                push_inline_str_cell(&mut xml, 5 + t_idx, row_num, None, "N/A");
            }
        }
        xml.push_str("</row>");
    }
    xml.push_str("</sheetData></worksheet>");
    xml.into_bytes()
}

fn build_matrix_flat_sheet_xml(report: &MultiProteinBatchReport) -> Vec<u8> {
    let mut xml = String::with_capacity(1024 + report.total_pairs * 256);
    xml.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
         <worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\
         <sheetViews><sheetView workbookViewId=\"0\"/></sheetViews>\
         <sheetFormatPr defaultRowHeight=\"15\"/>\
         <sheetData>",
    );
    xml.push_str("<row r=\"1\">");
    for (col_idx, h) in MULTI_PROTEIN_CSV_HEADERS.iter().enumerate() {
        push_inline_str_cell(&mut xml, col_idx, 1, Some(1), h);
    }
    xml.push_str("</row>");

    let target_meta: std::collections::HashMap<&str, &kite_proto::MultiProteinTargetReport> =
        report
            .targets
            .iter()
            .map(|t| (t.complex_id.as_str(), t))
            .collect();
    let mut row_num = 2usize;
    for row in &report.matrix_rows {
        for cell in &row.cells {
            let tgt = target_meta.get(cell.complex_id.as_str()).copied();
            let _ = write!(xml, "<row r=\"{row_num}\">");
            push_inline_str_cell(&mut xml, 0, row_num, None, &cell.complex_id);
            push_inline_str_cell(&mut xml, 1, row_num, None, tgt.map(|t| t.title.as_str()).unwrap_or(""));
            push_inline_str_cell(&mut xml, 2, row_num, None, tgt.map(|t| t.box_source.as_str()).unwrap_or(""));
            if let Some(t) = tgt {
                push_inline_str_cell(
                    &mut xml,
                    3,
                    row_num,
                    None,
                    &format!("{:.2}; {:.2}; {:.2}", t.grid_box.center[0], t.grid_box.center[1], t.grid_box.center[2]),
                );
                push_inline_str_cell(
                    &mut xml,
                    4,
                    row_num,
                    None,
                    &format!("{:.2} x {:.2} x {:.2}", t.grid_box.size[0], t.grid_box.size[1], t.grid_box.size[2]),
                );
            }
            if cell.rank_in_target > 0 {
                push_num_cell(&mut xml, 5, row_num, &cell.rank_in_target.to_string());
            }
            push_inline_str_cell(&mut xml, 6, row_num, None, &row.ligand_id);
            push_inline_str_cell(&mut xml, 7, row_num, None, &row.ligand_name);
            push_inline_str_cell(&mut xml, 8, row_num, None, ligand_format_str(row.format));
            push_inline_str_cell(&mut xml, 9, row_num, None, item_status_str(cell.status));
            if let Some(v) = cell.best_affinity_kcal.and_then(|f| format_finite(f, 3)) {
                push_num_cell(&mut xml, 10, row_num, &v);
            }
            if let Some(v) = cell.best_cnn_score.and_then(|f| format_finite(f, 4)) {
                push_num_cell(&mut xml, 11, row_num, &v);
            }
            if let Some(v) = cell.best_cnn_affinity_pk.and_then(|f| format_finite(f, 3)) {
                push_num_cell(&mut xml, 12, row_num, &v);
            }
            if let Some(v) = cell.best_native_score.and_then(|f| format_finite(f, 3)) {
                push_num_cell(&mut xml, 13, row_num, &v);
            }
            if let Some(v) = cell.boltz2_hybrid_pk.and_then(|f| format_finite(f, 3)) {
                push_num_cell(&mut xml, 14, row_num, &v);
            }
            push_num_cell(&mut xml, 15, row_num, &cell.best_hbond_count.to_string());
            push_num_cell(&mut xml, 16, row_num, &cell.pose_count.to_string());
            if let Some(err) = &cell.error {
                push_inline_str_cell(&mut xml, 17, row_num, None, err);
            }
            xml.push_str("</row>");
            row_num += 1;
        }
    }
    xml.push_str("</sheetData></worksheet>");
    xml.into_bytes()
}

fn build_matrix_pockets_sheet_xml(report: &MultiProteinBatchReport) -> Vec<u8> {
    let mut xml = String::with_capacity(1024 + report.targets.len() * 256);
    xml.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
         <worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\
         <sheetViews><sheetView workbookViewId=\"0\"/></sheetViews>\
         <sheetFormatPr defaultRowHeight=\"15\"/>\
         <sheetData>",
    );
    let headers = [
        "complex_id",
        "title",
        "batch_id",
        "status",
        "box_source",
        "center_x",
        "center_y",
        "center_z",
        "size_x",
        "size_y",
        "size_z",
        "completed_ligands",
        "failed_ligands",
        "elapsed_ms",
        "error",
    ];
    xml.push_str("<row r=\"1\">");
    for (idx, h) in headers.iter().enumerate() {
        push_inline_str_cell(&mut xml, idx, 1, Some(1), h);
    }
    xml.push_str("</row>");

    for (idx, tgt) in report.targets.iter().enumerate() {
        let row_num = idx + 2;
        let _ = write!(xml, "<row r=\"{row_num}\">");
        push_inline_str_cell(&mut xml, 0, row_num, None, &tgt.complex_id);
        push_inline_str_cell(&mut xml, 1, row_num, None, &tgt.title);
        push_inline_str_cell(&mut xml, 2, row_num, None, &tgt.batch_id);
        push_inline_str_cell(&mut xml, 3, row_num, None, &serde_enum_slug(&tgt.status));
        push_inline_str_cell(&mut xml, 4, row_num, None, &tgt.box_source);
        push_num_cell(&mut xml, 5, row_num, &format!("{:.3}", tgt.grid_box.center[0]));
        push_num_cell(&mut xml, 6, row_num, &format!("{:.3}", tgt.grid_box.center[1]));
        push_num_cell(&mut xml, 7, row_num, &format!("{:.3}", tgt.grid_box.center[2]));
        push_num_cell(&mut xml, 8, row_num, &format!("{:.2}", tgt.grid_box.size[0]));
        push_num_cell(&mut xml, 9, row_num, &format!("{:.2}", tgt.grid_box.size[1]));
        push_num_cell(&mut xml, 10, row_num, &format!("{:.2}", tgt.grid_box.size[2]));
        push_num_cell(&mut xml, 11, row_num, &tgt.completed_ligands.to_string());
        push_num_cell(&mut xml, 12, row_num, &tgt.failed_ligands.to_string());
        push_num_cell(&mut xml, 13, row_num, &tgt.elapsed_ms.to_string());
        if let Some(err) = &tgt.error {
            push_inline_str_cell(&mut xml, 14, row_num, None, err);
        }
        xml.push_str("</row>");
    }
    xml.push_str("</sheetData></worksheet>");
    xml.into_bytes()
}

/// Exports a [`MultiProteinBatchReport`] as a 3-sheet OOXML `.xlsx` workbook without GPL crates.
pub fn export_multi_protein_xlsx(report: &MultiProteinBatchReport) -> Vec<u8> {
    let sheet1 = build_matrix_selectivity_sheet_xml(report);
    let sheet2 = build_matrix_flat_sheet_xml(report);
    let sheet3 = build_matrix_pockets_sheet_xml(report);
    let entries: [(&str, &[u8]); 8] = [
        ("[Content_Types].xml", CONTENT_TYPES_3_SHEETS_XML),
        ("_rels/.rels", ROOT_RELS_XML),
        ("xl/workbook.xml", WORKBOOK_MATRIX_3_SHEETS_XML),
        ("xl/_rels/workbook.xml.rels", WORKBOOK_RELS_3_SHEETS_XML),
        ("xl/styles.xml", STYLES_XML),
        ("xl/worksheets/sheet1.xml", &sheet1),
        ("xl/worksheets/sheet2.xml", &sheet2),
        ("xl/worksheets/sheet3.xml", &sheet3),
    ];
    write_zip_stored(&entries)
}

/// Exports a [`MultiProteinBatchReport`] as `(filename, mime_type, bytes)`.
pub fn export_multi_protein_report(
    report: &MultiProteinBatchReport,
    format: BatchExportFormat,
) -> Result<(String, String, Vec<u8>), CoreError> {
    match format {
        BatchExportFormat::Csv | BatchExportFormat::AffinityCsv => Ok((
            format!("{}_selectivity_matrix.csv", report.matrix_id),
            "text/csv; charset=utf-8".to_string(),
            export_multi_protein_csv(report),
        )),
        BatchExportFormat::Xlsx => Ok((
            format!("{}_selectivity_matrix.xlsx", report.matrix_id),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet".to_string(),
            export_multi_protein_xlsx(report),
        )),
    }
}

/// Exports a [`BatchDockingReport`] as `(filename, mime_type, bytes)`.
pub fn export_batch_report(
    report: &BatchDockingReport,
    format: BatchExportFormat,
) -> Result<(String, String, Vec<u8>), CoreError> {
    match format {
        BatchExportFormat::Csv => Ok((
            format!("{}_screening.csv", report.batch_id),
            "text/csv; charset=utf-8".to_string(),
            export_batch_csv(report),
        )),
        BatchExportFormat::AffinityCsv => Ok((
            format!("{}_affinity_screening.csv", report.batch_id),
            "text/csv; charset=utf-8".to_string(),
            export_batch_affinity_csv(report),
        )),
        BatchExportFormat::Xlsx => Ok((
            format!("{}_screening.xlsx", report.batch_id),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet".to_string(),
            export_batch_xlsx(report),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zip_archive::crc32_ieee;
    use kite_proto::{
        BatchJobStatus, DockingPoseRow, GridBox, KiteProfile, ScoreBreakdown, ScoringFunction,
    };

    fn sample_report() -> BatchDockingReport {
        BatchDockingReport {
            batch_id: "batch_0001_deadbeef".to_string(),
            complex_id: "2HYY".to_string(),
            status: BatchJobStatus::Completed,
            engine_mode: "kite-apex:apex".to_string(),
            profile: KiteProfile::Apex,
            scoring_function: ScoringFunction::ApexConsensus,
            grid_box: GridBox {
                center: [11.634, 22.470, 5.859],
                size: [22.854, 18.214, 16.635],
                padding_angstrom: 4.0,
            },
            ligand_centroid: [13.1, 22.5, 5.6],
            seed: 42,
            total_ligands: 2,
            completed_ligands: 1,
            failed_ligands: 1,
            elapsed_ms: 42,
            results: vec![
                BatchLigandResult {
                    rank: 1,
                    ligand_id: "LIG_1".to_string(),
                    ligand_name: "aspirin, \"USP\"\ngrade".to_string(),
                    source_file: "hits.sdf".to_string(),
                    format: LigandFormat::Sdf,
                    status: BatchItemStatus::Completed,
                    heavy_atom_count: 13,
                    rotatable_bonds: 3,
                    molecular_weight: 180.16,
                    best_cnn_score: Some(0.9142),
                    best_cnn_affinity_pk: Some(6.215),
                    best_native_score: Some(-8.45),
                    best_affinity_kcal: Some(-8.45),
                    best_ligand_efficiency: Some(0.65),
                    best_hbond_count: 2,
                    best_source_engine: "KITE3".to_string(),
                    pose_count: 1,
                    elapsed_ms: 21,
                    poses: vec![DockingPoseRow {
                        pose_id: 1,
                        affinity_kcal: -8.45,
                        rmsd_lb: 0.0,
                        rmsd_ub: 0.0,
                        ligand_efficiency: 0.65,
                        hbond_count: 2,
                        coords_centered: vec![0.0; 39],
                        source_engine: "KITE3".to_string(),
                        engine_rank: 1,
                        consensus_score: 0.9142,
                        cnn_score: Some(0.9142),
                        cnn_affinity_pk: Some(6.215),
                        native_score: Some(-8.45),
                        breakdown: Some(ScoreBreakdown {
                            vdw_kcal: -4.2,
                            hbond_kcal: -1.8,
                            hydrophobic_kcal: -1.9,
                            electrostatic_kcal: -0.4,
                            metal_kcal: 0.0,
                            chemplp_score: -28.0,
                            grid3d_score: -9.0,
                            torsion_penalty: 0.42,
                        }),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                BatchLigandResult {
                    rank: 2,
                    ligand_id: "LIG_2".to_string(),
                    ligand_name: "bad&<mol>".to_string(),
                    source_file: "hits.mol2".to_string(),
                    format: LigandFormat::Mol2,
                    status: BatchItemStatus::Failed,
                    heavy_atom_count: 0,
                    rotatable_bonds: 0,
                    molecular_weight: 0.0,
                    elapsed_ms: 1,
                    error: Some("Invalid, \"3D\" coords".to_string()),
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn crc32_ieee_matches_standard_check_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
    }

    #[test]
    fn csv_export_preserves_25_columns_and_rfc4180_quoting() {
        let report = sample_report();
        let csv_bytes = export_batch_csv(&report);
        let csv = std::str::from_utf8(&csv_bytes).expect("UTF-8 CSV");

        let first_line = csv.split("\r\n").next().expect("header line");
        let cols: Vec<&str> = first_line.split(',').collect();
        assert_eq!(cols.len(), 25);
        assert_eq!(cols, CSV_HEADERS);

        assert!(csv.contains("\"aspirin, \"\"USP\"\"\ngrade\""));
        assert!(csv.contains("\"Invalid, \"\"3D\"\" coords\""));
        assert!(csv.contains("0.9142"));
        assert!(csv.contains("6.215"));
        assert!(csv.contains("-8.450"));
        assert!(csv.contains("180.16"));
        assert!(csv.contains("0.420"));
    }

    #[test]
    fn xlsx_export_produces_valid_zip_with_crc32_and_7_ooxml_files() {
        let report = sample_report();
        let bytes = export_batch_xlsx(&report);

        assert!(bytes.starts_with(b"PK\x03\x04"));
        let eocd_pos = bytes
            .windows(4)
            .rposition(|w| w == b"PK\x05\x06")
            .expect("EOCD signature present");
        assert_eq!(bytes.len() - eocd_pos, 22);

        let total_entries = u16::from_le_bytes([bytes[eocd_pos + 10], bytes[eocd_pos + 11]]) as usize;
        let cd_size = u32::from_le_bytes(bytes[eocd_pos + 12..eocd_pos + 16].try_into().unwrap()) as usize;
        let cd_offset = u32::from_le_bytes(bytes[eocd_pos + 16..eocd_pos + 20].try_into().unwrap()) as usize;
        assert_eq!(total_entries, 7);
        assert_eq!(cd_offset + cd_size, eocd_pos);

        let mut cursor = cd_offset;
        let mut names = Vec::new();
        let mut sheet1_text = String::new();
        let mut sheet2_text = String::new();

        for _ in 0..total_entries {
            assert_eq!(&bytes[cursor..cursor + 4], b"PK\x01\x02");
            let crc_cd = u32::from_le_bytes(bytes[cursor + 16..cursor + 20].try_into().unwrap());
            let size_cd = u32::from_le_bytes(bytes[cursor + 24..cursor + 28].try_into().unwrap()) as usize;
            let name_len = u16::from_le_bytes(bytes[cursor + 28..cursor + 30].try_into().unwrap()) as usize;
            let local_off = u32::from_le_bytes(bytes[cursor + 42..cursor + 46].try_into().unwrap()) as usize;
            let name = std::str::from_utf8(&bytes[cursor + 46..cursor + 46 + name_len])
                .expect("UTF-8 filename")
                .to_string();
            cursor += 46 + name_len;

            assert_eq!(&bytes[local_off..local_off + 4], b"PK\x03\x04");
            let crc_lf = u32::from_le_bytes(bytes[local_off + 14..local_off + 18].try_into().unwrap());
            let size_lf = u32::from_le_bytes(bytes[local_off + 22..local_off + 26].try_into().unwrap()) as usize;
            let name_len_lf = u16::from_le_bytes(bytes[local_off + 26..local_off + 28].try_into().unwrap()) as usize;
            let extra_len_lf = u16::from_le_bytes(bytes[local_off + 28..local_off + 30].try_into().unwrap()) as usize;

            assert_eq!(crc_cd, crc_lf);
            assert_eq!(size_cd, size_lf);
            let data_start = local_off + 30 + name_len_lf + extra_len_lf;
            let payload = &bytes[data_start..data_start + size_lf];
            assert_eq!(crc32_ieee(payload), crc_cd, "CRC-32 mismatch for {name}");

            if name == "xl/worksheets/sheet1.xml" {
                sheet1_text = String::from_utf8(payload.to_vec()).expect("UTF-8 sheet1");
            } else if name == "xl/worksheets/sheet2.xml" {
                sheet2_text = String::from_utf8(payload.to_vec()).expect("UTF-8 sheet2");
            }
            names.push(name);
        }

        assert_eq!(
            names,
            vec![
                "[Content_Types].xml",
                "_rels/.rels",
                "xl/workbook.xml",
                "xl/_rels/workbook.xml.rels",
                "xl/styles.xml",
                "xl/worksheets/sheet1.xml",
                "xl/worksheets/sheet2.xml",
            ]
        );
        assert!(sheet1_text.contains("bad&amp;&lt;mol&gt;"));
        assert!(sheet1_text.contains("<v>-8.450</v>"));
        assert!(sheet2_text.contains("batch_0001_deadbeef"));
        assert!(sheet2_text.contains("2HYY"));
    }

    #[test]
    fn affinity_csv_and_three_sheet_xlsx_export_when_boltz2_enabled() {
        let mut report = sample_report();
        report.boltz2_affinity_enabled = true;
        report.boltz2_rescored_count = 1;
        report.boltz2_gpu_device = Some("NVIDIA GeForce RTX 4070".to_string());
        report.results[0].screening_rank = Some(1);
        report.results[0].boltz2_affinity_rank = Some(1);
        report.results[0].boltz2_hybrid_s_rank = Some(1.6425);
        report.results[0].boltz2_hybrid_pk = Some(7.421);
        report.results[0].boltz2_best_s_rank = Some(1.6102);
        report.results[0].boltz2_best_p_bind = Some(0.9854);
        report.results[0].boltz2_msa_source = Some("query_only_single_seq".to_string());
        report.results[0].poses[0].boltz2_affinity = Some(kite_proto::PoseAffinityMetrics {
            affinity_rank: 1,
            input_pose_rank: 1,
            s_rank: 1.6102,
            y_hat_log10_um: -1.421,
            est_pk: 7.421,
            p_bind: 0.9854,
            ..Default::default()
        });

        let (fname, mime, csv_bytes) =
            export_batch_report(&report, BatchExportFormat::AffinityCsv).expect("affinity CSV");
        assert!(fname.ends_with("_affinity_screening.csv"));
        assert_eq!(mime, "text/csv; charset=utf-8");
        let csv = std::str::from_utf8(&csv_bytes).expect("UTF-8 CSV");
        let lines: Vec<&str> = csv.split("\r\n").collect();
        let headers: Vec<&str> = lines[0].split(',').collect();
        assert_eq!(headers.len(), 33);
        assert_eq!(headers, AFFINITY_CSV_HEADERS);
        assert!(lines[1].contains("true,1,1.6425,7.421,1.6102,0.9854,-1.4210,query_only_single_seq"));

        let bytes = export_batch_xlsx(&report);
        let eocd_pos = bytes.windows(4).rposition(|w| w == b"PK\x05\x06").expect("EOCD");
        let total_entries = u16::from_le_bytes([bytes[eocd_pos + 10], bytes[eocd_pos + 11]]) as usize;
        let cd_offset = u32::from_le_bytes(bytes[eocd_pos + 16..eocd_pos + 20].try_into().unwrap()) as usize;
        assert_eq!(total_entries, 8);

        let mut cursor = cd_offset;
        let mut names = Vec::new();
        let mut sheet3_text = String::new();
        for _ in 0..total_entries {
            let crc_cd = u32::from_le_bytes(bytes[cursor + 16..cursor + 20].try_into().unwrap());
            let size_cd = u32::from_le_bytes(bytes[cursor + 24..cursor + 28].try_into().unwrap()) as usize;
            let name_len = u16::from_le_bytes(bytes[cursor + 28..cursor + 30].try_into().unwrap()) as usize;
            let local_off = u32::from_le_bytes(bytes[cursor + 42..cursor + 46].try_into().unwrap()) as usize;
            let name = std::str::from_utf8(&bytes[cursor + 46..cursor + 46 + name_len])
                .unwrap()
                .to_string();
            cursor += 46 + name_len;
            let name_len_lf = u16::from_le_bytes(bytes[local_off + 26..local_off + 28].try_into().unwrap()) as usize;
            let extra_len_lf = u16::from_le_bytes(bytes[local_off + 28..local_off + 30].try_into().unwrap()) as usize;
            let data_start = local_off + 30 + name_len_lf + extra_len_lf;
            let payload = &bytes[data_start..data_start + size_cd];
            assert_eq!(crate::zip_archive::crc32_ieee(payload), crc_cd);
            if name == "xl/worksheets/sheet3.xml" {
                sheet3_text = String::from_utf8(payload.to_vec()).unwrap();
            }
            names.push(name);
        }
        assert!(names.contains(&"xl/worksheets/sheet3.xml".to_string()));
        assert!(sheet3_text.contains("boltz2_hybrid_s_rank"));
        assert!(sheet3_text.contains("<v>1.6425</v>"));
    }

    #[test]
    fn multi_protein_csv_and_three_sheet_xlsx_export() {
        let report = kite_proto::MultiProteinBatchReport {
            matrix_id: "matrix_0001_abcd1234".to_string(),
            status: BatchJobStatus::Completed,
            engine_mode: "vina".to_string(),
            pipeline: kite_proto::ApexPipeline::AutoDockVina,
            profile: KiteProfile::Apex,
            scoring_function: ScoringFunction::Vinardo,
            seed: 42,
            total_targets: 2,
            completed_targets: 2,
            total_ligands: 1,
            total_pairs: 2,
            completed_pairs: 2,
            failed_pairs: 0,
            elapsed_ms: 420,
            targets: vec![
                kite_proto::MultiProteinTargetReport {
                    complex_id: "2HYY".to_string(),
                    title: "Human ABL1 Kinase".to_string(),
                    batch_id: "b_2hyy".to_string(),
                    status: BatchJobStatus::Completed,
                    grid_box: GridBox {
                        center: [12.0, 22.5, 5.5],
                        size: [20.0, 20.0, 20.0],
                        padding_angstrom: 4.0,
                    },
                    box_source: "auto_ligand".to_string(),
                    total_ligands: 1,
                    completed_ligands: 1,
                    failed_ligands: 0,
                    elapsed_ms: 200,
                    results: vec![BatchLigandResult {
                        rank: 1,
                        ligand_id: "lig_a".to_string(),
                        ligand_name: "Compound&Alpha".to_string(),
                        format: LigandFormat::Sdf,
                        status: BatchItemStatus::Completed,
                        best_affinity_kcal: Some(-9.85),
                        best_hbond_count: 3,
                        pose_count: 9,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                kite_proto::MultiProteinTargetReport {
                    complex_id: "3HTB".to_string(),
                    title: "T4 Lysozyme".to_string(),
                    batch_id: "b_3htb".to_string(),
                    status: BatchJobStatus::Completed,
                    grid_box: GridBox {
                        center: [24.0, 8.0, 14.0],
                        size: [18.0, 18.0, 18.0],
                        padding_angstrom: 4.0,
                    },
                    box_source: "custom".to_string(),
                    total_ligands: 1,
                    completed_ligands: 1,
                    failed_ligands: 0,
                    elapsed_ms: 220,
                    results: vec![BatchLigandResult {
                        rank: 1,
                        ligand_id: "lig_a".to_string(),
                        ligand_name: "Compound&Alpha".to_string(),
                        format: LigandFormat::Sdf,
                        status: BatchItemStatus::Completed,
                        best_affinity_kcal: Some(-7.25),
                        best_hbond_count: 1,
                        pose_count: 9,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ],
            matrix_rows: vec![kite_proto::MultiProteinMatrixRow {
                ligand_id: "lig_a".to_string(),
                ligand_name: "Compound&Alpha".to_string(),
                format: LigandFormat::Sdf,
                best_complex_id: Some("2HYY".to_string()),
                best_affinity_kcal: Some(-9.85),
                selectivity_delta_kcal: Some(2.60),
                scored_target_count: 2,
                total_target_count: 2,
                coverage_pct: 100.0,
                cells: vec![
                    kite_proto::MultiProteinMatrixCell {
                        complex_id: "2HYY".to_string(),
                        ligand_id: "lig_a".to_string(),
                        status: BatchItemStatus::Completed,
                        rank_in_target: 1,
                        best_affinity_kcal: Some(-9.85),
                        best_hbond_count: 3,
                        pose_count: 9,
                        ..Default::default()
                    },
                    kite_proto::MultiProteinMatrixCell {
                        complex_id: "3HTB".to_string(),
                        ligand_id: "lig_a".to_string(),
                        status: BatchItemStatus::Completed,
                        rank_in_target: 1,
                        best_affinity_kcal: Some(-7.25),
                        best_hbond_count: 1,
                        pose_count: 9,
                        ..Default::default()
                    },
                ],
            }],
            campaign_sha256: None,
            campaign_snapshot: None,
        };

        let (csv_name, csv_mime, csv_bytes) =
            export_multi_protein_report(&report, BatchExportFormat::Csv).expect("matrix CSV");
        assert!(csv_name.ends_with("_selectivity_matrix.csv"));
        assert_eq!(csv_mime, "text/csv; charset=utf-8");
        let csv_str = std::str::from_utf8(&csv_bytes).expect("UTF-8 CSV");
        let lines: Vec<&str> = csv_str.split("\r\n").filter(|l| !l.is_empty()).collect();
        assert_eq!(lines[0].split(',').count(), MULTI_PROTEIN_CSV_HEADERS.len());
        assert_eq!(lines.len(), 3); // header + 2 pairs
        assert!(lines[1].starts_with("2HYY,Human ABL1 Kinase,auto_ligand,12.00;22.50;5.50,20.00x20.00x20.00,1,lig_a,Compound&Alpha"));
        assert!(lines[2].starts_with("3HTB,T4 Lysozyme,custom,24.00;8.00;14.00,18.00x18.00x18.00,1,lig_a,Compound&Alpha"));

        let (xlsx_name, xlsx_mime, bytes) =
            export_multi_protein_report(&report, BatchExportFormat::Xlsx).expect("matrix XLSX");
        assert!(xlsx_name.ends_with("_selectivity_matrix.xlsx"));
        assert!(xlsx_mime.contains("spreadsheetml"));
        assert!(bytes.starts_with(b"PK\x03\x04"));
        let eocd_pos = bytes.windows(4).rposition(|w| w == b"PK\x05\x06").expect("EOCD");
        let total_entries = u16::from_le_bytes([bytes[eocd_pos + 10], bytes[eocd_pos + 11]]) as usize;
        let cd_offset = u32::from_le_bytes(bytes[eocd_pos + 16..eocd_pos + 20].try_into().unwrap()) as usize;
        assert_eq!(total_entries, 8);

        let mut cursor = cd_offset;
        let mut sheet1 = String::new();
        let mut sheet2 = String::new();
        let mut sheet3 = String::new();
        for _ in 0..total_entries {
            let crc_cd = u32::from_le_bytes(bytes[cursor + 16..cursor + 20].try_into().unwrap());
            let size_cd = u32::from_le_bytes(bytes[cursor + 24..cursor + 28].try_into().unwrap()) as usize;
            let name_len = u16::from_le_bytes(bytes[cursor + 28..cursor + 30].try_into().unwrap()) as usize;
            let local_off = u32::from_le_bytes(bytes[cursor + 42..cursor + 46].try_into().unwrap()) as usize;
            let name = std::str::from_utf8(&bytes[cursor + 46..cursor + 46 + name_len])
                .unwrap()
                .to_string();
            cursor += 46 + name_len;
            let name_len_lf = u16::from_le_bytes(bytes[local_off + 26..local_off + 28].try_into().unwrap()) as usize;
            let extra_len_lf = u16::from_le_bytes(bytes[local_off + 28..local_off + 30].try_into().unwrap()) as usize;
            let data_start = local_off + 30 + name_len_lf + extra_len_lf;
            let payload = &bytes[data_start..data_start + size_cd];
            assert_eq!(crate::zip_archive::crc32_ieee(payload), crc_cd);
            if name == "xl/worksheets/sheet1.xml" {
                sheet1 = String::from_utf8(payload.to_vec()).unwrap();
            } else if name == "xl/worksheets/sheet2.xml" {
                sheet2 = String::from_utf8(payload.to_vec()).unwrap();
            } else if name == "xl/worksheets/sheet3.xml" {
                sheet3 = String::from_utf8(payload.to_vec()).unwrap();
            }
        }
        assert!(sheet1.contains("Compound&amp;Alpha"));
        assert!(sheet1.contains("<v>-9.850</v>"));
        assert!(sheet1.contains("<v>2.600</v>"));
        assert!(sheet2.contains("3HTB"));
        assert!(sheet3.contains("auto_ligand"));
        assert!(sheet3.contains("custom"));
    }
}
