//! Tests for the unified terminal UI kit (`src/ui/term.rs`).

use std::fs::File;
use std::process::{Command, Stdio};

use lemmata::ui::term::{
    Align, Cell, ColorMode, Column, DASH, FAIL, MAX_WIDTH, PASS, Report, Table, Tone, Verdict,
    WARN, WarningBag, display_width, fail, fmt_bytes, fmt_cost_per_1k, fmt_cost_usd, fmt_count,
    fmt_ms, fmt_p_value, fmt_pct, fmt_pct_interval, fmt_pct_opt, fmt_pts_delta, fmt_pts_interval,
    fmt_score, fmt_score_delta, fmt_score_opt, fmt_secs, format_error, paint, pass, render_next,
    render_next_width, render_warnings, sanitize, status_line, strip_ansi, verdict_line, warn,
};

/// Returns `true` if `s` contains any emoji or decorative pictogram outside the
/// three permitted terminal symbols (`✓`, `✗`, `!`).
fn contains_emoji(s: &str) -> bool {
    s.chars().any(|c| {
        if c == '✓' || c == '✗' || c == '!' {
            return false;
        }
        let cp = c as u32;
        matches!(
            cp,
            0x1F300..=0x1FAFF
            | 0x1F000..=0x1F2FF
            | 0x2600..=0x26FF
            | 0x2700..=0x27BF
            | 0xFE0F
            | 0x200D
        )
    })
}

/// Returns `true` if `s` contains any box-drawing or frame border character.
fn contains_table_frame(s: &str) -> bool {
    s.chars().any(|c| {
        let cp = c as u32;
        (0x2500..=0x257F).contains(&cp) || c == '|'
    })
}

fn sample_compare_report() -> Report {
    let mut table = Table::new([
        Column::left("Question"),
        Column::right("Base"),
        Column::right("New"),
        Column::right("Change"),
        Column::right("95 % interval"),
    ]);
    table
        .row([
            "All answers".to_string(),
            fmt_pct(0.450),
            fmt_pct(0.794),
            fmt_pts_delta(0.344),
            fmt_pts_interval(0.247, 0.459),
        ])
        .row([
            "needs_human".to_string(),
            fmt_pct(0.635),
            fmt_pct(0.968),
            fmt_pts_delta(0.333),
            fmt_pts_interval(0.241, 0.429),
        ])
        .row([
            "urgency".to_string(),
            fmt_pct(0.317),
            fmt_pct(0.714),
            fmt_pts_delta(0.397),
            fmt_pts_interval(0.306, 0.492),
        ])
        .row([
            "department".to_string(),
            fmt_pct(0.397),
            fmt_pct(0.698),
            fmt_pts_delta(0.302),
            fmt_pts_interval(0.072, 0.533),
        ]);

    let mut report = Report::verdict(
        Verdict::Pass,
        "PROMOTE",
        "Use the new model: 79.4 % right vs 45.0 % base (+34.4 pts).",
    )
    .table(table)
    .note("Both models calibrated on splits/cal.jsonl (47 items). 21 independent groups.")
    .note("71 fixed, 6 broken, 79 right in both, 33 wrong in both. 0 leaked rows.")
    .next_cmd(
        "lemmata compare --paired --base multilingual --candidate runs/ft/artifacts --split-dir splits --schema schema.json --html-out compare.html",
    )
    .next_cmd("lemmata serve -c multilingual --adapter runs/ft/artifacts --schema schema.json");

    for q in ["department", "needs_human", "urgency"] {
        report = report.warning_group(
            "conformal_small_cal",
            "Prediction sets of {n} questions are not reliable: cal has 16 groups, and 19 are needed for 95 % coverage. Run with --verbose to see each question.",
            format!("{q}: cal has 16 groups, and 19 are needed for 95 % coverage."),
        );
    }
    report
}

// ============================================================================
// 1. Plain text under NO_COLOR=1 and when piped / redirected to a file
// ============================================================================

/// Helper executed as a child process by `plain_text_when_piped_redirected_and_no_color`.
#[test]
fn subprocess_emit_report_for_tty_and_no_color_check() {
    let Ok(mode) = std::env::var("LEMMATA_TERM_SUBPROC") else {
        return;
    };
    match mode.as_str() {
        "emit" => {
            let report = sample_compare_report();
            report.print().expect("report.print() must succeed");
        }
        "check_env" => {
            let no_color = ColorMode::no_color_env();
            let tty_allowed = ColorMode::Auto.resolve(true, no_color, false);
            println!("no_color={no_color} tty_allowed={tty_allowed}");
        }
        other => panic!("unexpected LEMMATA_TERM_SUBPROC={other}"),
    }
}

#[test]
fn plain_text_when_piped_redirected_and_no_color() {
    let exe = std::env::current_exe().expect("test binary path");

    // (a) Real OS pipe (non-TTY stdout & stderr) with NO_COLOR unset: zero ANSI escapes.
    let piped = Command::new(&exe)
        .args([
            "--exact",
            "subprocess_emit_report_for_tty_and_no_color_check",
            "--nocapture",
        ])
        .env("LEMMATA_TERM_SUBPROC", "emit")
        .env_remove("NO_COLOR")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn piped child");
    assert!(piped.status.success(), "piped child failed: {piped:?}");
    let out = String::from_utf8(piped.stdout).expect("utf8 stdout");
    let err = String::from_utf8(piped.stderr).expect("utf8 stderr");
    assert!(
        !out.contains("\x1b[") && !out.contains('\x1b'),
        "piped stdout must contain zero ANSI escapes:\n{out}"
    );
    assert!(
        !err.contains("\x1b[") && !err.contains('\x1b'),
        "piped stderr must contain zero ANSI escapes:\n{err}"
    );
    // Stream separation: results & Next: on stdout, warnings on stderr.
    assert!(out.contains("✓ PROMOTE"), "stdout missing headline:\n{out}");
    assert!(out.contains("All answers"), "stdout missing table:\n{out}");
    assert!(out.contains("Next:"), "stdout missing Next:\n{out}");
    assert!(
        !out.contains("Prediction sets of 3 questions"),
        "warnings must stay off stdout:\n{out}"
    );
    assert!(
        err.contains("! Prediction sets of 3 questions"),
        "stderr missing grouped warning:\n{err}"
    );

    // (b) Real file redirection for stdout & stderr: zero ANSI escapes.
    let tmp = std::env::temp_dir().join(format!(
        "lemmata_term_ui_file_{}_{}",
        std::process::id(),
        "redir"
    ));
    let out_path = tmp.with_extension("out");
    let err_path = tmp.with_extension("err");
    let out_file = File::create(&out_path).expect("create stdout file");
    let err_file = File::create(&err_path).expect("create stderr file");
    let status = Command::new(&exe)
        .args([
            "--exact",
            "subprocess_emit_report_for_tty_and_no_color_check",
            "--nocapture",
        ])
        .env("LEMMATA_TERM_SUBPROC", "emit")
        .env_remove("NO_COLOR")
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file))
        .status()
        .expect("spawn file-redirected child");
    assert!(status.success());
    let file_out = std::fs::read_to_string(&out_path).expect("read stdout file");
    let file_err = std::fs::read_to_string(&err_path).expect("read stderr file");
    let _ = std::fs::remove_file(&out_path);
    let _ = std::fs::remove_file(&err_path);
    assert!(
        !file_out.contains('\x1b'),
        "file-redirected stdout must contain zero ANSI escapes:\n{file_out}"
    );
    assert!(
        !file_err.contains('\x1b'),
        "file-redirected stderr must contain zero ANSI escapes:\n{file_err}"
    );
    assert!(file_out.contains("✓ PROMOTE"));
    assert!(file_err.contains("! Prediction sets of 3 questions"));

    // (c) NO_COLOR=1 disables colour even when is_tty=true, and output has zero ANSI escapes.
    let no_color_out = Command::new(&exe)
        .args([
            "--exact",
            "subprocess_emit_report_for_tty_and_no_color_check",
            "--nocapture",
        ])
        .env("LEMMATA_TERM_SUBPROC", "check_env")
        .env("NO_COLOR", "1")
        .output()
        .expect("spawn NO_COLOR=1 child");
    assert!(no_color_out.status.success());
    let text = String::from_utf8(no_color_out.stdout).expect("utf8");
    assert!(
        text.contains("no_color=true tty_allowed=false"),
        "NO_COLOR=1 must disable colour even on a TTY: {text}"
    );

    // (d) Empty NO_COLOR="" does not trigger no_color per no-color.org.
    let empty_no_color = Command::new(&exe)
        .args([
            "--exact",
            "subprocess_emit_report_for_tty_and_no_color_check",
            "--nocapture",
        ])
        .env("LEMMATA_TERM_SUBPROC", "check_env")
        .env("NO_COLOR", "")
        .output()
        .expect("spawn NO_COLOR='' child");
    assert!(empty_no_color.status.success());
    let text = String::from_utf8(empty_no_color.stdout).expect("utf8");
    assert!(
        text.contains("no_color=false tty_allowed=true"),
        "empty NO_COLOR must not disable colour on a TTY: {text}"
    );

    // (e) NO_COLOR=1 with emit produces 100% plain text on both streams.
    let no_color_emit = Command::new(&exe)
        .args([
            "--exact",
            "subprocess_emit_report_for_tty_and_no_color_check",
            "--nocapture",
        ])
        .env("LEMMATA_TERM_SUBPROC", "emit")
        .env("NO_COLOR", "1")
        .output()
        .expect("spawn NO_COLOR=1 emit child");
    assert!(no_color_emit.status.success());
    let nc_out = String::from_utf8(no_color_emit.stdout).expect("utf8");
    let nc_err = String::from_utf8(no_color_emit.stderr).expect("utf8");
    assert!(!nc_out.contains("\x1b[") && !nc_err.contains("\x1b["));

    // (f) Deterministic ColorMode::Never vs ColorMode::Always checks.
    let report = sample_compare_report();
    let plain = report.render(ColorMode::Never);
    let styled = report.render(ColorMode::Always);
    assert!(!plain.contains('\x1b'));
    assert!(styled.contains("\x1b[32m✓ PROMOTE\x1b[0m"));
    assert!(styled.contains("\x1b[2mQuestion"));
    assert!(styled.contains("\x1b[33m!\x1b[0m"));
    assert_eq!(strip_ansi(&styled), plain);
}

// ============================================================================
// 2. Colour discipline: ONLY green, red, yellow, dim (NEVER coloured headers!)
// ============================================================================

#[test]
fn ansi_codes_limited_to_pass_fail_warn_and_dim_only() {
    let mut table = Table::new([
        Column::left("Finding"),
        Column::right("Rows"),
        Column::left("Status"),
        Column::left("Action"),
    ]);
    table
        .row([
            Cell::text("Label typos"),
            Cell::text("4"),
            Cell::status(Verdict::Pass, "fixed"),
            Cell::text("normalized"),
        ])
        .row([
            Cell::text("Exact duplicate"),
            Cell::text("1"),
            Cell::status(Verdict::Warn, "kept"),
            Cell::text("grouped by split"),
        ])
        .row([
            Cell::text("Corrupt record"),
            Cell::text("2"),
            Cell::status(Verdict::Fail, "dropped"),
            Cell::dim("see log"),
        ]);

    let rendered = table.render(ColorMode::Always);
    let lines: Vec<&str> = rendered.lines().collect();
    // Header must be dimmed ONLY (\x1b[2m), never hue-coloured.
    assert!(lines[0].contains("\x1b[2m"));
    assert!(!lines[0].contains("\x1b[36m"));
    assert!(!lines[0].contains("\x1b[32m"));
    assert!(!lines[0].contains("\x1b[1m"));

    // Scan every ANSI CSI sequence emitted across all helpers.
    let combined = [
        rendered,
        pass("ok", ColorMode::Always),
        fail("bad", ColorMode::Always),
        warn("careful", ColorMode::Always),
        verdict_line(Verdict::Pass, "PROMOTE", "ship it", ColorMode::Always),
        verdict_line(Verdict::Fail, "REGRESSED", "hold", ColorMode::Always),
        verdict_line(Verdict::Warn, "CHECK", "review", ColorMode::Always),
        format_error(
            "Missing model",
            "Not found",
            &["lemmata models download english"],
            ColorMode::Always,
        ),
        render_next(&["lemmata eval -c multilingual"], ColorMode::Always),
        paint("quiet", Tone::Dim, ColorMode::Always),
    ]
    .join("\n");

    let allowed = ["\x1b[0m", "\x1b[2m", "\x1b[31m", "\x1b[32m", "\x1b[33m"];
    let mut rest = combined.as_str();
    while let Some(pos) = rest.find('\x1b') {
        rest = &rest[pos..];
        let end = rest
            .find('m')
            .expect("every ANSI sequence must end with 'm'");
        let seq = &rest[..=end];
        assert!(
            allowed.contains(&seq),
            "disallowed ANSI sequence {seq:?} in output"
        );
        rest = &rest[end + 1..];
    }
}

// ============================================================================
// 3. Strict <= 80-column guarantee across extreme / Unicode / CJK / RTL tables
// ============================================================================

fn assert_table_under_80(table: &Table, label: &str) {
    for mode in [ColorMode::Never, ColorMode::Always] {
        let rendered = table.render(mode);
        assert!(
            !contains_table_frame(&rendered),
            "{label}: frameless table must not contain borders/pipes:\n{rendered}"
        );
        for (idx, line) in rendered.lines().enumerate() {
            let w = display_width(line);
            assert!(
                w <= MAX_WIDTH,
                "{label} ({mode:?}) line {idx} exceeded {MAX_WIDTH} cols (width={w}):\n{line}"
            );
            let stripped = strip_ansi(line);
            assert!(
                !stripped.ends_with(' '),
                "{label} ({mode:?}) line {idx} has trailing whitespace: {stripped:?}"
            );
        }
    }
}

#[test]
fn tables_never_exceed_80_columns_on_pathological_inputs() {
    // 1. Huge model names and long filesystem paths.
    let mut models = Table::new([
        Column::left("Model").truncate_middle(),
        Column::right("Params"),
        Column::right("Size"),
        Column::right("Ctx"),
        Column::left("Path").truncate_middle(),
        Column::left("State"),
    ]);
    models
        .row([
            Cell::text("hf:organization-with-a-very-long-name/SuperMegaUltraDecisionClassifier-v3-bf16-experimental"),
            Cell::text("8.5B"),
            Cell::text(fmt_bytes(16_979_143_792)),
            Cell::text("128k"),
            Cell::text("/home/user/very/deeply/nested/workspace/models/cache/hf/SuperMegaUltraDecisionClassifier/model.safetensors"),
            Cell::status(Verdict::Pass, "local"),
        ])
        .row([
            Cell::text("multilingual"),
            Cell::text("322M"),
            Cell::text(fmt_bytes(643_825_664)),
            Cell::text("1024"),
            Cell::text("/var/lib/lemmata/models/multilingual"),
            Cell::text(DASH),
        ]);
    assert_table_under_80(&models, "huge_model_and_path");
    // Numeric columns stay readable and untruncated while text shrinks.
    let plain_models = models.render(ColorMode::Never);
    assert!(plain_models.contains("15.8 GB"));
    assert!(plain_models.contains("614 MB"));
    assert!(plain_models.contains('…'));

    // 2. 77-char and 120-char labels across multiple columns.
    let label_77 = "a".repeat(77);
    let label_120 = "category_segment_".repeat(8);
    let mut long_labels = Table::new([
        Column::left("Question"),
        Column::right("Accuracy"),
        Column::right("95 % interval"),
        Column::right("Macro-F1"),
        Column::right("NLL"),
        Column::right("ECE"),
    ]);
    long_labels
        .row([
            label_77,
            fmt_pct(0.794),
            fmt_pct_interval(0.722, 0.858),
            fmt_score(0.790),
            fmt_score(0.456),
            fmt_score(0.039),
        ])
        .row([
            label_120,
            fmt_pct(0.968),
            fmt_pct_interval(0.922, 1.0),
            fmt_score(0.968),
            fmt_score(0.129),
            fmt_score(0.020),
        ]);
    assert_table_under_80(&long_labels, "long_labels");
    let plain_ll = long_labels.render(ColorMode::Never);
    assert!(plain_ll.contains("79.4 %"));
    assert!(plain_ll.contains("0.790"));

    // 3. CJK double-width characters + combining accents + RTL Arabic & Hebrew.
    let mut unicode = Table::new([
        Column::left("質問 / Label"),
        Column::left("説明 / Description"),
        Column::right("Acc"),
        Column::right("F1"),
        Column::left("Status"),
    ]);
    unicode
        .row([
            Cell::text("カスタマーサポート緊急度分類ラベル非常に長い名前テスト"),
            Cell::text("日本語の長い説明文が八十桁を超える場合でも綺麗に省略されることを確認する"),
            Cell::text(fmt_pct(0.885)),
            Cell::text(fmt_score(0.871)),
            Cell::status(Verdict::Pass, "ok"),
        ])
        .row([
            Cell::text("تذكرة_دعم_فني_عاجلة_جدا_للتحقق_من_العرض_الأقصى_في_الجدول"),
            Cell::text("פניית תמיכה דחופה עם טקסט ארוך מאוד בעברית ובערבית لبريد إلكتروني"),
            Cell::text(fmt_pct(0.912)),
            Cell::text(fmt_score(0.905)),
            Cell::status(Verdict::Warn, "check"),
        ])
        .row([
            Cell::text(format!("re\u{0301}sume\u{0301}_{}", "e\u{0301}".repeat(60))),
            Cell::text("NFD combining marks should have zero extra width"),
            Cell::text(fmt_pct(1.0)),
            Cell::text(fmt_score(1.0)),
            Cell::status(Verdict::Pass, "fixed"),
        ]);
    assert_table_under_80(&unicode, "unicode_cjk_rtl");

    // 4. Single giant column (200 chars).
    let mut single = Table::new([Column::left("File")]);
    single.row(["x".repeat(200)]);
    assert_table_under_80(&single, "single_giant_column");

    // 5. All-numeric wide table exceeding 80 cols.
    let mut numeric_wide = Table::new([
        Column::right("Metric Alpha One"),
        Column::right("Metric Beta Two"),
        Column::right("Metric Gamma Three"),
        Column::right("Metric Delta Four"),
        Column::right("Metric Epsilon Five"),
        Column::right("Metric Zeta Six"),
    ]);
    numeric_wide.row([
        "123,456,789.0",
        "987,654,321.0",
        "111,222,333.0",
        "444,555,666.0",
        "777,888,999.0",
        "000,111,222.0",
    ]);
    assert_table_under_80(&numeric_wide, "all_numeric_wide");

    // 6. Extreme column count (50 columns).
    let cols: Vec<Column> = (0..50).map(|i| Column::right(format!("C{i}"))).collect();
    let mut extreme = Table::new(cols);
    extreme.row((0..50).map(|i| format!("{i}")));
    assert_table_under_80(&extreme, "fifty_columns");

    // 7. Empty table and short/long row lengths never panic.
    let empty = Table::new(Vec::<Column>::new());
    assert_eq!(empty.render(ColorMode::Never), "");
    let mut uneven = Table::new([Column::left("A"), Column::right("B"), Column::right("C")]);
    uneven.row(["only_one"]);
    uneven.row(["one", "two", "three", "ignored_four"]);
    assert_table_under_80(&uneven, "uneven_rows");
}

// ============================================================================
// 4. Mockup fidelity checks (matches design/cli/*.txt)
// ============================================================================

#[test]
fn compare_and_verify_tables_match_approved_cli_mockups() {
    let mut verify = Table::new([
        Column::left("Question"),
        Column::left("Type"),
        Column::right("Rows"),
        Column::right("Imbalance"),
        Column::right("Entropy"),
        Column::right("Room (tok)"),
        Column::right("Truncated"),
    ]);
    verify
        .row([
            "department",
            "choice",
            "315",
            "1.1:1",
            "0.999",
            "442",
            "0.0 %",
        ])
        .row([
            "needs_human",
            "noul",
            "315",
            "1.3:1",
            "0.987",
            "475",
            "0.0 %",
        ])
        .row(["urgency", "score", "315", "1.1:1", "1.000", "467", "0.0 %"]);

    let expected_verify = [
        "  Question      Type     Rows   Imbalance   Entropy   Room (tok)   Truncated",
        "  department    choice    315       1.1:1     0.999          442       0.0 %",
        "  needs_human   noul      315       1.3:1     0.987          475       0.0 %",
        "  urgency       score     315       1.1:1     1.000          467       0.0 %",
    ]
    .join("\n");
    assert_eq!(verify.render(ColorMode::Never), expected_verify);

    let compare = sample_compare_report().render(ColorMode::Never);
    assert!(
        compare.starts_with(
            "✓ PROMOTE  Use the new model: 79.4 % right vs 45.0 % base (+34.4 pts).\n\n"
        )
    );
    assert!(
        compare.contains("  Question        Base      New      Change        95 % interval\n"),
        "unexpected compare header:\n{compare}"
    );
    assert!(
        compare.contains("  All answers   45.0 %   79.4 %   +34.4 pts   +24.7 to +45.9 pts\n"),
        "unexpected All answers row:\n{compare}"
    );
    assert!(
        compare.contains("  department    39.7 %   69.8 %   +30.2 pts    +7.2 to +53.3 pts\n"),
        "unexpected department row:\n{compare}"
    );
    for line in compare.lines() {
        assert!(
            display_width(line) <= MAX_WIDTH,
            "compare report line exceeded {MAX_WIDTH} cols (width={}):\n{line}",
            display_width(line)
        );
    }
}

// ============================================================================
// 5. Shared number formatters
// ============================================================================

#[test]
fn number_formatters_match_spec_and_handle_edge_values() {
    // Percentages & intervals
    assert_eq!(fmt_pct(0.794), "79.4 %");
    assert_eq!(fmt_pct(1.0), "100.0 %");
    assert_eq!(fmt_pct(0.0), "0.0 %");
    assert_eq!(fmt_pct(-0.0001), "0.0 %");
    assert_eq!(fmt_pct(f64::NAN), DASH);
    assert_eq!(fmt_pct(f64::INFINITY), DASH);
    assert_eq!(fmt_pct_opt(Some(0.45)), "45.0 %");
    assert_eq!(fmt_pct_opt(None), DASH);
    assert_eq!(fmt_pct_interval(0.722, 0.858), "72.2 to 85.8 %");
    assert_eq!(fmt_pct_interval(f64::NAN, 0.8), DASH);

    // Points delta & interval
    assert_eq!(fmt_pts_delta(0.344), "+34.4 pts");
    assert_eq!(fmt_pts_delta(-0.012), "-1.2 pts");
    assert_eq!(fmt_pts_delta(-0.0001), "+0.0 pts");
    assert_eq!(fmt_pts_delta(f64::NAN), DASH);
    assert_eq!(fmt_pts_interval(0.247, 0.459), "+24.7 to +45.9 pts");
    assert_eq!(fmt_pts_interval(0.072, 0.533), "+7.2 to +53.3 pts");
    assert_eq!(fmt_pts_interval(-0.021, 0.045), "-2.1 to +4.5 pts");

    // 3-decimal scores & deltas
    assert_eq!(fmt_score(0.79), "0.790");
    assert_eq!(fmt_score(0.039), "0.039");
    assert_eq!(fmt_score(-0.0001), "0.000");
    assert_eq!(fmt_score(f64::NEG_INFINITY), DASH);
    assert_eq!(fmt_score_opt(Some(0.456)), "0.456");
    assert_eq!(fmt_score_opt(None), DASH);
    assert_eq!(fmt_score_delta(0.364), "+0.364");
    assert_eq!(fmt_score_delta(-0.979), "-0.979");

    // p-values
    assert_eq!(fmt_p_value(0.0), "< 0.001");
    assert_eq!(fmt_p_value(0.0002), "< 0.001");
    assert_eq!(fmt_p_value(0.001), "0.001");
    assert_eq!(fmt_p_value(0.184), "0.184");
    assert_eq!(fmt_p_value(1.0), "1.000");
    assert_eq!(fmt_p_value(-0.1), DASH);
    assert_eq!(fmt_p_value(f64::NAN), DASH);

    // Latency & durations
    assert_eq!(fmt_ms(28.1), "28.1 ms");
    assert_eq!(fmt_ms(5.3), "5.3 ms");
    assert_eq!(fmt_ms(-1.0), DASH);
    assert_eq!(fmt_secs(1.4), "1.4 s");
    assert_eq!(fmt_secs(35.0), "35 s");
    assert_eq!(fmt_secs(252.0), "4m 12s");
    assert_eq!(fmt_secs(3900.0), "1h 05m");

    // Bytes (binary powers of 1024, space before unit)
    assert_eq!(fmt_bytes(0), "0 B");
    assert_eq!(fmt_bytes(512), "512 B");
    assert_eq!(fmt_bytes(1536), "1.5 KB");
    assert_eq!(fmt_bytes(598_635_032), "571 MB");
    assert_eq!(fmt_bytes(643_825_664), "614 MB");
    assert_eq!(fmt_bytes(1_610_612_736), "1.5 GB");
    assert_eq!(fmt_bytes(16_979_143_792), "15.8 GB");
    assert_eq!(fmt_bytes(1_073_700_000), "1.0 GB");

    // Costs & counts
    assert_eq!(fmt_cost_usd(0.0), "$0.00");
    assert_eq!(fmt_cost_usd(0.006), "$0.006");
    assert_eq!(fmt_cost_usd(0.01), "$0.01");
    assert_eq!(fmt_cost_usd(0.64), "$0.64");
    assert_eq!(fmt_cost_usd(1.6), "$1.60");
    assert_eq!(fmt_cost_usd(1250.5), "$1,250.50");
    assert_eq!(fmt_cost_usd(f64::NAN), DASH);
    assert_eq!(fmt_cost_per_1k(0.0), "$0.00");
    assert_eq!(fmt_cost_per_1k(0.0078), "0.78 ¢");
    assert_eq!(fmt_cost_per_1k(0.64), "$0.64");

    // Extreme / overflow float guards
    assert_eq!(fmt_pct(f64::MAX), DASH);
    assert_eq!(fmt_pts_delta(f64::MAX), DASH);
    assert_eq!(fmt_pts_interval(0.1, f64::MAX), DASH);
    assert_eq!(fmt_pct_interval(0.1, f64::MAX), DASH);
    assert_eq!(fmt_cost_usd(-0.0001), "$0.00");
    assert_eq!(fmt_cost_usd(0.0001), "< $0.001");
    assert_eq!(fmt_cost_per_1k(0.00001), "< 0.01 ¢");
    assert_eq!(fmt_secs(f64::MAX), DASH);

    assert_eq!(fmt_count(0), "0");
    assert_eq!(fmt_count(315), "315");
    assert_eq!(fmt_count(1024), "1,024");
    assert_eq!(fmt_count(11_095), "11,095");
    assert_eq!(fmt_count(2_200_000), "2,200,000");
}

// ============================================================================
// 6. Warning grouping (verbose=false collapses with count; verbose=true lists all)
// ============================================================================

#[test]
fn warning_grouping_collapses_when_concise_and_expands_when_verbose() {
    // Exact duplicates
    let dupes = [
        "Calibration split has 47 items (< 100 recommended).",
        "Calibration split has 47 items (< 100 recommended).",
        "Calibration split has 47 items (< 100 recommended).",
        "Unlabelled row skipped.",
    ];
    let concise = render_warnings(&dupes, false, ColorMode::Never);
    assert_eq!(
        concise.matches("! ").count(),
        2,
        "expected 2 collapsed warnings:\n{concise}"
    );
    assert!(concise.contains("3 occurrences"));
    assert!(concise.contains("--verbose"));
    assert!(concise.contains("! Unlabelled row skipped."));

    let expanded = render_warnings(&dupes, true, ColorMode::Never);
    assert_eq!(
        expanded.matches("! ").count(),
        4,
        "verbose=true must list every warning:\n{expanded}"
    );
    assert!(!expanded.contains("occurrences"));

    // Template-grouped warnings (e.g. per-question conformal reliability)
    let mut bag = WarningBag::new();
    for q in ["department", "needs_human", "urgency"] {
        bag.push_group(
            "conformal",
            "Prediction sets of {n} questions are not reliable: cal has 16 groups, and 19 are needed for 95 % coverage.",
            format!("{q}: cal has 16 groups, and 19 are needed for 95 % coverage."),
        );
    }
    bag.push_group(
        "single_only",
        "{n} questions have empty labels.",
        "billing: has empty labels.",
    );
    assert_eq!(bag.len(), 4);
    assert_eq!(bag.group_count(), 2);

    let grouped = bag.render(false, ColorMode::Never);
    assert_eq!(grouped.matches("! ").count(), 2);
    assert!(grouped.contains("Prediction sets of 3 questions are not reliable"));
    assert!(grouped.contains("--verbose"));
    // Single-item group renders its specific detail directly (no "1 questions").
    assert!(grouped.contains("! billing: has empty labels."));
    assert!(!grouped.contains("1 questions"));

    let verbose = bag.render(true, ColorMode::Never);
    assert_eq!(verbose.matches("! ").count(), 4);
    assert!(verbose.contains("! department: cal has 16 groups"));
    assert!(verbose.contains("! needs_human: cal has 16 groups"));
    assert!(verbose.contains("! urgency: cal has 16 groups"));
    assert!(verbose.contains("! billing: has empty labels."));

    for text in [&concise, &expanded, &grouped, &verbose] {
        for line in text.lines() {
            assert!(
                display_width(line) <= MAX_WIDTH,
                "warning line exceeded {MAX_WIDTH} cols:\n{line}"
            );
        }
    }
}

// ============================================================================
// 7. Actionable errors and Next: footer
// ============================================================================

#[test]
fn actionable_error_and_next_footer_match_design_spec() {
    let err = format_error(
        "Model \"english\" is not installed locally.",
        "~/.cache/lemmata/models/english/model.safetensors was not found, and lemmata eval never downloads model weights automatically.",
        &[
            "lemmata models download english",
            "lemmata eval -c english --file splits/test.jsonl --schema schema.json",
        ],
        ColorMode::Never,
    );
    assert!(err.starts_with("✗ Model \"english\" is not installed locally.\n\n  Why: "));
    assert!(
        err.contains("\n\nNext:\n  lemmata models download english\n  lemmata eval -c english")
    );
    for line in err.lines() {
        assert!(
            display_width(line) <= MAX_WIDTH,
            "error line exceeded {MAX_WIDTH} cols (w={}):\n{line}",
            display_width(line)
        );
    }

    // Shell wrapping keeps quoted arguments intact.
    let next = render_next(
        &[
            "lemmata explain -c multilingual --adapter runs/ft/artifacts --schema schema.json \"Production is down and customers are calling.\"",
            "lemmata serve -c multilingual --adapter runs/ft/artifacts --schema schema.json",
        ],
        ColorMode::Never,
    );
    assert!(next.contains("\"Production is down and customers are calling.\""));
    assert!(next.contains(" \\\n    --schema"));
    for line in next.lines() {
        assert!(
            display_width(line) <= MAX_WIDTH,
            "Next line exceeded {MAX_WIDTH} cols (w={}):\n{line}",
            display_width(line)
        );
    }

    // Empty commands produce empty string.
    assert_eq!(render_next::<&str>(&[], ColorMode::Never), "");
}

// ============================================================================
// 8. Hostile terminal escapes, OSC, C0/C1 controls, and BiDi overrides
// ============================================================================

#[test]
fn hostile_escape_and_control_sequences_are_stripped_everywhere() {
    let evil_csi = "\x1b[31m\x1b[2J\x1b[Hinjected\x1b[0m";
    let evil_osc = "\x1b]0;pwned-window\x07\x1b]8;;https://evil.example\x1b\\click\x1b]8;;\x1b\\";
    let evil_dcs = "\x1bP+q544e\x1b\\payload";
    let evil_bidi = "safe\u{202e}gnirts\u{2066}hidden\u{0000}\u{0007}\u{009b}31m\r\nnewline";

    let mut table = Table::new([Column::left(evil_csi), Column::right(evil_osc)]);
    table.row([Cell::text(evil_dcs), Cell::pass(evil_bidi)]);

    let report = Report::verdict(Verdict::Warn, evil_csi, evil_osc)
        .table(table)
        .note(evil_bidi)
        .warning(evil_csi)
        .warning(evil_osc)
        .warning_group("g", format!("{{n}} {evil_dcs}"), evil_bidi)
        .next_cmd(format!("lemmata eval --file {evil_csi}"));

    let plain = report.render(ColorMode::Never);
    let err = format_error(evil_csi, evil_osc, &[evil_bidi], ColorMode::Never);

    for (name, output) in [("report", &plain), ("error", &err)] {
        assert!(
            !output.contains('\x1b'),
            "{name} leaked ESC sequence:\n{output:?}"
        );
        assert!(
            !output.contains("pwned-window"),
            "{name} leaked OSC window title payload:\n{output:?}"
        );
        assert!(
            !output.contains("https://evil.example"),
            "{name} leaked OSC hyperlink payload:\n{output:?}"
        );
        assert!(
            !output.contains("544e"),
            "{name} leaked DCS payload:\n{output:?}"
        );
        assert!(
            !output
                .chars()
                .any(|c| matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')),
            "{name} leaked BiDi override:\n{output:?}"
        );
        assert!(
            !output.chars().any(|c| c.is_control() && c != '\n'),
            "{name} leaked control char:\n{output:?}"
        );
    }

    // Identical warnings differing only by hostile ANSI codes collapse as equal.
    let dedup = render_warnings(&["\x1b[31msame\x1b[0m", "same"], false, ColorMode::Never);
    assert_eq!(dedup.matches("! ").count(), 1);
    assert!(dedup.contains("2 occurrences"));

    // Sanitize preserves legitimate text.
    assert_eq!(sanitize(evil_csi), "injected");
}

// ============================================================================
// 9. Zero emoji anywhere in src/ui/term.rs output or source
// ============================================================================

#[test]
fn zero_emoji_in_term_output_and_symbols() {
    assert_eq!(PASS, "✓");
    assert_eq!(FAIL, "✗");
    assert_eq!(WARN, "!");
    assert!(!contains_emoji(PASS));
    assert!(!contains_emoji(FAIL));
    assert!(!contains_emoji(WARN));

    let outputs = [
        sample_compare_report().render(ColorMode::Never),
        sample_compare_report().render(ColorMode::Always),
        status_line(Verdict::Pass, "done", ColorMode::Always),
        status_line(Verdict::Fail, "failed", ColorMode::Always),
        status_line(Verdict::Warn, "warn", ColorMode::Always),
        format_error(
            "Missing",
            "Not here",
            &["lemmata models list"],
            ColorMode::Always,
        ),
    ];
    for out in &outputs {
        assert!(
            !contains_emoji(out),
            "terminal kit output must never contain emoji:\n{out}"
        );
    }

    // Verify src/ui/term.rs source itself contains zero emoji.
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/ui/term.rs"))
        .expect("read src/ui/term.rs");
    assert!(
        !contains_emoji(&src),
        "src/ui/term.rs must not contain any emoji characters"
    );

    // Unbreakable long CJK token in warning and error wraps cleanly <= 80 cols.
    let long_cjk = "日".repeat(60);
    let cjk_warn = render_warnings(&[long_cjk.as_str()], false, ColorMode::Never);
    let cjk_err = format_error(
        &long_cjk,
        &long_cjk,
        &["lemmata models list"],
        ColorMode::Never,
    );
    for text in [&cjk_warn, &cjk_err] {
        for line in text.lines() {
            assert!(
                display_width(line) <= MAX_WIDTH,
                "CJK wrapped line exceeded {MAX_WIDTH} cols (w={}):\n{line}",
                display_width(line)
            );
        }
    }

    // Control-only cell leaves zero trailing whitespace.
    let mut ctrl_table = Table::new([Column::left("A"), Column::left("B")]);
    ctrl_table.row(["ok", "\x00\x07\r\n"]);
    assert_table_under_80(&ctrl_table, "control_only_cell");

    // Confirm `Align` and `Report::render_stdout` / `Report::render_warnings` / `write_split` work cleanly.
    let _ = Align::Left;
    let rep = sample_compare_report();
    let mut out_buf = Vec::new();
    let mut err_buf = Vec::new();
    rep.write_split(
        &mut out_buf,
        &mut err_buf,
        ColorMode::Never,
        ColorMode::Never,
    )
    .expect("write_split");
    let split_out = String::from_utf8(out_buf).expect("utf8");
    let split_err = String::from_utf8(err_buf).expect("utf8");
    assert_eq!(split_out, rep.render_stdout(ColorMode::Never));
    assert_eq!(split_err.trim_end(), rep.render_warnings(ColorMode::Never));
}

// ============================================================================
// 10. Review regression tests: shell wrapping, Report headlines, overflow, C1
// ============================================================================

#[test]
fn render_next_and_error_do_not_overflow_when_flag_plus_value_exceeds_width() {
    // Long path following --candidate must split between flag and value to stay <= 80 cols.
    let long_path_cmd = "lemmata compare --paired --base multilingual --candidate /home/user/workspaces/customer-support/runs/ft-2026-12-25/artifacts --schema schema.json";
    let rendered = render_next(&[long_path_cmd], ColorMode::Never);
    assert!(
        rendered.contains("/home/user/workspaces/customer-support/runs/ft-2026-12-25/artifacts"),
        "path must stay intact:\n{rendered}"
    );
    for line in rendered.lines() {
        assert!(
            display_width(line) <= MAX_WIDTH,
            "long-path command line exceeded {MAX_WIDTH} cols (w={}):\n{line}",
            display_width(line)
        );
    }

    // Boolean flag before a long quoted positional arg must not glue past 80 cols.
    let bool_flag_cmd = "lemmata classify --json \"We run a clinic with 95 staff. Webhooks stopped arriving at 9am today!!\"";
    let rendered_bool = render_next(&[bool_flag_cmd], ColorMode::Never);
    assert!(
        rendered_bool.contains(
            "\"We run a clinic with 95 staff. Webhooks stopped arriving at 9am today!!\""
        ),
        "quoted arg must stay intact:\n{rendered_bool}"
    );
    for line in rendered_bool.lines() {
        assert!(
            display_width(line) <= MAX_WIDTH,
            "boolean-flag command line exceeded {MAX_WIDTH} cols (w={}):\n{line}",
            display_width(line)
        );
    }

    // Narrow custom width splits `--file splits/test.jsonl` cleanly <= 24 cols.
    let narrow = render_next_width(
        &["lemmata eval --file splits/test.jsonl"],
        ColorMode::Never,
        24,
    );
    for line in narrow.lines() {
        assert!(
            display_width(line) <= 24,
            "narrow Next line exceeded 24 cols (w={}):\n{line}",
            display_width(line)
        );
    }

    // format_error shares the same safe command wrapper.
    let err = format_error(
        "Cannot compare",
        "Artifacts missing.",
        &[long_path_cmd],
        ColorMode::Never,
    );
    for line in err.lines() {
        assert!(
            display_width(line) <= MAX_WIDTH,
            "error line exceeded {MAX_WIDTH} cols (w={}):\n{line}",
            display_width(line)
        );
    }
}

#[test]
fn report_headlines_respect_max_width_for_status_and_verdict() {
    let long_headline = "Use the new fine-tuned model across /home/user/workspaces/customer-support/runs/ft-2026-12-25/artifacts (+34.4 pts over base).";

    for (max_w, report) in [
        (
            MAX_WIDTH,
            Report::verdict(Verdict::Pass, "PROMOTE", long_headline),
        ),
        (MAX_WIDTH, Report::status(Verdict::Warn, long_headline)),
        (
            40,
            Report::verdict(Verdict::Pass, "PROMOTE", long_headline).max_width(40),
        ),
        (
            18,
            Report::verdict(Verdict::Fail, "PROMOTE_WITH_CALIBRATION", "Short summary.")
                .max_width(18),
        ),
    ] {
        for mode in [ColorMode::Never, ColorMode::Always] {
            let rendered = report.render(mode);
            for line in rendered.lines() {
                assert!(
                    display_width(line) <= max_w,
                    "report ({mode:?}, max_w={max_w}) line exceeded width (w={}):\n{line}",
                    display_width(line)
                );
            }
        }
    }
}

#[test]
fn table_handles_usize_max_width_and_indent_without_overflow_or_panic() {
    let mut wide = Table::new([Column::left("Model"), Column::right("Acc")])
        .max_width(usize::MAX)
        .indent(2);
    wide.row(["multilingual", "79.4 %"]);
    let out_wide = wide.render(ColorMode::Never);
    assert!(out_wide.contains("multilingual"));
    assert!(out_wide.contains("79.4 %"));

    let mut huge_indent = Table::new([Column::left("Model"), Column::right("Acc")])
        .max_width(80)
        .indent(usize::MAX);
    huge_indent.row(["multilingual", "79.4 %"]);
    let out_indent = huge_indent.render(ColorMode::Never);
    assert!(out_indent.contains("multilingual"));
    for line in out_indent.lines() {
        assert!(display_width(line) <= 80);
    }
}

#[test]
fn sanitize_and_strip_ansi_handle_8bit_c1_escapes_and_st_terminator() {
    // 7-bit OSC terminated by 8-bit ST (\u{009c}) preserves trailing legitimate text.
    let osc_c1_st = "\x1b]0;window-title\u{009c}visible";
    assert_eq!(sanitize(osc_c1_st), "visible");
    assert_eq!(strip_ansi(osc_c1_st), "visible");
    assert_eq!(display_width(osc_c1_st), 7);

    // 8-bit C1 OSC/DCS/SOS/PM/APC/CSI sequences strip payloads completely and preserve text.
    let c1_all = "\u{009d}0;evil-osc\u{009c}A\u{009d}0;bel-osc\x07B\u{0090}evil-dcs\u{009c}C\u{0098}evil-sos\x1b\\D\u{009e}evil-pm\u{009c}E\u{009f}evil-apc\u{009c}F\u{009b}31mG\u{009b}0m";
    assert_eq!(sanitize(c1_all), "ABCDEFG");
    assert_eq!(strip_ansi(c1_all), "ABCDEFG");
    assert_eq!(display_width(c1_all), 7);

    // NFD Japanese voiced sound marks (U+3099, U+309A) have zero extra width.
    assert_eq!(display_width("か\u{3099}"), 2);
    assert_eq!(display_width("は\u{309a}"), 2);

    // Large duplicate warning counts use comma grouping via fmt_count.
    let mut bag = WarningBag::new();
    for _ in 0..1_200 {
        bag.push("Calibration split is small.");
    }
    let summary = bag.render(false, ColorMode::Never);
    assert!(
        summary.contains("1,200 occurrences"),
        "expected comma-formatted count in warning summary:\n{summary}"
    );
}
