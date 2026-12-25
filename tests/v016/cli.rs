//! v0.1.6 regressions: cli.

use std::fs;
use std::path::Path;

use serde_json::{Value, json};

use super::{lemmata, tmp};

const DATA: &str = "data/customer_support.jsonl";
const SCHEMA: &str = "schema/questions.json";

/// Runs lemmata on the mock backend: exit code (101 is a panic), stdout, and stderr.
fn run(args: &[&str]) -> (Option<i32>, String, String) {
    let out = lemmata(&[&["--backend", "mock"], args].concat());
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (out.status.code(), text(&out.stdout), text(&out.stderr))
}

fn ok(args: &[&str]) -> String {
    let (code, stdout, stderr) = run(args);
    assert_eq!(code, Some(0), "{args:?}: {stderr}");
    stdout
}

/// The message of a command that must fail, and not by a panic.
fn fails(args: &[&str]) -> String {
    let (code, _, stderr) = run(args);
    assert!(
        code == Some(1) || code == Some(2),
        "{args:?} exited {code:?}: {stderr}"
    );
    stderr
}

/// A safetensors file with one tensor.
fn write_weights(path: &Path) {
    let header = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0; 4]);
    fs::write(path, bytes).unwrap();
}

/// A change to an adapter's training manifest.
type Edit = dyn Fn(&mut Value);

/// A minimal LoRA adapter of `english` that verifies clean, with `edit` made to its manifest.
fn write_adapter(dir: &Path, edit: impl FnOnce(&mut Value)) {
    fs::create_dir_all(dir).unwrap();
    let weights = dir.join("adapter_model.safetensors");
    write_weights(&weights);
    fs::write(
        dir.join("adapter_config.json"),
        r#"{"peft_type": "LORA", "base_model_name_or_path": "convaiinnovations/laya"}"#,
    )
    .unwrap();
    let mut manifest = json!({
        "manifest_version": lemmata::model::adapter::TRAINING_MANIFEST_VERSION,
        "run_id": "ft_1",
        "status": "completed",
        "base_model": {"checkpoint_slug": "english", "repo_id": "convaiinnovations/laya"},
        "method": {"mode": "lora"},
        "preprocessor": null,
        "artifacts": {
            "adapter_safetensors_sha256": lemmata::engine::file_sha256_hex(&weights).unwrap()
        }
    });
    edit(&mut manifest);
    fs::write(dir.join("training_manifest.json"), manifest.to_string()).unwrap();
}

#[test]
fn ensemble_weights_must_be_one_finite_number_per_member() {
    for (weights, why) in [
        ("nan,1", "'nan'"),
        ("inf,1", "'inf'"),
        ("-1,2", "'-1'"),
        ("abc,1", "'abc'"),
        // v0.1.5 dropped the bad entry and used 0.6,0.4.
        ("0.6,abc,0.4", "'abc'"),
        ("1", "count"),
        ("0,0", "positive sum"),
    ] {
        let flag = format!("--weights={weights}");
        let e = fails(&[
            "ensemble",
            "-c",
            "english,multilingual",
            &flag,
            "--text",
            "Refund my invoice",
        ]);
        assert!(e.contains(why), "{weights}: {e}");
    }
}

/// v0.1.5 dropped such an entry, so the command scored with other settings than the file's.
#[test]
fn a_config_entry_that_is_not_a_number_is_refused() {
    let dir = tmp("config_entry");
    let config = dir.join("config.json");
    let score = |body: &str| {
        fs::write(&config, body).unwrap();
        let config = config.to_str().unwrap();
        run(&["eval", "-f", DATA, "-s", SCHEMA, "--config", config])
    };
    for (body, entry) in [
        (r#"{"temperature": "1.8"}"#, "`temperature`"),
        (
            r#"{"temperature_by_options": {"choice:3-5": "1.8"}}"#,
            "`temperature_by_options`",
        ),
        (r#"{"cost_weights": {"billing": "5"}}"#, "`cost_weights`"),
    ] {
        let (code, _, e) = score(body);
        assert!(code == Some(1) && e.contains(entry), "{body}: {code:?} {e}");
    }
    // What `rl_agent_config.json` holds, and an empty setting.
    let (code, _, e) = score(
        r#"{"temperature": [1.2, 1.0, 1.5], "temperature_by_options": {"choice:3-5": 1.8}, "qats": null}"#,
    );
    assert_eq!(code, Some(0), "{e}");
    let _ = fs::remove_dir_all(&dir);
}

/// A NaN limit passes every check, so `eval --min-accuracy nan` was a gate that never failed.
#[test]
fn no_float_flag_takes_nan_or_inf() {
    use clap::{CommandFactory, Parser, error::ErrorKind};
    use lemmata::cli::Cli;

    let mut commands = vec![(vec!["lemmata".to_string()], Cli::command())];
    let mut checked = 0;
    while let Some((argv, command)) = commands.pop() {
        for arg in command.get_arguments() {
            if arg.get_value_parser().type_id() != std::any::TypeId::of::<f64>() {
                continue;
            }
            for bad in ["nan", "inf"] {
                let flag = format!("--{}={bad}", arg.get_long().unwrap());
                let err = Cli::try_parse_from(argv.iter().chain([&flag])).unwrap_err();
                assert_eq!(err.kind(), ErrorKind::ValueValidation, "{argv:?} {flag}");
            }
            checked += 1;
        }
        for sub in command.get_subcommands() {
            let mut argv = argv.clone();
            argv.push(sub.get_name().to_string());
            commands.push((argv, sub.clone()));
        }
    }
    assert!(checked > 50, "only {checked} float flags found");
    let e = fails(&["eval", "-f", DATA, "-s", SCHEMA, "--min-accuracy", "nan"]);
    assert!(e.contains("--min-accuracy"), "{e}");
}

#[test]
fn calibrate_saves_a_profile_that_the_adapter_reads_back() {
    let dir = tmp("calibrate_adapter");
    let name = "lemmata_calibration.json";
    let probabilities = |adapter: &Path| -> Vec<Value> {
        let a = adapter.to_str().unwrap();
        let args = ["classify", "--adapter", a, "-f", DATA, "-s", SCHEMA];
        let out = ok(&[&args[..], &["--format", "json"]].concat());
        let rows: Vec<Value> = serde_json::from_str(&out).unwrap();
        rows.iter()
            .map(|r| r[1]["answers"]["department"]["probabilities"].clone())
            .collect()
    };
    // v0.1.5 made a directory where the profile belongs, with the profile inside.
    let nest = |adapter: &Path, profile: &str| {
        let path = adapter.join(name);
        let _ = fs::remove_file(&path);
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join(name), profile).unwrap();
    };

    // One adapter as v0.1.5 left it, and one that train.py calibrated, whose manifest records the
    // profile's SHA-256.
    let (broken, trained) = (dir.join("broken"), dir.join("trained"));
    write_adapter(&broken, |_| {});
    nest(&broken, "{}");
    write_adapter(&trained, |m| {
        let profile = trained.join(name);
        fs::write(&profile, "{}").unwrap();
        m["artifacts"]["calibration_sha256"] =
            json!(lemmata::engine::file_sha256_hex(&profile).unwrap());
    });

    for adapter in [&broken, &trained] {
        let a = adapter.to_str().unwrap();
        let before = probabilities(adapter);
        assert!(before[0].is_object(), "{before:?}");
        let fingerprint = || {
            let spec = lemmata::model::ModelSpec::resolve(a, None).unwrap();
            spec.portable_fingerprint().unwrap()
        };
        let fitted_on = fingerprint();
        let args = ["calibrate", "--adapter", a, "-v", DATA, "-s", SCHEMA];
        let flags = ["--min-bucket-samples", "2", "--persist-to-model"];
        ok(&[&args[..], &flags].concat());
        assert!(adapter.join(name).is_file(), "{a}");
        assert_ne!(
            probabilities(adapter),
            before,
            "{a} ignores its saved profile"
        );
        // The adapter still passes its integrity checks, and still loads the probes fitted on it.
        ok(&["finetune", "verify", "--artifact", a]);
        assert_eq!(fingerprint(), fitted_on);
    }
    // The old directory is set aside, not deleted.
    assert!(broken.join(format!("{name}.v0.1.5")).join(name).is_file());

    // Without a new calibration, the profile that v0.1.5 saved in its directory is read.
    let calibrated = probabilities(&broken);
    let profile = fs::read_to_string(broken.join(name)).unwrap();
    nest(&broken, &profile);
    assert_eq!(probabilities(&broken), calibrated);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn allow_leakage_never_excuses_a_damaged_artifact() {
    let dir = tmp("allow_leakage");
    let base = dir.join("base");
    fs::create_dir_all(&base).unwrap();
    write_weights(&base.join("model.safetensors"));
    let verify = |name: &str, edit: &Edit, flags: &[&str]| {
        let adapter = dir.join(name);
        write_adapter(&adapter, |m| {
            // Trained on the very file it is checked against.
            let sha = lemmata::engine::file_sha256_hex(Path::new(DATA)).unwrap();
            m["dataset_provenance"] = json!({"train": {"file_sha256": sha}});
            edit(m);
        });
        let args = [
            "finetune",
            "verify",
            "--artifact",
            adapter.to_str().unwrap(),
            "--base-dir",
            base.to_str().unwrap(),
            "-f",
            DATA,
        ];
        run(&[&args, flags].concat())
    };

    let (code, _, e) = verify("leaky", &|_| {}, &[]);
    assert!(code == Some(1) && e.contains("DATA LEAKAGE"), "{e}");
    let (code, _, e) = verify("leaky", &|_| {}, &["--allow-leakage"]);
    assert_eq!(code, Some(0), "{e}");

    let damage: [(&str, &Edit, &str); 4] = [
        (
            "tampered",
            &|m| m["artifacts"]["adapter_safetensors_sha256"] = json!("00"),
            "Tamper",
        ),
        ("failed", &|m| m["status"] = json!("failed"), "status"),
        (
            "wrong_base",
            &|m| m["base_model"]["remote_base_header_sha256"] = json!("00"),
            "Base checkpoint incompatibility",
        ),
        (
            "transform",
            &|m| {
                m["preprocessor"] = json!({"trajectory_format": "turns", "max_tool_chars": 2000});
            },
            "--trajectory-format",
        ),
    ];
    for (name, edit, why) in damage {
        let (code, _, e) = verify(name, edit, &["--allow-leakage"]);
        assert!(code == Some(1) && e.contains(why), "{name}: {code:?} {e}");
        // The message names what is wrong, not the overlap that the flag allows.
        assert!(!e.contains("DATA LEAKAGE"), "{name}: {e}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_base_is_the_adapters_own_unless_c_names_one() {
    let dir = tmp("typed_base");
    let base = lemmata::model::Checkpoint::Multilingual;
    write_adapter(&dir, |m| {
        m["base_model"] = json!({"checkpoint_slug": "multilingual", "repo_id": base.repo_id()});
    });
    let on = [
        "classify",
        "a ticket",
        "-s",
        SCHEMA,
        "--adapter",
        dir.to_str().unwrap(),
    ];
    ok(&on);
    let e = fails(&[&on[..], &["-c", "english"]].concat());
    assert!(e.contains("pass -c multilingual"), "{e}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_empty_schema_fails_without_a_panic() {
    let dir = tmp("empty_schema");
    let schema = dir.join("schema.json");
    let out = dir.join("conformal.json");
    fs::write(&schema, "{}").unwrap();
    let schema = schema.to_str().unwrap();
    let e = fails(&[
        "conformal",
        "fit",
        "-f",
        DATA,
        "-s",
        schema,
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(e.contains("no questions"), "{e}");
    let _ = fs::remove_dir_all(&dir);
}

/// `tee -a <log>` is a preprocessor that changes nothing and logs each row it is given.
#[test]
fn a_split_made_with_a_preprocessor_is_not_preprocessed_again() {
    let dir = tmp("preprocess_once");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (raw, splits, log) = (path("raw.jsonl"), path("splits"), path("log"));
    // Distinct made-up words per row so MinHash keeps every ticket in its own leakage group,
    // paired with the department keyword so the mock backend predicts the ground-truth label.
    let word = |n: u64| -> String {
        let alphabet = b"bcdfghjklmnpqrstvwxz";
        let base = alphabet.len() as u64;
        let n = n * 2_654_435_761 % base.pow(6);
        (0..6)
            .map(|k| char::from(alphabet[(n / base.pow(k) % base) as usize]))
            .collect()
    };
    let rows: String = (0..40u64)
        .map(|i| {
            let department = ["billing", "technical"][i as usize % 2];
            let words: Vec<String> = (1..=8).map(|k| word(i * 9 + k)).collect();
            let row = json!({
                "id": format!("t{i}"),
                "state": format!("{department} {}", words.join(" ")),
                "ground_truth": {"department": department}
            });
            format!("{row}\n")
        })
        .collect();
    fs::write(&raw, rows).unwrap();
    let prep = format!("tee -a {log}");
    let logged = || fs::read_to_string(&log).unwrap().lines().count();
    ok(&[
        "dataset",
        "split",
        "--file",
        &raw,
        "-s",
        SCHEMA,
        "--out-dir",
        &splits,
        "--preprocessor",
        &prep,
    ]);
    assert_eq!(logged(), 40);
    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(format!("{splits}/dataset_manifest.json")).unwrap(),
    )
    .unwrap();
    let train_groups = manifest["splits"]["train"]["groups"].as_u64().unwrap();
    assert!(
        train_groups >= 10,
        "expected >= 10 distinct groups in train.jsonl, got {train_groups}"
    );

    let (train, export) = (format!("{splits}/train.jsonl"), path("ensemble.json"));
    let defer = ["defer", "fit", "--target-accuracy", "0.01", "-v"];
    let ensemble = [
        "ensemble",
        "-c",
        "english,multilingual",
        "--export-ensemble",
        &export,
        "--fit-weights",
    ];
    let on = |command: &[&str], file: &str, prep: &str| {
        let tail = [file, "-s", SCHEMA, "--no-ledger", "--preprocessor", prep];
        run(&[command, &tail].concat())
    };
    for command in [&defer[..], &ensemble] {
        // The flags of the split read its files as they are.
        let (code, _, e) = on(command, &train, &prep);
        assert_eq!(code, Some(0), "{e}");
        assert_eq!(logged(), 40, "{command:?} preprocessed {train} again");
        // Other flags cannot: the rows already hold another rewrite.
        let (code, _, e) = on(command, &train, "cat");
        assert!(code == Some(1), "{e}");
        assert!(e.contains("already hold its output"), "{e}");
    }
    // Their directory is read the same way, and the record that the split wrote in it is no row.
    let directory = ["classify", "--data-dir", &splits, "-s", SCHEMA];
    let flags = ["--format", "json", "--preprocessor", &prep];
    let rows: Vec<Value> = serde_json::from_str(&ok(&[&directory[..], &flags].concat())).unwrap();
    assert_eq!((rows.len(), logged()), (40, 40));
    // A raw file is preprocessed, once.
    let (code, _, e) = on(&defer, &raw, &prep);
    assert_eq!(code, Some(0), "{e}");
    assert_eq!(logged(), 80);
    // Nothing says what an edited split file holds.
    fs::write(&train, fs::read_to_string(&train).unwrap() + "\n").unwrap();
    let (code, _, e) = on(&defer, &train, &prep);
    assert!(code == Some(1) && e.contains("changed since"), "{e}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_script_behind_an_interpreter_is_called_out_once() {
    let dir = tmp("unhashed_script");
    let script = dir.join("prep.sh");
    fs::write(&script, "#!/bin/sh\nexec cat\n").unwrap();
    let warnings = |preprocessor: &str| {
        let (code, _, stderr) = run(&[
            "classify",
            "-f",
            DATA,
            "-s",
            SCHEMA,
            "--preprocessor",
            preprocessor,
        ]);
        assert_eq!(code, Some(0), "{stderr}");
        stderr.matches("SHA-256 does not cover").count()
    };
    assert_eq!(warnings(&format!("sh {}", script.display())), 1);
    assert_eq!(warnings("cat"), 0);
    let _ = fs::remove_dir_all(&dir);
}

/// The flags of a split read its files as they are, in every command that takes them, and a model
/// trained on them asks for the same flags.
#[test]
fn every_command_reads_a_preprocessed_split_as_it_is() {
    let dir = tmp("preprocessed_split");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (raw, splits, log, schema) = (path("raw"), path("splits"), path("log"), path("schema"));
    let raw = raw + ".jsonl";
    let question = json!({"department": {
        "type": "choice",
        "instructions": "Which team owns this ticket?",
        "criteria": {"billing": "invoices", "technical": "errors"}
    }});
    fs::write(&schema, question.to_string()).unwrap();
    // Made-up words, so that no two tickets are near-duplicates.
    let word = |n: u64| -> String {
        let n = n * 2_654_435_761 % 26u64.pow(5);
        (0..5)
            .map(|i| char::from(b'a' + (n / 26u64.pow(i) % 26) as u8))
            .collect()
    };
    let rows: String = (0..240)
        .map(|i| {
            let words: Vec<String> = (1..=12).map(|k| word(i * 13 + k)).collect();
            let department = ["billing", "technical"][i as usize % 2];
            let row = json!({
                "id": format!("t{i}"),
                "state": words.join(" "),
                "ground_truth": {"department": department}
            });
            format!("{row}\n")
        })
        .collect();
    fs::write(&raw, rows).unwrap();
    let prep = format!("tee -a {log}");
    let logged = || fs::read_to_string(&log).unwrap().lines().count();
    let split = ["dataset", "split", "-s", &schema, "--file"];
    ok(&[
        &split[..],
        &[&raw, "--out-dir", &splits, "--preprocessor", &prep],
    ]
    .concat());
    assert_eq!(logged(), 240);
    let read = |path: String| -> Value {
        serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
    };
    let record = read(format!("{splits}/dataset_manifest.json"))["preprocessor"].clone();
    assert_eq!(record["command"], json!(prep));

    // What `finetune run` on that split makes: the manifest names the flags.
    let adapter = dir.join("adapter");
    write_adapter(&adapter, |m| m["preprocessor"] = record.clone());
    let adapter = adapter.to_str().unwrap();
    let file = |name: &str| format!("{splits}/{name}.jsonl");
    let (train, cal, test) = (file("train"), file("cal"), file("test"));
    let (run_dir, plan) = (path("run"), path("climb.json"));
    let paired = [
        "compare",
        "--paired",
        "--base",
        "english",
        "--split-dir",
        &splits,
    ];
    let climb = ["climb", "init", "--candidate", "eurobert"];
    let climb = [&climb[..], &["--split-dir", &splits, "--force", "--out"]].concat();
    let prepare = ["finetune", "prepare", "--split-dir", &splits, "--out"];
    let commands = [
        vec!["dataset", "verify", "--split-dir", &splits],
        vec!["eval", "-f", &test],
        vec!["eval", "--adapter", adapter, "-f", &test],
        vec![
            "eval",
            "--iterations",
            "1",
            "--adapter",
            adapter,
            "-f",
            &test,
        ],
        vec!["calibrate", "-v", &cal],
        [&paired[..], &["--candidate", adapter]].concat(),
        [&climb[..], &[&plan]].concat(),
        [&prepare[..], &[&run_dir]].concat(),
    ];
    for command in &commands {
        let on =
            |prep: &str| run(&[&command[..], &["-s", &schema, "--preprocessor", prep]].concat());
        let (code, _, e) = on(&prep);
        assert_eq!(code, Some(0), "{command:?}: {e}");
        assert_eq!(logged(), 240, "{command:?} preprocessed the split again");
        let (code, _, e) = on("cat");
        assert_eq!(code, Some(1), "{command:?}: {e}");
        // An adapter names its own mismatch first.
        assert!(
            e.contains("already hold its output") || e.contains("Pass the same flags"),
            "{command:?}: {e}"
        );
    }
    let bundle = format!("{run_dir}/bundle");
    assert_eq!(
        read(format!("{bundle}/bundle_manifest.json"))["preprocessor"],
        record
    );
    let states = |path: &str| -> Vec<Value> {
        let text = fs::read_to_string(path).unwrap();
        let rows = text.lines().map(serde_json::from_str::<Value>);
        rows.map(|r| r.unwrap()["state"].clone()).collect()
    };
    assert_eq!(
        states(&format!("{bundle}/data/train.jsonl")),
        states(&train)
    );

    // Without the flags the split is still read as it is, but the model could not say so.
    let (code, _, stderr) = run(&[&prepare[..], &[&path("unnamed"), "-s", &schema]].concat());
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stderr.contains("Pass the flags of the split"), "{stderr}");

    // Split again without the flag, its rows still hold the output.
    let again = path("again");
    ok(&[&split[..], &[&train, "--out-dir", &again]].concat());
    let resplit = read(format!("{again}/dataset_manifest.json"));
    assert_eq!(resplit["preprocessor"], record);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_evaluation_with_allow_leakage_still_refuses_a_damaged_adapter() {
    let dir = tmp("allow_leakage_eval");
    let evaluate = |name: &str, edit: &Edit, command: &[&str]| {
        let adapter = dir.join(name);
        write_adapter(&adapter, |m| {
            let sha = lemmata::engine::file_sha256_hex(Path::new(DATA)).unwrap();
            m["dataset_provenance"] = json!({"train": {"file_sha256": sha}});
            edit(m);
        });
        let flags = [adapter.to_str().unwrap(), "-f", DATA, "-s", SCHEMA];
        run(&[command, &flags, &["--allow-leakage"]].concat())
    };
    let eval = ["eval", "--adapter"];
    let eval_timed = ["eval", "--iterations", "1", "--adapter"];
    let paired = ["compare", "--paired", "--base", "english", "--candidate"];
    for command in [&eval[..], &eval_timed, &paired] {
        let (code, _, e) = evaluate("leaky", &|_| {}, command);
        assert_eq!(code, Some(0), "{command:?}: {e}");
        let tamper = |m: &mut Value| m["artifacts"]["adapter_safetensors_sha256"] = json!("00");
        let (code, _, e) = evaluate("tampered", &tamper, command);
        assert!(code == Some(1) && e.contains("SHA-256"), "{command:?}: {e}");
        let transform = |m: &mut Value| {
            m["preprocessor"] = json!({"trajectory_format": "turns", "max_tool_chars": 2000});
        };
        let (code, _, e) = evaluate("transform", &transform, command);
        assert!(
            code == Some(1) && e.contains("--trajectory-format"),
            "{command:?}: {e}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}
