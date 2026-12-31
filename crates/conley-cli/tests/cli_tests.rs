use std::process::Command;

#[test]
fn cli_help_and_error_exit_codes() {
    let exe = env!("CARGO_BIN_EXE_conley");
    let help = Command::new(exe).arg("--help").output().expect("run help");
    assert!(help.status.success());
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(stdout.contains("bench-bin"));
    assert!(stdout.contains("fit"));

    let bad = Command::new(exe)
        .args(["bench-bin", "/nonexistent_conley_file.bin"])
        .output()
        .expect("run bad path");
    assert!(!bad.status.success());
}
