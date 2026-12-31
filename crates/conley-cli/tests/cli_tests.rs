use std::fs;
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

#[test]
fn cli_handles_quoted_csv_missing_values_json_input_and_collinearity() {
    let exe = env!("CARGO_BIN_EXE_conley");
    let tmp = std::env::temp_dir().join("conley_cli_test_v2");
    fs::create_dir_all(&tmp).expect("mkdir tmp");
    let csv_path = tmp.join("real_like.csv");
    let json_path = tmp.join("real_like.json");

    // Quoted names with commas, Stata "." and "NA" missing values, and a collinear column x2 = 2*x1
    let csv_body = "\
name,y,x1,x2,lat,lon,grp
\"Alpha, Inc.\",2.1,1.0,2.0,34.0,-118.2,A
\"Beta, LLC\",3.8,2.0,4.0,34.1,-118.3,A
\"MissingY\",NA,3.0,6.0,34.2,-118.1,A
\"MissingX\",5.0,.,.,34.3,-118.0,B
\"Gamma, Co.\",5.9,3.0,6.0,34.4,-118.4,B
\"Delta, Corp.\",8.1,4.0,8.0,34.5,-118.5,B
\"Epsilon\",10.2,5.0,10.0,34.6,-118.6,C
\"Zeta\",12.0,6.0,12.0,34.7,-118.7,C
";
    fs::write(&csv_path, csv_body).expect("write csv");

    let json_body = r#"[
      {"name":"Alpha, Inc.","y":2.1,"x1":1.0,"x2":2.0,"lat":34.0,"lon":-118.2,"grp":"A"},
      {"name":"Beta, LLC","y":3.8,"x1":2.0,"x2":4.0,"lat":34.1,"lon":-118.3,"grp":"A"},
      {"name":"MissingY","y":null,"x1":3.0,"x2":6.0,"lat":34.2,"lon":-118.1,"grp":"A"},
      {"name":"MissingX","y":5.0,"x1":"NA","x2":"NA","lat":34.3,"lon":-118.0,"grp":"B"},
      {"name":"Gamma, Co.","y":5.9,"x1":3.0,"x2":6.0,"lat":34.4,"lon":-118.4,"grp":"B"},
      {"name":"Delta, Corp.","y":8.1,"x1":4.0,"x2":8.0,"lat":34.5,"lon":-118.5,"grp":"B"},
      {"name":"Epsilon","y":10.2,"x1":5.0,"x2":10.0,"lat":34.6,"lon":-118.6,"grp":"C"},
      {"name":"Zeta","y":12.0,"x1":6.0,"x2":12.0,"lat":34.7,"lon":-118.7,"grp":"C"}
    ]"#;
    fs::write(&json_path, json_body).expect("write json");

    let out_csv = Command::new(exe)
        .args([
            "fit",
            "--input",
            csv_path.to_str().expect("csv path"),
            "--y",
            "y",
            "--x",
            "x1,x2",
            "--intercept",
            "--lat",
            "lat",
            "--lon",
            "lon",
            "--cutoff",
            "50",
            "--cluster",
            "grp",
            "--hc-suite",
            "--moran",
            "--wild-boot",
            "99",
            "--json",
        ])
        .output()
        .expect("run csv fit");
    assert!(
        out_csv.status.success(),
        "csv fit failed: {}",
        String::from_utf8_lossy(&out_csv.stderr)
    );
    let s_csv = String::from_utf8_lossy(&out_csv.stdout);
    assert!(s_csv.contains("\"n_obs\": 6"));
    assert!(s_csv.contains("\"n_dropped_missing\": 2"));
    assert!(s_csv.contains("\"rank\": 2"));
    assert!(s_csv.contains("\"se_hc3\":"));
    assert!(s_csv.contains("\"se_crv3\":"));
    assert!(s_csv.contains("\"moran\":"));
    assert!(s_csv.contains("\"wild_bootstrap\":"));

    let out_json = Command::new(exe)
        .args([
            "fit",
            "--input",
            json_path.to_str().expect("json path"),
            "--y",
            "y",
            "--x",
            "x1,x2",
            "--intercept",
            "--lat",
            "lat",
            "--lon",
            "lon",
            "--cutoff",
            "50",
            "--cluster",
            "grp",
            "--hc-suite",
            "--moran",
            "--wild-boot",
            "99",
            "--json",
        ])
        .output()
        .expect("run json fit");
    assert!(
        out_json.status.success(),
        "json fit failed: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let s_json = String::from_utf8_lossy(&out_json.stdout);
    assert_eq!(
        s_csv, s_json,
        "CSV and JSON inputs must produce identical output"
    );

    let _ = fs::remove_dir_all(&tmp);
}
