//! Command-line interface for `conley-core`.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::process;
use std::time::Instant;

use conley_core::binary_io::ConleyBinaryDataset;
use conley_core::distance::{
    DistanceMetric, NetworkGraph, SpatialKernel, TemporalKernel, DEFAULT_EARTH_RADIUS_KM,
};
use conley_core::estimator::{fit_conley, ConleyConfig, ConleyInput};
use conley_core::inference::{
    compute_cluster_vcov, compute_driscoll_kraay_vcov, compute_twoway_cluster_vcov,
    spatial_block_ids, wild_cluster_bootstrap, CrvType, WildBootstrapConfig, WildWeight,
};
use conley_core::scpc::{compute_scpc, ScpcConfig};

fn main() {
    if let Err(err) = run() {
        eprintln!("ERROR: {err}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        return Err(usage(&args[0]));
    }
    match args[1].as_str() {
        "bench-bin" => cmd_bench_bin(&args[2..]),
        "fit" => cmd_fit(&args[2..]),
        "-h" | "--help" | "help" => {
            println!("{}", usage(&args[0]));
            Ok(())
        }
        other => Err(format!("unknown subcommand `{other}`\n{}", usage(&args[0]))),
    }
}

fn usage(prog: &str) -> String {
    format!(
        "Usage:\n  {prog} bench-bin <input.bin> [--threads N] [--warmup W] [--repeats R]\n  {prog} fit --input <data.csv|data.json> --y <col> --x <c1,c2,...> --lat <col> --lon <col> [--cutoff <km,...>] [--kernel bartlett|uniform|epanechnikov|product] [--distance haversine|wgs84|euclidean|rectangular] [--radius <km>] [--time <col> --time-lags <L>] [--fe <f1,f2,...>] [--endog <e1,...> --z <z1,...>] [--network <edges.csv> --node <col>] [--cluster <col>] [--cluster2 <col>] [--dk-lags <L>] [--hc-suite] [--moran] [--wild-boot <reps>] [--wild-weights rademacher|webb6] [--wild-seed <u64>] [--intercept] [--no-dof-adj] [--vcov-fix] [--strict-rank] [--scpc] [--rho-bar 0.03] [--threads N] [--json]"
    )
}

fn cmd_bench_bin(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("bench-bin requires <input.bin>".into());
    }
    let path = &args[0];
    let mut threads: Option<usize> = None;
    let mut warmup = 0usize;
    let mut repeats = 1usize;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                let val = args.get(i).ok_or("--threads requires an integer")?;
                threads = Some(
                    val.parse::<usize>()
                        .map_err(|e| format!("invalid --threads: {e}"))?,
                );
            }
            "--warmup" => {
                i += 1;
                let val = args.get(i).ok_or("--warmup requires an integer")?;
                warmup = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --warmup: {e}"))?;
            }
            "--repeats" => {
                i += 1;
                let val = args.get(i).ok_or("--repeats requires an integer")?;
                repeats = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --repeats: {e}"))?
                    .max(1);
            }
            other => return Err(format!("unknown bench-bin option `{other}`")),
        }
        i += 1;
    }

    let raw = fs::read(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    let ds = ConleyBinaryDataset::from_bytes(&raw).map_err(|e| e.to_string())?;

    let cfg = ConleyConfig {
        distance: ds.distance_metric(),
        kernel: ds.spatial_kernel(),
        cutoffs: vec![ds.cutoff_km],
        time_kernel: ds.temporal_kernel(),
        dof_adj: ds.dof_adj(),
        vcov_fix: false,
        drop_singletons: false,
        hdfe_tol: 1e-12,
        hdfe_max_iter: 2000,
        threads,
        allow_rank_deficient: false,
        compute_hc_suite: false,
        compute_moran: false,
    };
    let input = ConleyInput {
        y: &ds.y,
        x: &ds.x,
        k: ds.k,
        coord_a: &ds.lat,
        coord_b: &ds.lon,
        time: ds.time.as_deref(),
        fe_cols: Vec::new(),
        endog_cols: Vec::new(),
        z_excl: None,
        network: None,
    };

    for _ in 0..warmup {
        let _ = fit_conley(&input, &cfg).map_err(|e| e.to_string())?;
    }

    let mut times_ms = Vec::with_capacity(repeats);
    let mut last_res = None;
    for _ in 0..repeats {
        let t0 = Instant::now();
        let res = fit_conley(&input, &cfg).map_err(|e| e.to_string())?;
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        times_ms.push(dt_ms);
        last_res = Some(res);
    }

    let res = last_res.ok_or("no benchmark run executed")?;
    let cut = &res.cutoff_results[0];

    times_ms.sort_by(|a, b| a.total_cmp(b));
    let median_ms = if times_ms.len() % 2 == 1 {
        times_ms[times_ms.len() / 2]
    } else {
        0.5 * (times_ms[times_ms.len() / 2 - 1] + times_ms[times_ms.len() / 2])
    };

    println!("N_OBS={}", res.n_obs);
    println!("K_FEATURES={}", res.k);
    println!("KERNEL_ID={}", ds.kernel_id);
    println!("TIME_LAGS={}", ds.time_lags);
    println!("CUTOFF_KM={:.6}", ds.cutoff_km);
    println!("N_PAIRS={}", cut.n_pairs);
    println!("KERNEL_MEDIAN_MS={median_ms:.6}");
    println!("KERNEL_MIN_MS={:.6}", times_ms[0]);
    println!("KERNEL_MAX_MS={:.6}", times_ms[times_ms.len() - 1]);
    println!("R2={:.15}", res.r2_within);
    for (j, &b) in res.beta.iter().enumerate() {
        println!("BETA_{j}={b:.15}");
    }
    for (j, &se) in res.se_hc1.iter().enumerate() {
        println!("SE_HC1_{j}={se:.15}");
    }
    for (j, &se) in cut.se.iter().enumerate() {
        println!("SE_CONLEY_{j}={se:.15}");
    }
    for a in 0..res.k {
        for b in a..res.k {
            println!("V_CONLEY_{a}_{b}={:.15}", cut.vcov_raw[a * res.k + b]);
        }
    }
    Ok(())
}

struct TabularData {
    headers: HashMap<String, usize>,
    rows: Vec<Vec<String>>,
}

/// RFC-4180 CSV line parser supporting quoted fields containing commas and escaped quotes `""`.
fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if in_quotes {
            if ch == '"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    cur.push('"');
                    i += 2;
                    continue;
                }
                in_quotes = false;
            } else {
                cur.push(ch);
            }
        } else if ch == '"' && cur.trim().is_empty() {
            in_quotes = true;
            cur.clear();
        } else if ch == ',' {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
        i += 1;
    }
    fields.push(cur.trim().to_string());
    fields
}

fn load_csv(path: &str) -> Result<TabularData, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines.next().ok_or_else(|| format!("empty CSV `{path}`"))?;
    let header_fields = parse_csv_line(header_line.trim_start_matches('\u{feff}'));
    let mut headers = HashMap::new();
    for (idx, h) in header_fields.into_iter().enumerate() {
        headers.insert(h, idx);
    }
    let n_cols = headers.len();
    let mut rows = Vec::new();
    for (line_no, line) in lines.enumerate() {
        let fields = parse_csv_line(line);
        if fields.len() != n_cols {
            return Err(format!(
                "{path}:{}: expected {n_cols} columns, got {}",
                line_no + 2,
                fields.len()
            ));
        }
        rows.push(fields);
    }
    Ok(TabularData { headers, rows })
}

/// Lightweight zero-dependency parser for JSON array-of-objects (`[{"col": val, ...}, ...]`).
fn load_json_records(path: &str) -> Result<TabularData, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    let s = text.trim();
    if !s.starts_with('[') || !s.ends_with(']') {
        return Err(format!(
            "`{path}` must be a JSON array of objects `[{{...}}, ...]`"
        ));
    }
    let inner = &s[1..s.len() - 1];
    let bytes = inner.as_bytes();
    let mut objects: Vec<HashMap<String, String>> = Vec::new();
    let mut col_order: Vec<String> = Vec::new();
    let mut col_seen: HashMap<String, usize> = HashMap::new();

    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b'{' {
            return Err(format!("expected `{{` in JSON array at byte {i}"));
        }
        i += 1;
        let mut rec = HashMap::new();
        loop {
            while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
                i += 1;
            }
            if i >= bytes.len() {
                return Err("unterminated JSON object".into());
            }
            if bytes[i] == b'}' {
                i += 1;
                break;
            }
            let key = parse_json_string(bytes, &mut i)?;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() || bytes[i] != b':' {
                return Err(format!("expected `:` after JSON key `{key}`"));
            }
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let val = if i < bytes.len() && bytes[i] == b'"' {
                parse_json_string(bytes, &mut i)?
            } else {
                let start = i;
                while i < bytes.len()
                    && !matches!(bytes[i], b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n')
                {
                    i += 1;
                }
                String::from_utf8_lossy(&bytes[start..i]).to_string()
            };
            if !col_seen.contains_key(&key) {
                let idx = col_order.len();
                col_seen.insert(key.clone(), idx);
                col_order.push(key.clone());
            }
            rec.insert(key, val);
        }
        objects.push(rec);
    }

    let n_cols = col_order.len();
    let mut rows = Vec::with_capacity(objects.len());
    for obj in objects {
        let mut row = vec![String::new(); n_cols];
        for (k, v) in obj {
            if let Some(&idx) = col_seen.get(&k) {
                row[idx] = v;
            }
        }
        rows.push(row);
    }
    Ok(TabularData {
        headers: col_seen,
        rows,
    })
}

fn parse_json_string(bytes: &[u8], i: &mut usize) -> Result<String, String> {
    if *i >= bytes.len() || bytes[*i] != b'"' {
        return Err("expected JSON string".into());
    }
    *i += 1;
    let mut out = String::new();
    while *i < bytes.len() {
        let b = bytes[*i];
        if b == b'"' {
            *i += 1;
            return Ok(out);
        }
        if b == b'\\' && *i + 1 < bytes.len() {
            *i += 1;
            let esc = bytes[*i] as char;
            out.push(match esc {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                other => other,
            });
        } else {
            out.push(b as char);
        }
        *i += 1;
    }
    Err("unterminated JSON string".into())
}

fn load_table(path: &str) -> Result<TabularData, String> {
    if path.to_lowercase().ends_with(".json") {
        load_json_records(path)
    } else {
        load_csv(path)
    }
}

fn is_missing_token(s: &str) -> bool {
    let t = s.trim();
    t.is_empty()
        || t == "."
        || t.eq_ignore_ascii_case("na")
        || t.eq_ignore_ascii_case("nan")
        || t.eq_ignore_ascii_case("null")
        || t.eq_ignore_ascii_case("none")
}

fn parse_opt_f64(s: &str) -> Result<Option<f64>, String> {
    if is_missing_token(s) {
        return Ok(None);
    }
    let v = s
        .trim()
        .parse::<f64>()
        .map_err(|e| format!("invalid float `{s}`: {e}"))?;
    if !v.is_finite() {
        return Ok(None);
    }
    Ok(Some(v))
}

fn parse_opt_i64(s: &str) -> Result<Option<i64>, String> {
    if is_missing_token(s) {
        return Ok(None);
    }
    let t = s.trim();
    if let Ok(v) = t.parse::<i64>() {
        return Ok(Some(v));
    }
    // Support integer-valued floats like "1990.0"
    let f = t
        .parse::<f64>()
        .map_err(|e| format!("invalid integer `{s}`: {e}"))?;
    if !f.is_finite() {
        return Ok(None);
    }
    Ok(Some(f.round() as i64))
}

fn get_col_idx(table: &TabularData, name: &str) -> Result<usize, String> {
    table
        .headers
        .get(name)
        .copied()
        .ok_or_else(|| format!("missing column `{name}`"))
}

fn col_group_u64_filtered(
    table: &TabularData,
    name: &str,
    keep_rows: &[usize],
) -> Result<Vec<u64>, String> {
    let idx = get_col_idx(table, name)?;
    let mut map: HashMap<String, u64> = HashMap::new();
    let mut out = Vec::with_capacity(keep_rows.len());
    let mut next = 0u64;
    for &r in keep_rows {
        let key = &table.rows[r][idx];
        let id = *map.entry(key.clone()).or_insert_with(|| {
            let cur = next;
            next += 1;
            cur
        });
        out.push(id);
    }
    Ok(out)
}

fn cmd_fit(args: &[String]) -> Result<(), String> {
    let mut input_path: Option<String> = None;
    let mut y_col: Option<String> = None;
    let mut x_cols: Vec<String> = Vec::new();
    let mut endog_names: Vec<String> = Vec::new();
    let mut z_names: Vec<String> = Vec::new();
    let mut fe_names: Vec<String> = Vec::new();
    let mut lat_col: Option<String> = None;
    let mut lon_col: Option<String> = None;
    let mut time_col: Option<String> = None;
    let mut time_lags: Option<usize> = None;
    let mut cutoffs: Vec<f64> = vec![150.0];
    let mut kernel = SpatialKernel::Bartlett;
    let mut radius_km = DEFAULT_EARTH_RADIUS_KM;
    let mut distance_kind = "haversine".to_string();
    let mut network_path: Option<String> = None;
    let mut node_col: Option<String> = None;
    let mut cluster_col: Option<String> = None;
    let mut cluster2_col: Option<String> = None;
    let mut dk_lags: Option<usize> = None;
    let mut hc_suite = false;
    let mut compute_moran = false;
    let mut wild_reps: Option<usize> = None;
    let mut wild_weights = WildWeight::Rademacher;
    let mut wild_seed = 2026_1230u64;
    let mut add_intercept = false;
    let mut dof_adj = true;
    let mut vcov_fix = false;
    let mut strict_rank = false;
    let mut run_scpc = false;
    let mut rho_bar = 0.03_f64;
    let mut threads: Option<usize> = None;
    let mut json_out = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                input_path = Some(args.get(i).ok_or("--input requires a path")?.clone());
            }
            "--y" => {
                i += 1;
                y_col = Some(args.get(i).ok_or("--y requires a column name")?.clone());
            }
            "--x" => {
                i += 1;
                let s = args.get(i).ok_or("--x requires comma-separated columns")?;
                x_cols = s
                    .split(',')
                    .map(|c| c.trim().to_string())
                    .filter(|c| !c.is_empty())
                    .collect();
            }
            "--endog" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or("--endog requires comma-separated columns")?;
                endog_names = s
                    .split(',')
                    .map(|c| c.trim().to_string())
                    .filter(|c| !c.is_empty())
                    .collect();
            }
            "--z" => {
                i += 1;
                let s = args.get(i).ok_or("--z requires comma-separated columns")?;
                z_names = s
                    .split(',')
                    .map(|c| c.trim().to_string())
                    .filter(|c| !c.is_empty())
                    .collect();
            }
            "--fe" => {
                i += 1;
                let s = args.get(i).ok_or("--fe requires comma-separated columns")?;
                fe_names = s
                    .split(',')
                    .map(|c| c.trim().to_string())
                    .filter(|c| !c.is_empty())
                    .collect();
            }
            "--lat" => {
                i += 1;
                lat_col = Some(args.get(i).ok_or("--lat requires a column name")?.clone());
            }
            "--lon" => {
                i += 1;
                lon_col = Some(args.get(i).ok_or("--lon requires a column name")?.clone());
            }
            "--time" => {
                i += 1;
                time_col = Some(args.get(i).ok_or("--time requires a column name")?.clone());
            }
            "--time-lags" => {
                i += 1;
                let s = args.get(i).ok_or("--time-lags requires an integer")?;
                time_lags = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("invalid --time-lags: {e}"))?,
                );
            }
            "--cutoff" | "--cutoffs" => {
                i += 1;
                let s = args.get(i).ok_or("--cutoff requires float(s)")?;
                cutoffs = s
                    .split(',')
                    .map(|p| {
                        p.trim()
                            .parse::<f64>()
                            .map_err(|e| format!("invalid cutoff `{p}`: {e}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--kernel" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or("--kernel requires a value")?
                    .to_lowercase();
                kernel = match s.as_str() {
                    "bartlett" => SpatialKernel::Bartlett,
                    "uniform" => SpatialKernel::Uniform,
                    "epanechnikov" => SpatialKernel::Epanechnikov,
                    "product" | "bartlett-product" => SpatialKernel::BartlettProduct,
                    _ => return Err(format!("unknown --kernel `{s}`")),
                };
            }
            "--distance" => {
                i += 1;
                distance_kind = args
                    .get(i)
                    .ok_or("--distance requires a value")?
                    .to_lowercase();
            }
            "--radius" => {
                i += 1;
                let s = args.get(i).ok_or("--radius requires a float in km")?;
                radius_km = s
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --radius: {e}"))?;
            }
            "--network" => {
                i += 1;
                network_path = Some(
                    args.get(i)
                        .ok_or("--network requires an edges CSV path")?
                        .clone(),
                );
            }
            "--node" => {
                i += 1;
                node_col = Some(args.get(i).ok_or("--node requires a column name")?.clone());
            }
            "--cluster" => {
                i += 1;
                cluster_col = Some(
                    args.get(i)
                        .ok_or("--cluster requires a column name")?
                        .clone(),
                );
            }
            "--cluster2" => {
                i += 1;
                cluster2_col = Some(
                    args.get(i)
                        .ok_or("--cluster2 requires a column name")?
                        .clone(),
                );
            }
            "--dk-lags" => {
                i += 1;
                let s = args.get(i).ok_or("--dk-lags requires an integer")?;
                dk_lags = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("invalid --dk-lags: {e}"))?,
                );
            }
            "--hc-suite" => hc_suite = true,
            "--moran" => compute_moran = true,
            "--wild-boot" => {
                i += 1;
                let s = args.get(i).ok_or("--wild-boot requires reps integer")?;
                wild_reps = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("invalid --wild-boot: {e}"))?,
                );
            }
            "--wild-weights" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or("--wild-weights requires rademacher|webb6")?
                    .to_lowercase();
                wild_weights = match s.as_str() {
                    "rademacher" => WildWeight::Rademacher,
                    "webb6" | "webb" => WildWeight::Webb6,
                    _ => return Err(format!("unknown --wild-weights `{s}`")),
                };
            }
            "--wild-seed" => {
                i += 1;
                let s = args.get(i).ok_or("--wild-seed requires u64")?;
                wild_seed = s
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --wild-seed: {e}"))?;
            }
            "--intercept" => add_intercept = true,
            "--no-dof-adj" => dof_adj = false,
            "--vcov-fix" => vcov_fix = true,
            "--strict-rank" => strict_rank = true,
            "--scpc" => run_scpc = true,
            "--rho-bar" => {
                i += 1;
                let s = args.get(i).ok_or("--rho-bar requires a float")?;
                rho_bar = s
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --rho-bar: {e}"))?;
            }
            "--threads" => {
                i += 1;
                let s = args.get(i).ok_or("--threads requires an int")?;
                threads = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("invalid --threads: {e}"))?,
                );
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown fit flag `{other}`")),
        }
        i += 1;
    }

    let distance = match distance_kind.as_str() {
        "haversine" => DistanceMetric::Haversine { radius_km },
        "wgs84" => DistanceMetric::Wgs84,
        "euclidean" => DistanceMetric::Euclidean,
        "rectangular" => DistanceMetric::RectangularConley,
        other => return Err(format!("unknown --distance `{other}`")),
    };

    let path = input_path.ok_or("--input is required")?;
    let y_name = y_col.ok_or("--y is required")?;
    let table = load_table(&path)?;
    let n_raw = table.rows.len();

    // Validate required column indices up front
    let y_idx = get_col_idx(&table, &y_name)?;
    let x_idxs: Vec<usize> = x_cols
        .iter()
        .map(|c| get_col_idx(&table, c))
        .collect::<Result<Vec<_>, _>>()?;
    let endog_idxs: Vec<usize> = endog_names
        .iter()
        .map(|c| get_col_idx(&table, c))
        .collect::<Result<Vec<_>, _>>()?;
    let z_idxs: Vec<usize> = z_names
        .iter()
        .map(|c| get_col_idx(&table, c))
        .collect::<Result<Vec<_>, _>>()?;
    let fe_idxs: Vec<usize> = fe_names
        .iter()
        .map(|c| get_col_idx(&table, c))
        .collect::<Result<Vec<_>, _>>()?;

    let lat_idx = if let Some(ref c) = lat_col {
        Some(get_col_idx(&table, c)?)
    } else if network_path.is_none() {
        return Err("--lat is required (unless --network is provided)".into());
    } else {
        None
    };
    let lon_idx = if let Some(ref c) = lon_col {
        Some(get_col_idx(&table, c)?)
    } else if network_path.is_none() {
        return Err("--lon is required (unless --network is provided)".into());
    } else {
        None
    };
    let time_idx = match time_col {
        Some(ref c) => Some(get_col_idx(&table, c)?),
        None => None,
    };
    let node_idx = match node_col {
        Some(ref c) => Some(get_col_idx(&table, c)?),
        None => None,
    };
    let cl1_idx = match cluster_col {
        Some(ref c) => Some(get_col_idx(&table, c)?),
        None => None,
    };
    let cl2_idx = match cluster2_col {
        Some(ref c) => Some(get_col_idx(&table, c)?),
        None => None,
    };

    // Perform clean listwise deletion for missing / NaN / "." values across all model columns
    let mut keep_rows = Vec::with_capacity(n_raw);
    let mut y = Vec::with_capacity(n_raw);
    let mut x_raw_cols: Vec<Vec<f64>> =
        vec![Vec::with_capacity(n_raw); x_idxs.len() + endog_idxs.len()];
    let mut z_raw_cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n_raw); z_idxs.len()];
    let mut coord_a = Vec::with_capacity(n_raw);
    let mut coord_b = Vec::with_capacity(n_raw);
    let mut time_vec = time_idx.map(|_| Vec::with_capacity(n_raw));
    let mut node_raw = node_idx.map(|_| Vec::with_capacity(n_raw));

    for (r, row) in table.rows.iter().enumerate() {
        let Some(yv) = parse_opt_f64(&row[y_idx])? else {
            continue;
        };
        let mut x_vals = Vec::with_capacity(x_idxs.len() + endog_idxs.len());
        let mut bad = false;
        for &idx in x_idxs.iter().chain(endog_idxs.iter()) {
            match parse_opt_f64(&row[idx])? {
                Some(v) => x_vals.push(v),
                None => {
                    bad = true;
                    break;
                }
            }
        }
        if bad {
            continue;
        }
        let mut z_vals = Vec::with_capacity(z_idxs.len());
        for &idx in &z_idxs {
            match parse_opt_f64(&row[idx])? {
                Some(v) => z_vals.push(v),
                None => {
                    bad = true;
                    break;
                }
            }
        }
        if bad {
            continue;
        }
        for &idx in &fe_idxs {
            if is_missing_token(&row[idx]) {
                bad = true;
                break;
            }
        }
        if bad {
            continue;
        }
        if let Some(idx) = cl1_idx {
            if is_missing_token(&row[idx]) {
                continue;
            }
        }
        if let Some(idx) = cl2_idx {
            if is_missing_token(&row[idx]) {
                continue;
            }
        }
        let ca = match lat_idx {
            Some(idx) => match parse_opt_f64(&row[idx])? {
                Some(v) => v,
                None => continue,
            },
            None => 0.0,
        };
        let cb = match lon_idx {
            Some(idx) => match parse_opt_f64(&row[idx])? {
                Some(v) => v,
                None => continue,
            },
            None => 0.0,
        };
        let tv = match time_idx {
            Some(idx) => match parse_opt_i64(&row[idx])? {
                Some(v) => Some(v),
                None => continue,
            },
            None => None,
        };
        let nv = match node_idx {
            Some(idx) => match parse_opt_i64(&row[idx])? {
                Some(v) => Some(v),
                None => continue,
            },
            None => None,
        };

        keep_rows.push(r);
        y.push(yv);
        for (c, v) in x_vals.into_iter().enumerate() {
            x_raw_cols[c].push(v);
        }
        for (c, v) in z_vals.into_iter().enumerate() {
            z_raw_cols[c].push(v);
        }
        coord_a.push(ca);
        coord_b.push(cb);
        if let (Some(ref mut vec), Some(v)) = (&mut time_vec, tv) {
            vec.push(v);
        }
        if let (Some(ref mut vec), Some(v)) = (&mut node_raw, nv) {
            vec.push(v);
        }
    }

    let n = keep_rows.len();
    let n_dropped_missing = n_raw - n;
    if n == 0 {
        return Err("all rows dropped due to missing/NaN values".into());
    }

    let mut regressor_names = Vec::new();
    let mut x_cols_data: Vec<Vec<f64>> = Vec::new();
    if add_intercept && fe_names.is_empty() {
        regressor_names.push("(Intercept)".to_string());
        x_cols_data.push(vec![1.0; n]);
    }
    for (idx, c) in x_cols.iter().enumerate() {
        regressor_names.push(c.clone());
        x_cols_data.push(x_raw_cols[idx].clone());
    }
    let mut endog_cols = Vec::new();
    for (idx, c) in endog_names.iter().enumerate() {
        endog_cols.push(regressor_names.len());
        regressor_names.push(c.clone());
        x_cols_data.push(x_raw_cols[x_cols.len() + idx].clone());
    }
    let k = x_cols_data.len();
    if k == 0 {
        return Err("at least one regressor (--x, --endog, or --intercept) is required".into());
    }
    let mut x_mat = vec![0.0_f64; n * k];
    for r in 0..n {
        for c in 0..k {
            x_mat[r * k + c] = x_cols_data[c][r];
        }
    }

    let z_mat_owned: Option<(Vec<f64>, usize)> = if !z_names.is_empty() {
        let kz = z_names.len();
        let mut zm = vec![0.0_f64; n * kz];
        for r in 0..n {
            for c in 0..kz {
                zm[r * kz + c] = z_raw_cols[c][r];
            }
        }
        Some((zm, kz))
    } else {
        None
    };

    let fe_cols: Vec<Vec<u64>> = fe_names
        .iter()
        .map(|c| col_group_u64_filtered(&table, c, &keep_rows))
        .collect::<Result<Vec<_>, _>>()?;

    let time_kernel = time_vec.as_ref().map(|_| TemporalKernel::NeweyWest {
        lags: time_lags.unwrap_or(0),
    });

    let net_owned: Option<(NetworkGraph, Vec<usize>)> = match network_path {
        Some(ref epath) => {
            let nraw = node_raw
                .as_ref()
                .ok_or("--node is required with --network")?;
            let mut node_ids = Vec::with_capacity(n);
            let mut max_node = 0usize;
            for &v in nraw {
                if v < 0 {
                    return Err("network node IDs must be >= 0".into());
                }
                let u = v as usize;
                if u > max_node {
                    max_node = u;
                }
                node_ids.push(u);
            }
            let edge_csv = load_csv(epath)?;
            let u_idx = get_col_idx(&edge_csv, "u")?;
            let v_idx = get_col_idx(&edge_csv, "v")?;
            let w_idx = get_col_idx(&edge_csv, "weight")?;
            let mut edges = Vec::with_capacity(edge_csv.rows.len());
            for row in &edge_csv.rows {
                let u_val = parse_opt_i64(&row[u_idx])?.ok_or("missing edge u")?;
                let v_val = parse_opt_i64(&row[v_idx])?.ok_or("missing edge v")?;
                let w_val = parse_opt_f64(&row[w_idx])?.ok_or("missing edge weight")?;
                if u_val < 0 || v_val < 0 {
                    return Err("edge endpoints must be >= 0".into());
                }
                let u = u_val as usize;
                let v = v_val as usize;
                max_node = max_node.max(u).max(v);
                edges.push((u, v, w_val));
            }
            let graph =
                NetworkGraph::from_edges(max_node + 1, &edges, false).map_err(|e| e.to_string())?;
            Some((graph, node_ids))
        }
        None => None,
    };

    let cfg = ConleyConfig {
        distance,
        kernel,
        cutoffs: cutoffs.clone(),
        time_kernel,
        dof_adj,
        vcov_fix,
        drop_singletons: true,
        hdfe_tol: 1e-12,
        hdfe_max_iter: 2000,
        threads,
        allow_rank_deficient: !strict_rank,
        compute_hc_suite: hc_suite,
        compute_moran,
    };

    let input = ConleyInput {
        y: &y,
        x: &x_mat,
        k,
        coord_a: &coord_a,
        coord_b: &coord_b,
        time: time_vec.as_deref(),
        fe_cols,
        endog_cols,
        z_excl: z_mat_owned.as_ref().map(|(v, kz)| (v.as_slice(), *kz)),
        network: net_owned.as_ref().map(|(g, ids)| (g, ids.as_slice())),
    };

    let res = fit_conley(&input, &cfg).map_err(|e| e.to_string())?;

    // Optional cluster VCEs (CRV1, CRV2, CRV3, and 2-way CGM)
    let cl1_kept: Option<Vec<u64>> = match cluster_col {
        Some(ref cname) => {
            let full = col_group_u64_filtered(&table, cname, &keep_rows)?;
            Some(res.kept_indices.iter().map(|&idx| full[idx]).collect())
        }
        None => None,
    };
    let cl2_kept: Option<Vec<u64>> = match cluster2_col {
        Some(ref cname) => {
            let full = col_group_u64_filtered(&table, cname, &keep_rows)?;
            Some(res.kept_indices.iter().map(|&idx| full[idx]).collect())
        }
        None => None,
    };

    let crv1_res = match cl1_kept {
        Some(ref ids) => Some(
            compute_cluster_vcov(
                &res.x_hat,
                &res.residuals,
                &res.bread,
                ids,
                res.n_obs,
                res.k,
                res.rank,
                res.df_a,
                CrvType::Crv1,
            )
            .map_err(|e| e.to_string())?,
        ),
        None => None,
    };
    let crv2_res = match cl1_kept {
        Some(ref ids) => Some(
            compute_cluster_vcov(
                &res.x_hat,
                &res.residuals,
                &res.bread,
                ids,
                res.n_obs,
                res.k,
                res.rank,
                res.df_a,
                CrvType::Crv2,
            )
            .map_err(|e| e.to_string())?,
        ),
        None => None,
    };
    let crv3_res = match cl1_kept {
        Some(ref ids) => Some(
            compute_cluster_vcov(
                &res.x_hat,
                &res.residuals,
                &res.bread,
                ids,
                res.n_obs,
                res.k,
                res.rank,
                res.df_a,
                CrvType::Crv3,
            )
            .map_err(|e| e.to_string())?,
        ),
        None => None,
    };
    let twoway_res = match (&cl1_kept, &cl2_kept) {
        (Some(c1), Some(c2)) => Some(
            compute_twoway_cluster_vcov(
                &res.x_hat,
                &res.residuals,
                &res.bread,
                c1,
                c2,
                res.n_obs,
                res.k,
                res.rank,
                res.df_a,
                vcov_fix,
            )
            .map_err(|e| e.to_string())?,
        ),
        _ => None,
    };

    // Optional Driscoll-Kraay SCC panel VCE
    let dk_res = match (dk_lags, &time_vec) {
        (Some(lags), Some(tv)) => {
            let t_kept: Vec<i64> = res.kept_indices.iter().map(|&idx| tv[idx]).collect();
            Some(
                compute_driscoll_kraay_vcov(
                    &res.x_hat,
                    &res.residuals,
                    &res.bread,
                    &t_kept,
                    res.n_obs,
                    res.k,
                    res.rank,
                    res.df_a,
                    lags,
                    dof_adj,
                )
                .map_err(|e| e.to_string())?,
            )
        }
        (Some(_), None) => return Err("--dk-lags requires --time <col>".into()),
        _ => None,
    };

    // Optional wild cluster / spatial-block bootstrap
    let wild_res = match wild_reps {
        Some(reps) => {
            let boot_ids = match cl1_kept {
                Some(ref ids) => ids.clone(),
                None => {
                    let ca_k: Vec<f64> = res.kept_indices.iter().map(|&idx| coord_a[idx]).collect();
                    let cb_k: Vec<f64> = res.kept_indices.iter().map(|&idx| coord_b[idx]).collect();
                    spatial_block_ids(&ca_k, &cb_k, 6)
                }
            };
            let wcfg = WildBootstrapConfig {
                reps,
                weights: wild_weights,
                seed: wild_seed,
                alpha: 0.05,
            };
            Some(
                wild_cluster_bootstrap(
                    &res.beta,
                    &res.x_hat,
                    &res.residuals,
                    &res.bread,
                    &boot_ids,
                    res.n_obs,
                    res.k,
                    &wcfg,
                )
                .map_err(|e| e.to_string())?,
            )
        }
        None => None,
    };

    // Optional SCPC
    let scpc_res = if run_scpc {
        let ca_kept: Vec<f64> = res.kept_indices.iter().map(|&idx| coord_a[idx]).collect();
        let cb_kept: Vec<f64> = res.kept_indices.iter().map(|&idx| coord_b[idx]).collect();
        let scfg = ScpcConfig {
            rho_bar,
            distance,
            ..ScpcConfig::default()
        };
        Some(
            compute_scpc(
                &res.beta,
                &res.x_hat,
                &res.residuals,
                &res.bread,
                &ca_kept,
                &cb_kept,
                res.k,
                &scfg,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };

    if json_out {
        print_json(
            &regressor_names,
            n_dropped_missing,
            &res,
            scpc_res.as_ref(),
            crv1_res.as_ref(),
            crv2_res.as_ref(),
            crv3_res.as_ref(),
            twoway_res.as_ref(),
            dk_res.as_ref(),
            wild_res.as_ref(),
        );
    } else {
        println!(
            "n_obs={} dropped_missing={} dropped_singletons={} k={} rank={} df_a={} df_resid={} r2_within={:.6}",
            res.n_obs, n_dropped_missing, res.n_dropped_singletons, res.k, res.rank, res.df_a, res.df_resid, res.r2_within
        );
        if !res.dropped_collinear.is_empty() {
            println!("dropped_collinear={:?}", res.dropped_collinear);
        }
        if let Some(f) = res.first_stage_f {
            println!("first_stage_f={f:.4}");
        }
        if let Some(sg) = res.sargan_overid {
            println!("sargan_j={:.4} df={} p={:.6}", sg.stat, sg.df, sg.p_value);
        }
        if let Some(mr) = res.moran {
            println!(
                "moran_i={:.6} expected={:.6} z={:.4} p={:.6} pairs={}",
                mr.moran_i, mr.expected_i, mr.z_stat, mr.p_value, mr.n_pairs
            );
        }
        for cut in &res.cutoff_results {
            println!(
                "--- cutoff={} pairs={} avg_nbrs={:.1} psd_fixed={} ---",
                cut.cutoff, cut.n_pairs, cut.avg_neighbors, cut.was_psd_fixed
            );
            for (j, name) in regressor_names.iter().enumerate() {
                println!(
                    "  {name:16} beta={:.8} se_conley={:.8} t={:.4} p={:.6} se_hc1={:.8}",
                    res.beta[j], cut.se[j], cut.t_stat[j], cut.p_value[j], res.se_hc1[j]
                );
            }
        }
        if let (Some(ref s0), Some(ref s2), Some(ref s3)) = (&res.se_hc0, &res.se_hc2, &res.se_hc3)
        {
            println!("--- HC Suite (HC0 / HC1 / HC2 / HC3) ---");
            for (j, name) in regressor_names.iter().enumerate() {
                println!(
                    "  {name:16} hc0={:.8} hc1={:.8} hc2={:.8} hc3={:.8}",
                    s0[j], res.se_hc1[j], s2[j], s3[j]
                );
            }
        }
        if let (Some(ref c1), Some(ref c2), Some(ref c3)) = (&crv1_res, &crv2_res, &crv3_res) {
            println!(
                "--- Cluster VCE (G={}, CRV1 / CRV2 / CRV3) ---",
                c1.n_clusters
            );
            for (j, name) in regressor_names.iter().enumerate() {
                println!(
                    "  {name:16} crv1={:.8} crv2={:.8} crv3={:.8}",
                    c1.se[j], c2.se[j], c3.se[j]
                );
            }
        }
        if let Some((_, ref se2, g1, g2)) = twoway_res {
            println!("--- Two-Way CGM Cluster (G1={g1}, G2={g2}) ---");
            for (j, name) in regressor_names.iter().enumerate() {
                println!("  {name:16} se_cgm2={:.8}", se2[j]);
            }
        }
        if let Some((_, ref se_dk, t_cnt)) = dk_res {
            println!("--- Driscoll-Kraay SCC (T={t_cnt}) ---");
            for (j, name) in regressor_names.iter().enumerate() {
                println!("  {name:16} se_dk={:.8}", se_dk[j]);
            }
        }
        if let Some(ref wb) = wild_res {
            println!(
                "--- Wild Bootstrap (reps={}, groups={}) ---",
                wb.reps, wb.n_groups
            );
            for (j, name) in regressor_names.iter().enumerate() {
                println!(
                    "  {name:16} se_boot={:.8} p_wild={:.6} ci=[{:.8}, {:.8}]",
                    wb.se[j], wb.p_value[j], wb.ci_low[j], wb.ci_high[j]
                );
            }
        }
        if let Some(ref sc) = scpc_res {
            println!(
                "--- SCPC rho_bar={} c={:.6} q={} ---",
                sc.rho_bar, sc.c_calibrated, sc.q_components
            );
            for (j, name) in regressor_names.iter().enumerate() {
                println!(
                    "  {name:16} se_scpc={:.8} cv={:.4} ci=[{:.8}, {:.8}] p={:.6}",
                    sc.se_scpc[j], sc.cv_scpc[j], sc.ci_low[j], sc.ci_high[j], sc.p_value[j]
                );
            }
        }
    }
    Ok(())
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn fmt_f64_json(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.15}")
    } else {
        "null".to_string()
    }
}

fn fmt_vec_json(vals: &[f64]) -> String {
    let parts: Vec<String> = vals.iter().copied().map(fmt_f64_json).collect();
    format!("[{}]", parts.join(", "))
}

#[allow(clippy::too_many_arguments)]
fn print_json(
    names: &[String],
    n_dropped_missing: usize,
    res: &conley_core::ConleyResult,
    scpc: Option<&conley_core::ScpcResult>,
    crv1: Option<&conley_core::ClusterVcovResult>,
    crv2: Option<&conley_core::ClusterVcovResult>,
    crv3: Option<&conley_core::ClusterVcovResult>,
    twoway: Option<&(Vec<f64>, Vec<f64>, usize, usize)>,
    dk: Option<&(Vec<f64>, Vec<f64>, usize)>,
    wild: Option<&conley_core::WildBootstrapResult>,
) {
    println!("{{");
    println!("  \"n_obs\": {},", res.n_obs);
    println!("  \"n_dropped_missing\": {n_dropped_missing},");
    println!("  \"n_dropped_singletons\": {},", res.n_dropped_singletons);
    println!("  \"k\": {},", res.k);
    println!("  \"rank\": {},", res.rank);
    let dropped_str: Vec<String> = res
        .dropped_collinear
        .iter()
        .map(|d| d.to_string())
        .collect();
    println!("  \"dropped_collinear\": [{}],", dropped_str.join(", "));
    println!("  \"df_a\": {},", res.df_a);
    println!("  \"df_resid\": {},", res.df_resid);
    println!("  \"r2_within\": {},", fmt_f64_json(res.r2_within));
    println!(
        "  \"first_stage_f\": {},",
        res.first_stage_f
            .map(fmt_f64_json)
            .unwrap_or_else(|| "null".into())
    );
    if let Some(sg) = res.sargan_overid {
        println!(
            "  \"sargan_overid\": {{\"stat\": {}, \"df\": {}, \"p_value\": {}}},",
            fmt_f64_json(sg.stat),
            sg.df,
            fmt_f64_json(sg.p_value)
        );
    }
    if let Some(mr) = res.moran {
        println!(
            "  \"moran\": {{\"cutoff\": {}, \"moran_i\": {}, \"expected_i\": {}, \"z_stat\": {}, \"p_value\": {}, \"n_pairs\": {}}},",
            fmt_f64_json(mr.cutoff),
            fmt_f64_json(mr.moran_i),
            fmt_f64_json(mr.expected_i),
            fmt_f64_json(mr.z_stat),
            fmt_f64_json(mr.p_value),
            mr.n_pairs
        );
    }
    let names_json: Vec<String> = names
        .iter()
        .map(|n| format!("\"{}\"", json_escape(n)))
        .collect();
    println!("  \"names\": [{}],", names_json.join(", "));
    println!("  \"beta\": {},", fmt_vec_json(&res.beta));
    println!("  \"se_hc1\": {},", fmt_vec_json(&res.se_hc1));
    if let (Some(ref s0), Some(ref s2), Some(ref s3)) = (&res.se_hc0, &res.se_hc2, &res.se_hc3) {
        println!("  \"se_hc0\": {},", fmt_vec_json(s0));
        println!("  \"se_hc2\": {},", fmt_vec_json(s2));
        println!("  \"se_hc3\": {},", fmt_vec_json(s3));
    }
    if let (Some(c1), Some(c2), Some(c3)) = (crv1, crv2, crv3) {
        println!(
            "  \"cluster\": {{\"n_clusters\": {}, \"se_crv1\": {}, \"se_crv2\": {}, \"se_crv3\": {}}},",
            c1.n_clusters,
            fmt_vec_json(&c1.se),
            fmt_vec_json(&c2.se),
            fmt_vec_json(&c3.se)
        );
    }
    if let Some((_, ref se2, g1, g2)) = twoway {
        println!(
            "  \"twoway_cluster\": {{\"g1\": {g1}, \"g2\": {g2}, \"se\": {}}},",
            fmt_vec_json(se2)
        );
    }
    if let Some((_, ref se_dk, t_cnt)) = dk {
        println!(
            "  \"driscoll_kraay\": {{\"n_periods\": {t_cnt}, \"se\": {}}},",
            fmt_vec_json(se_dk)
        );
    }
    if let Some(wb) = wild {
        println!(
            "  \"wild_bootstrap\": {{\"reps\": {}, \"n_groups\": {}, \"se\": {}, \"p_value\": {}, \"ci_low\": {}, \"ci_high\": {}}},",
            wb.reps,
            wb.n_groups,
            fmt_vec_json(&wb.se),
            fmt_vec_json(&wb.p_value),
            fmt_vec_json(&wb.ci_low),
            fmt_vec_json(&wb.ci_high)
        );
    }
    println!("  \"cutoffs\": [");
    for (idx, cut) in res.cutoff_results.iter().enumerate() {
        let comma = if idx + 1 < res.cutoff_results.len() {
            ","
        } else {
            ""
        };
        println!("    {{");
        println!("      \"cutoff\": {},", fmt_f64_json(cut.cutoff));
        println!("      \"n_pairs\": {},", cut.n_pairs);
        println!(
            "      \"avg_neighbors\": {},",
            fmt_f64_json(cut.avg_neighbors)
        );
        println!("      \"was_psd_fixed\": {},", cut.was_psd_fixed);
        println!("      \"se\": {},", fmt_vec_json(&cut.se));
        println!("      \"t_stat\": {},", fmt_vec_json(&cut.t_stat));
        println!("      \"p_value\": {}", fmt_vec_json(&cut.p_value));
        println!("    }}{comma}");
    }
    if let Some(sc) = scpc {
        println!("  ],");
        println!("  \"scpc\": {{");
        println!("    \"rho_bar\": {},", fmt_f64_json(sc.rho_bar));
        println!("    \"c_calibrated\": {},", fmt_f64_json(sc.c_calibrated));
        println!("    \"q_components\": {},", sc.q_components);
        println!("    \"se\": {},", fmt_vec_json(&sc.se_scpc));
        println!("    \"df_eff\": {},", fmt_vec_json(&sc.df_eff));
        println!("    \"cv\": {},", fmt_vec_json(&sc.cv_scpc));
        println!("    \"ci_low\": {},", fmt_vec_json(&sc.ci_low));
        println!("    \"ci_high\": {}", fmt_vec_json(&sc.ci_high));
        println!("  }}");
    } else {
        println!("  ]");
    }
    println!("}}");
}
