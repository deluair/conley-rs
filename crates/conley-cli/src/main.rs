//! Command-line interface for `conley-core`.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::process;

use conley_core::binary_io::ConleyBinaryDataset;
use conley_core::distance::{
    DistanceMetric, NetworkGraph, SpatialKernel, TemporalKernel, DEFAULT_EARTH_RADIUS_KM,
};
use conley_core::estimator::{fit_conley, ConleyConfig, ConleyInput};
use conley_core::linalg::invert_matrix;
use conley_core::linalg::xt_x;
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
        "Usage:\n  {prog} bench-bin <input.bin> [--threads N]\n  {prog} fit --input <data.csv> --y <col> --x <c1,c2,...> --lat <col> --lon <col> [--cutoff <km,...>] [--kernel bartlett|uniform|epanechnikov|product] [--distance haversine|wgs84|euclidean|rectangular] [--time <col> --time-lags <L>] [--fe <f1,f2,...>] [--endog <e1,...> --z <z1,...>] [--network <edges.csv> --node <col>] [--intercept] [--no-dof-adj] [--vcov-fix] [--scpc] [--rho-bar 0.03] [--threads N] [--json]"
    )
}

fn cmd_bench_bin(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("bench-bin requires <input.bin>".into());
    }
    let path = &args[0];
    let mut threads: Option<usize> = None;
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
    let res = fit_conley(&input, &cfg).map_err(|e| e.to_string())?;
    let cut = &res.cutoff_results[0];

    println!("N_OBS={}", res.n_obs);
    println!("K_FEATURES={}", res.k);
    println!("KERNEL_ID={}", ds.kernel_id);
    println!("TIME_LAGS={}", ds.time_lags);
    println!("CUTOFF_KM={:.6}", ds.cutoff_km);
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

struct CsvTable {
    headers: HashMap<String, usize>,
    rows: Vec<Vec<String>>,
}

fn load_csv(path: &str) -> Result<CsvTable, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines.next().ok_or_else(|| format!("empty CSV `{path}`"))?;
    let mut headers = HashMap::new();
    for (idx, h) in header_line.split(',').enumerate() {
        headers.insert(h.trim().to_string(), idx);
    }
    let n_cols = headers.len();
    let mut rows = Vec::new();
    for (line_no, line) in lines.enumerate() {
        let fields: Vec<String> = line.split(',').map(|s| s.trim().to_string()).collect();
        if fields.len() != n_cols {
            return Err(format!(
                "{path}:{}: expected {n_cols} columns, got {}",
                line_no + 2,
                fields.len()
            ));
        }
        rows.push(fields);
    }
    Ok(CsvTable { headers, rows })
}

fn col_f64(table: &CsvTable, name: &str) -> Result<Vec<f64>, String> {
    let idx = *table
        .headers
        .get(name)
        .ok_or_else(|| format!("missing CSV column `{name}`"))?;
    let mut out = Vec::with_capacity(table.rows.len());
    for (r, row) in table.rows.iter().enumerate() {
        let val = row[idx].parse::<f64>().map_err(|e| {
            format!(
                "row {} col `{name}` invalid float `{}`: {e}",
                r + 2,
                row[idx]
            )
        })?;
        out.push(val);
    }
    Ok(out)
}

fn col_i64(table: &CsvTable, name: &str) -> Result<Vec<i64>, String> {
    let idx = *table
        .headers
        .get(name)
        .ok_or_else(|| format!("missing CSV column `{name}`"))?;
    let mut out = Vec::with_capacity(table.rows.len());
    for (r, row) in table.rows.iter().enumerate() {
        let val = row[idx]
            .parse::<i64>()
            .map_err(|e| format!("row {} col `{name}` invalid int `{}`: {e}", r + 2, row[idx]))?;
        out.push(val);
    }
    Ok(out)
}

fn col_group_u64(table: &CsvTable, name: &str) -> Result<Vec<u64>, String> {
    let idx = *table
        .headers
        .get(name)
        .ok_or_else(|| format!("missing CSV column `{name}`"))?;
    let mut map: HashMap<String, u64> = HashMap::new();
    let mut out = Vec::with_capacity(table.rows.len());
    let mut next = 0u64;
    for row in &table.rows {
        let key = &row[idx];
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
    let mut add_intercept = false;
    let mut dof_adj = true;
    let mut vcov_fix = false;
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
            "--intercept" => add_intercept = true,
            "--no-dof-adj" => dof_adj = false,
            "--vcov-fix" => vcov_fix = true,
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
    let table = load_csv(&path)?;
    let n = table.rows.len();

    let y = col_f64(&table, &y_name)?;
    let mut regressor_names = Vec::new();
    let mut x_cols_data: Vec<Vec<f64>> = Vec::new();
    if add_intercept && fe_names.is_empty() {
        regressor_names.push("(Intercept)".to_string());
        x_cols_data.push(vec![1.0; n]);
    }
    for c in &x_cols {
        regressor_names.push(c.clone());
        x_cols_data.push(col_f64(&table, c)?);
    }
    let mut endog_cols = Vec::new();
    for c in &endog_names {
        endog_cols.push(regressor_names.len());
        regressor_names.push(c.clone());
        x_cols_data.push(col_f64(&table, c)?);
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
        let z_cols_data: Vec<Vec<f64>> = z_names
            .iter()
            .map(|c| col_f64(&table, c))
            .collect::<Result<Vec<_>, _>>()?;
        let mut zm = vec![0.0_f64; n * kz];
        for r in 0..n {
            for c in 0..kz {
                zm[r * kz + c] = z_cols_data[c][r];
            }
        }
        Some((zm, kz))
    } else {
        None
    };

    let fe_cols: Vec<Vec<u64>> = fe_names
        .iter()
        .map(|c| col_group_u64(&table, c))
        .collect::<Result<Vec<_>, _>>()?;

    let (coord_a, coord_b) = if network_path.is_some() {
        let ca = match lat_col {
            Some(ref c) => col_f64(&table, c)?,
            None => vec![0.0; n],
        };
        let cb = match lon_col {
            Some(ref c) => col_f64(&table, c)?,
            None => vec![0.0; n],
        };
        (ca, cb)
    } else {
        let lc = lat_col.ok_or("--lat is required (unless --network is provided)")?;
        let rc = lon_col.ok_or("--lon is required (unless --network is provided)")?;
        (col_f64(&table, &lc)?, col_f64(&table, &rc)?)
    };

    let time_vec = match time_col {
        Some(ref c) => Some(col_i64(&table, c)?),
        None => None,
    };
    let time_kernel = time_vec.as_ref().map(|_| TemporalKernel::NeweyWest {
        lags: time_lags.unwrap_or(0),
    });

    let net_owned: Option<(NetworkGraph, Vec<usize>)> = match network_path {
        Some(ref epath) => {
            let nc = node_col.ok_or("--node is required with --network")?;
            let node_raw = col_i64(&table, &nc)?;
            let mut node_ids = Vec::with_capacity(n);
            let mut max_node = 0usize;
            for &v in &node_raw {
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
            let u_col = col_i64(&edge_csv, "u")?;
            let v_col = col_i64(&edge_csv, "v")?;
            let w_col = col_f64(&edge_csv, "weight")?;
            let mut edges = Vec::with_capacity(edge_csv.rows.len());
            for idx in 0..edge_csv.rows.len() {
                if u_col[idx] < 0 || v_col[idx] < 0 {
                    return Err("edge endpoints must be >= 0".into());
                }
                let u = u_col[idx] as usize;
                let v = v_col[idx] as usize;
                max_node = max_node.max(u).max(v);
                edges.push((u, v, w_col[idx]));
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

    let scpc_res = if run_scpc {
        let ca_kept: Vec<f64> = res.kept_indices.iter().map(|&idx| coord_a[idx]).collect();
        let cb_kept: Vec<f64> = res.kept_indices.iter().map(|&idx| coord_b[idx]).collect();
        let bread =
            invert_matrix(&xt_x(&res.x_hat, res.n_obs, res.k), res.k).map_err(|e| e.to_string())?;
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
                &bread,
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
        print_json(&regressor_names, &res, scpc_res.as_ref());
    } else {
        println!(
            "n_obs={} dropped_singletons={} k={} df_a={} df_resid={} r2_within={:.6}",
            res.n_obs, res.n_dropped_singletons, res.k, res.df_a, res.df_resid, res.r2_within
        );
        if let Some(f) = res.first_stage_f {
            println!("first_stage_f={f:.4}");
        }
        for cut in &res.cutoff_results {
            println!(
                "--- cutoff={} psd_fixed={} ---",
                cut.cutoff, cut.was_psd_fixed
            );
            for (j, name) in regressor_names.iter().enumerate() {
                println!(
                    "  {name:16} beta={:.8} se_conley={:.8} t={:.4} p={:.6} se_hc1={:.8}",
                    res.beta[j], cut.se[j], cut.t_stat[j], cut.p_value[j], res.se_hc1[j]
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

fn print_json(
    names: &[String],
    res: &conley_core::ConleyResult,
    scpc: Option<&conley_core::ScpcResult>,
) {
    println!("{{");
    println!("  \"n_obs\": {},", res.n_obs);
    println!("  \"n_dropped_singletons\": {},", res.n_dropped_singletons);
    println!("  \"k\": {},", res.k);
    println!("  \"df_a\": {},", res.df_a);
    println!("  \"df_resid\": {},", res.df_resid);
    println!("  \"r2_within\": {},", fmt_f64_json(res.r2_within));
    println!(
        "  \"first_stage_f\": {},",
        res.first_stage_f
            .map(fmt_f64_json)
            .unwrap_or_else(|| "null".into())
    );
    let names_json: Vec<String> = names
        .iter()
        .map(|n| format!("\"{}\"", json_escape(n)))
        .collect();
    println!("  \"names\": [{}],", names_json.join(", "));
    let beta_json: Vec<String> = res.beta.iter().copied().map(fmt_f64_json).collect();
    println!("  \"beta\": [{}],", beta_json.join(", "));
    let hc1_json: Vec<String> = res.se_hc1.iter().copied().map(fmt_f64_json).collect();
    println!("  \"se_hc1\": [{}],", hc1_json.join(", "));
    println!("  \"cutoffs\": [");
    for (idx, cut) in res.cutoff_results.iter().enumerate() {
        let se_j: Vec<String> = cut.se.iter().copied().map(fmt_f64_json).collect();
        let t_j: Vec<String> = cut.t_stat.iter().copied().map(fmt_f64_json).collect();
        let p_j: Vec<String> = cut.p_value.iter().copied().map(fmt_f64_json).collect();
        let comma = if idx + 1 < res.cutoff_results.len() {
            ","
        } else {
            ""
        };
        println!("    {{");
        println!("      \"cutoff\": {},", fmt_f64_json(cut.cutoff));
        println!("      \"was_psd_fixed\": {},", cut.was_psd_fixed);
        println!("      \"se\": [{}],", se_j.join(", "));
        println!("      \"t_stat\": [{}],", t_j.join(", "));
        println!("      \"p_value\": [{}]", p_j.join(", "));
        println!("    }}{comma}");
    }
    if let Some(sc) = scpc {
        println!("  ],");
        let se_j: Vec<String> = sc.se_scpc.iter().copied().map(fmt_f64_json).collect();
        let cv_j: Vec<String> = sc.cv_scpc.iter().copied().map(fmt_f64_json).collect();
        let lo_j: Vec<String> = sc.ci_low.iter().copied().map(fmt_f64_json).collect();
        let hi_j: Vec<String> = sc.ci_high.iter().copied().map(fmt_f64_json).collect();
        println!("  \"scpc\": {{");
        println!("    \"rho_bar\": {},", fmt_f64_json(sc.rho_bar));
        println!("    \"c_calibrated\": {},", fmt_f64_json(sc.c_calibrated));
        println!("    \"q_components\": {},", sc.q_components);
        println!("    \"se\": [{}],", se_j.join(", "));
        println!("    \"cv\": [{}],", cv_j.join(", "));
        println!("    \"ci_low\": [{}],", lo_j.join(", "));
        println!("    \"ci_high\": [{}]", hi_j.join(", "));
        println!("  }}");
    } else {
        println!("  ]");
    }
    println!("}}");
}
